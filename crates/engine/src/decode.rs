//! Reads audio files.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::ptr::NonNull;

use symphonia::core::audio::{AudioBufferRef, SampleBuffer};
use symphonia::core::codecs::{CODEC_TYPE_NULL, CODEC_TYPE_OPUS, DecoderOptions};
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::{FormatOptions, FormatReader};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use unsafe_libopus::{OpusMSDecoder, opus_multistream_decode_float, opus_multistream_decoder_create, opus_multistream_decoder_destroy};

use crate::Error;

/// File extensions the engine can open.
pub const EXTENSIONS: &[&str] = &[
    "wav", "wave", "aif", "aiff", "aifc", "flac", "mp3", "ogg", "oga", "m4a", "aac", "mp4", "caf",
    "mka", "opus", "webm",
];

pub fn is_supported(path: &Path) -> bool {
    // macOS resource forks ("._name.wav") carry an audio extension but no audio.
    if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("._")) {
        return false;
    }
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| EXTENSIONS.iter().any(|x| x.eq_ignore_ascii_case(e)))
}

/// A WAV whose header is corrected as it is read; other files pass through.
/// The audio in these is intact, only the wrapping is unusual:
/// - recorders that crash leave zeros where the RIFF and data sizes belong,
/// - some exporters pad the PCM format chunk to 20 bytes,
/// - some packs hold Ogg or MP3 data inside a WAV.
struct Repaired<R> {
    file: R,
    /// Bytes of the file hidden from the reader.
    skip: u64,
    len: u64,
    at: u64,
    fixes: Vec<(u64, [u8; 4])>,
}

impl<R: Read + Seek> Repaired<R> {
    fn new(mut file: R, len: u64) -> std::io::Result<Self> {
        let mut fixes = Vec::new();
        let mut skip = 0;
        let mut head = [0u8; 36];
        let got = file.read(&mut head)?;
        if got >= 12 && head.starts_with(b"RIFF") && &head[8..12] == b"WAVE" {
            let size = |n: u64| (n.min(u32::MAX as u64 - 8) as u32).to_le_bytes();
            let word = |i: usize| [head[i], head[i + 1], head[i + 2], head[i + 3]];
            let (mut codec, mut padding) = (0, 0);
            if got == 36 && &head[12..16] == b"fmt " {
                let n = u32::from_le_bytes(word(16)) as u64;
                codec = u16::from_le_bytes([head[20], head[21]]);
                if codec == 1 && (17..=64).contains(&n) && n != 18 && n != 40 {
                    padding = n + (n & 1) - 16;
                }
            }
            let mut at = 12;
            for _ in 0..64 {
                let mut chunk = [0u8; 12];
                if file.seek(SeekFrom::Start(at)).is_err() || file.read_exact(&mut chunk).is_err() {
                    break;
                }
                let n = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) as u64;
                if &chunk[..4] == b"data" {
                    if chunk[8..] == *b"OggS" || codec == 0x55 {
                        skip = at + 8;
                    } else if n == 0 && len > at + 8 {
                        fixes.push((at + 4 - padding, size(len - at - 8)));
                    }
                    break;
                }
                at += 8 + n + (n & 1);
            }
            if skip == 0 && padding > 0 {
                // Start late by the padding and lay a plain header over what follows.
                skip = padding;
                fixes.extend((0..36).step_by(4).map(|i| (i as u64, word(i))));
                fixes.push((16, 16u32.to_le_bytes()));
                fixes.push((4, size(len - padding - 8)));
            } else if skip == 0 && head[4..8] == [0; 4] {
                fixes.push((4, size(len - 8)));
            }
        }
        file.seek(SeekFrom::Start(skip))?;
        Ok(Self { file, skip, len: len - skip, at: 0, fixes })
    }
}

impl<R: Read> Read for Repaired<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.file.read(buf)?;
        for (place, bytes) in &self.fixes {
            for (i, b) in bytes.iter().enumerate() {
                if let Some(j) = (place + i as u64).checked_sub(self.at).filter(|j| *j < n as u64) {
                    buf[j as usize] = *b;
                }
            }
        }
        self.at += n as u64;
        Ok(n)
    }
}

impl<R: Seek> Seek for Repaired<R> {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        let to = match to {
            SeekFrom::Start(n) => SeekFrom::Start(n.saturating_add(self.skip)),
            other => other,
        };
        self.at = self.file.seek(to)?.saturating_sub(self.skip);
        Ok(self.at)
    }
}

impl<R: Read + Seek + Send + Sync> MediaSource for Repaired<R> {
    fn is_seekable(&self) -> bool {
        true
    }

    fn byte_len(&self) -> Option<u64> {
        Some(self.len)
    }
}

/// A decoded file.
#[derive(Debug, Clone, Default)]
pub struct Audio {
    pub rate: u32,
    /// Left and right. Mono files have the same in both.
    pub channels: [Vec<f32>; 2],
}

impl Audio {
    pub fn len(&self) -> usize {
        self.channels[0].len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn seconds(&self) -> f64 {
        self.len() as f64 / self.rate.max(1) as f64
    }
}

/// Reads a whole file. Of files with more than two channels, the first two count.
pub fn decode(path: &Path) -> Result<Audio, Error> {
    let mut file = File::open(path)?;
    let len = file.seek(SeekFrom::End(0))?;
    file.seek(SeekFrom::Start(0))?;
    if len == 0 {
        return Err(Error::Empty);
    }
    // The extension is only a hint; plenty of packs ship MP3 data named .wav.
    let mut magic = [0u8; 12];
    let got = file.read(&mut magic).unwrap_or(0);
    file.seek(SeekFrom::Start(0))?;
    let mut hint = Hint::new();
    let sniffed = match &magic[..got] {
        m if m.starts_with(b"RIFF") => Some("wav"),
        m if m.starts_with(b"FORM") => Some("aiff"),
        m if m.starts_with(b"fLaC") => Some("flac"),
        m if m.starts_with(b"OggS") => Some("ogg"),
        m if m.starts_with(b"ID3") => Some("mp3"),
        _ => None,
    };
    if let Some(ext) = sniffed.or(path.extension().and_then(|e| e.to_str())) {
        hint.with_extension(ext);
    }

    let stream = MediaSourceStream::new(Box::new(Repaired::new(file, len)?), Default::default());
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            stream,
            &FormatOptions { enable_gapless: true, ..Default::default() },
            &MetadataOptions::default(),
        )
        .map_err(|_| Error::Decode("its format is unknown, or it is damaged".into()))?;

    let mut audio = Audio::default();
    let mut channels_seen = 0;
    let mut format = probed.format;

    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| Error::Decode("no audio track".into()))?;
    let id = track.id;
    if track.codec_params.codec == CODEC_TYPE_OPUS {
        let head = track.codec_params.extra_data.clone().unwrap_or_default();
        return opus(format.as_mut(), id, &head);
    }
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| Error::Decode(e.to_string()))?;

    let mut buf: Option<SampleBuffer<f32>> = None;
    let mut bad_packets = 0;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            // Truncated files are common in the wild: keep what was decoded.
            Err(SymError::IoError(_)) | Err(SymError::ResetRequired) => break,
            Err(e) if audio.is_empty() => return Err(Error::Decode(e.to_string())),
            Err(_) => break,
        };
        if packet.track_id() != id {
            continue;
        }
        let decoded: AudioBufferRef = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymError::DecodeError(_)) if bad_packets < 64 => {
                bad_packets += 1;
                continue;
            }
            Err(_) => break,
        };
        let spec = *decoded.spec();
        let channels = spec.channels.count();
        if decoded.frames() == 0 || channels == 0 || spec.rate == 0 {
            continue;
        }
        if audio.rate == 0 {
            audio.rate = spec.rate;
            channels_seen = channels;
        } else if audio.rate != spec.rate || channels_seen != channels {
            break;
        }
        let need = decoded.capacity() * channels;
        if buf.as_ref().is_none_or(|b| b.capacity() < need) {
            buf = Some(SampleBuffer::new(decoded.capacity() as u64, spec));
        }
        let b = buf.as_mut().expect("allocated above");
        b.copy_interleaved_ref(decoded);
        for frame in b.samples().chunks_exact(channels) {
            audio.channels[0].push(frame[0]);
            audio.channels[1].push(frame[channels.min(2) - 1]);
        }
    }
    if audio.is_empty() {
        return Err(Error::Empty);
    }
    Ok(audio)
}

/// The reference decoder, which was translated from C as it is, pointers and all.
struct Libopus(NonNull<OpusMSDecoder>);

impl Libopus {
    /// Gives two channels, each from the decoded channel that `sides` names.
    fn new(rate: u32, streams: u8, coupled: u8, sides: [u8; 2]) -> Option<Self> {
        let mut error = 0;
        // SAFETY: the mapping has as many entries as there are channels; the rest is checked inside.
        NonNull::new(unsafe { opus_multistream_decoder_create(rate as i32, 2, streams.into(), coupled.into(), sides.as_ptr(), &mut error) }).map(Self)
    }

    /// Frames written to `pcm`, left and right in turn.
    fn decode(&mut self, packet: &[u8], pcm: &mut [f32]) -> Option<usize> {
        // SAFETY: both lengths are those of the slices, and the decoder is ours alone.
        let n = unsafe { opus_multistream_decode_float(self.0.as_ptr(), packet.as_ptr(), i32::try_from(packet.len()).ok()?, pcm.as_mut_ptr(), pcm.len() as i32 / 2, 0) };
        usize::try_from(n).ok()
    }
}

impl Drop for Libopus {
    fn drop(&mut self) {
        // SAFETY: it was made by the matching function and is not used again.
        unsafe { opus_multistream_decoder_destroy(self.0.as_ptr()) }
    }
}

/// Opus, which symphonia unpacks but cannot decode. `head` is laid out as in RFC 7845.
fn opus(format: &mut dyn FormatReader, id: u32, head: &[u8]) -> Result<Audio, Error> {
    const RATE: u32 = 48_000;
    const LONGEST: usize = RATE as usize * 120 / 1000;
    let bad = |e: &str| Error::Decode(e.into());
    if head.len() < 19 || !head.starts_with(b"OpusHead") {
        return Err(bad("its header is damaged"));
    }
    let channels = head[9] as usize;
    let mut skip = u16::from_le_bytes([head[10], head[11]]) as usize;
    let gain = 10f32.powf(i16::from_le_bytes([head[16], head[17]]) as f32 / 256.0 / 20.0);
    // Left and right, wherever they are. With a centre, right comes third.
    let (streams, coupled, sides) = match (head[18], channels) {
        (0, 1) => (1, 0, [0, 0]),
        (0, 2) => (1, 1, [0, 1]),
        (1, 1..=8) if head.len() >= 21 + channels => {
            let right = [0, 1, 2, 1, 2, 2, 2, 2][channels - 1];
            (head[19], head[20], [head[21], head[21 + right]])
        }
        _ => return Err(bad("its channels are laid out in an unknown way")),
    };
    let mut decoder = Libopus::new(RATE, streams, coupled, sides).ok_or_else(|| bad("its header is damaged"))?;
    let mut audio = Audio { rate: RATE, ..Default::default() };
    let mut pcm = vec![0f32; LONGEST * 2];
    // As above, a file that breaks off gives what it has.
    while let Ok(packet) = format.next_packet() {
        if packet.track_id() != id || packet.data.is_empty() {
            continue;
        }
        // A damaged packet leaves a gap, so that the rest stays in time.
        let n = decoder.decode(&packet.data, &mut pcm).unwrap_or_else(|| {
            let n = (packet.dur as usize).min(LONGEST);
            pcm[..n * 2].fill(0.0);
            n
        });
        let from = skip.min(n);
        skip -= from;
        let to = n.saturating_sub(packet.trim_end as usize).max(from);
        for frame in pcm[from * 2..to * 2].as_chunks::<2>().0 {
            audio.channels[0].push(frame[0] * gain);
            audio.channels[1].push(frame[1] * gain);
        }
    }
    if audio.is_empty() { Err(Error::Empty) } else { Ok(audio) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opus_keeps_length_and_sides() {
        let path = std::env::temp_dir().join(format!("spillover-tone-{}.opus", std::process::id()));
        let mut file = include_bytes!("tone.opus").to_vec();
        std::fs::write(&path, &file).unwrap();
        let sound = decode(&path).unwrap();
        assert_eq!((sound.rate, sound.len()), (48_000, 12_000));
        let peak = |c: &[f32]| c[2000..10_000].iter().fold(0f32, |m, v| m.max(v.abs()));
        let [left, right] = sound.channels.each_ref().map(|c| peak(c));
        assert!((right / left - 0.5).abs() < 0.03, "{left} {right}");
        let opposite = (2000..10_000).filter(|i| sound.channels[0][*i] * sound.channels[1][*i] <= 0.0).count();
        assert!(opposite > 7800, "{opposite}");
        // A file that breaks off gives what it has.
        file.truncate(file.len() * 2 / 3);
        std::fs::write(&path, &file).unwrap();
        let _ = decode(&path);
        std::fs::remove_file(&path).unwrap();
    }
}
