//! Plays the stems of a song through a small mixer. Where they are not separated
//! yet, the song itself plays. The audio callback never blocks, allocates or frees.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Acquire, Ordering::Relaxed, Ordering::Release};
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample};

use crate::bank::Bank;

const NO_SEEK: u64 = u64::MAX;

struct Shared {
    next: Mutex<Option<Arc<Bank>>>,
    /// Finished banks are handed back so the interface thread frees them.
    retired: Mutex<Vec<Arc<Bank>>>,
    swap: AtomicBool,
    playing: AtomicBool,
    volume: AtomicU32,
    /// How loud each stem is meant to be.
    gains: [AtomicU32; 4],
    seek: AtomicU64,
    position: AtomicU64,
    level: AtomicU32,
    /// Loudest sample of each stem lately, after its fader.
    peaks: [AtomicU32; 4],
    ended: AtomicBool,
    broken: AtomicBool,
}

pub struct Player {
    shared: Arc<Shared>,
    stream: Option<cpal::Stream>,
    bank: Option<Arc<Bank>>,
    pub error: Option<String>,
}

impl Player {
    pub fn new(volume: f32) -> Self {
        Self {
            shared: Arc::new(Shared {
                next: Mutex::new(None),
                retired: Mutex::new(Vec::with_capacity(8)),
                swap: AtomicBool::new(false),
                playing: AtomicBool::new(false),
                volume: AtomicU32::new(volume.to_bits()),
                gains: std::array::from_fn(|_| AtomicU32::new(1f32.to_bits())),
                seek: AtomicU64::new(NO_SEEK),
                position: AtomicU64::new(0),
                level: AtomicU32::new(0),
                peaks: Default::default(),
                ended: AtomicBool::new(false),
                broken: AtomicBool::new(false),
            }),
            stream: None,
            bank: None,
            error: None,
        }
    }

    /// The device opens on first use, so an idle window holds no audio resources.
    fn open(&mut self) -> Result<(), String> {
        if self.shared.broken.swap(false, Relaxed) {
            self.stream = None;
        }
        if self.stream.is_some() {
            return Ok(());
        }
        let device = cpal::default_host().default_output_device().ok_or("No audio output found")?;
        let supported = device.default_output_config().map_err(|e| format!("Audio output unavailable: {e}"))?;
        let s = &self.shared;
        let (format, size) = (supported.sample_format(), buffer_size(supported.buffer_size()));
        let mut config: cpal::StreamConfig = supported.into();
        config.buffer_size = size;
        // The new stream starts without a bank.
        *s.next.lock().unwrap_or_else(|e| e.into_inner()) = self.bank.clone();
        s.seek.store(s.position.load(Relaxed), Relaxed);
        s.swap.store(true, Release);
        let stream = match format {
            SampleFormat::F32 => start::<f32>(&device, config, s),
            SampleFormat::I16 => start::<i16>(&device, config, s),
            SampleFormat::I32 => start::<i32>(&device, config, s),
            SampleFormat::U16 => start::<u16>(&device, config, s),
            SampleFormat::U8 => start::<u8>(&device, config, s),
            other => return Err(format!("Audio output uses an unsupported format ({other})")),
        }
        .map_err(|e| format!("Audio output unavailable: {e}"))?;
        self.stream = Some(stream);
        Ok(())
    }

    /// Puts another song on, stopped at its start.
    pub fn load(&mut self, bank: Option<Arc<Bank>>) {
        let same = match (&self.bank, &bank) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if same {
            return;
        }
        let s = &self.shared;
        s.playing.store(false, Relaxed);
        s.retired.lock().unwrap_or_else(|e| e.into_inner()).clear();
        *s.next.lock().unwrap_or_else(|e| e.into_inner()) = bank.clone();
        s.position.store(0, Relaxed);
        s.seek.store(0, Relaxed);
        s.ended.store(false, Relaxed);
        s.swap.store(true, Release);
        self.bank = bank;
    }

    /// Call once per frame.
    pub fn tick(&mut self) {
        let s = &self.shared;
        if s.ended.swap(false, Relaxed) {
            s.playing.store(false, Relaxed);
            s.position.store(0, Relaxed);
            s.seek.store(0, Relaxed);
        }
        if s.broken.load(Relaxed) && self.playing() {
            s.playing.store(false, Relaxed);
            self.error = Some("The audio output went away. Press play to reconnect.".into());
        }
    }

    pub fn toggle(&mut self) {
        if self.bank.is_none() {
            return;
        }
        let on = !self.playing();
        if on && let Err(e) = self.open() {
            self.error = Some(e);
            return;
        }
        self.error = None;
        self.shared.playing.store(on, Relaxed);
        if on
            && let Some(s) = &self.stream
            && let Err(e) = s.play()
        {
            self.shared.playing.store(false, Relaxed);
            self.error = Some(format!("Audio output unavailable: {e}"));
        }
    }

    /// Lets the hardware sleep once the fade-out is over.
    pub fn sleep(&self) {
        if let Some(s) = &self.stream {
            let _ = s.pause();
        }
    }

    pub fn playing(&self) -> bool {
        self.shared.playing.load(Relaxed)
    }

    pub fn set_volume(&self, v: f32) {
        self.shared.volume.store(v.to_bits(), Relaxed);
    }

    pub fn set_gains(&self, gains: [f32; 4]) {
        for (to, g) in self.shared.gains.iter().zip(gains) {
            to.store(g.to_bits(), Relaxed);
        }
    }

    /// Frames at [`Bank::RATE`].
    pub fn position(&self) -> usize {
        self.shared.position.load(Relaxed) as usize
    }

    pub fn seek(&self, frame: usize) {
        self.shared.position.store(frame as u64, Relaxed);
        self.shared.seek.store(frame as u64, Relaxed);
    }

    /// RMS of the last block, dBFS.
    pub fn level_db(&self) -> f32 {
        if !self.playing() {
            return -90.0;
        }
        20.0 * f32::from_bits(self.shared.level.load(Relaxed)).max(1e-5).log10()
    }

    pub fn peaks(&self) -> [f32; 4] {
        if !self.playing() {
            return [0.0; 4];
        }
        self.shared.peaks.each_ref().map(|p| f32::from_bits(p.load(Relaxed)))
    }
}

/// Linux sound servers run every program at the smallest buffer any of them asks
/// for, and the ALSA default is tiny. Asking for a relaxed one keeps the whole
/// system from crackling; other platforms choose well by themselves.
fn buffer_size(range: &cpal::SupportedBufferSize) -> cpal::BufferSize {
    const FRAMES: u32 = 2048;
    match range {
        _ if !cfg!(target_os = "linux") => cpal::BufferSize::Default,
        cpal::SupportedBufferSize::Range { min, max } => cpal::BufferSize::Fixed(FRAMES.clamp(*min, (*max).max(*min))),
        cpal::SupportedBufferSize::Unknown => cpal::BufferSize::Fixed(FRAMES),
    }
}

/// Ask for real-time scheduling, as audio threads should have. Refusal is fine.
fn hurry() {
    #[cfg(target_os = "linux")]
    // SAFETY: plain system calls on the calling thread with a valid parameter block.
    unsafe {
        let param = libc::sched_param { sched_priority: 10 };
        if libc::sched_setscheduler(0, libc::SCHED_FIFO | libc::SCHED_RESET_ON_FORK, &param) != 0 {
            libc::setpriority(libc::PRIO_PROCESS, 0, -11);
        }
    }
}

/// What a fader at `place`, 0..1, multiplies sound with. Ten decibels less seem half as
/// loud, so half way down is that.
pub fn gain(place: f32) -> f32 {
    place.powf(5.0 / 3.0)
}

/// Mixes a bank frame by frame. Everything that jumps is smoothed.
struct Mixer {
    gains: [f32; 4],
    /// From the song itself, 0, to its stems, 1.
    split: f32,
    peaks: [f32; 4],
}

impl Mixer {
    fn frame(&mut self, bank: &Bank, frame: usize, ready: usize, targets: &[f32; 4]) -> [f32; 2] {
        // Change over a little before the stems run out.
        let there = frame + 2000 < ready || ready == bank.frames();
        self.split += (there as u8 as f32 - self.split) * 0.004;
        let mut out = [0.0; 2];
        if self.split > 1e-3 {
            for (i, gain) in self.gains.iter_mut().enumerate() {
                *gain += (targets[i] - *gain) * 0.002;
                let v = bank.stem(i, frame).map(|v| v * *gain);
                self.peaks[i] = self.peaks[i].max(v[0].abs()).max(v[1].abs());
                out[0] += v[0] * self.split;
                out[1] += v[1] * self.split;
            }
        }
        if self.split < 0.999 {
            let v = bank.song(frame);
            out[0] += v[0] * (1.0 - self.split);
            out[1] += v[1] * (1.0 - self.split);
        }
        out
    }
}

/// Neighbours on each side that shape a sample between two others.
const REACH: usize = 12;

/// Moves from one rate to another, a sample at a time.
struct Between {
    recent: [[f32; 2]; 2 * REACH],
    /// Where the output lies after the middle of `recent`, 0..1.
    place: f64,
    step: f64,
    /// Windowed sinc, [phase][neighbour].
    table: Vec<[f32; 2 * REACH]>,
}

impl Between {
    const PHASES: usize = 512;

    fn new(to: u32) -> Self {
        let step = Bank::RATE as f64 / to as f64;
        let cutoff = (1.0 / step).min(1.0) * if step == 1.0 { 1.0 } else { 0.95 };
        let table = (0..=Self::PHASES)
            .map(|p| {
                let place = p as f64 / Self::PHASES as f64;
                let mut row: [f64; 2 * REACH] = std::array::from_fn(|i| {
                    let x = i as f64 - (REACH - 1) as f64 - place;
                    let t = std::f64::consts::PI * x;
                    let sinc = if x == 0.0 { cutoff } else { (t * cutoff).sin() / t };
                    sinc * (t / REACH as f64 / 2.0).cos().max(0.0).powi(2)
                });
                let sum: f64 = row.iter().sum();
                row.iter_mut().for_each(|v| *v /= sum);
                row.map(|v| v as f32)
            })
            .collect();
        Self { recent: [[0.0; 2]; 2 * REACH], place: 0.0, step, table }
    }

    /// The next frame, taking as many from `source` as it needs.
    fn next(&mut self, mut source: impl FnMut() -> [f32; 2]) -> [f32; 2] {
        self.place += self.step;
        while self.place >= 1.0 {
            self.place -= 1.0;
            self.recent.copy_within(1.., 0);
            self.recent[2 * REACH - 1] = source();
        }
        let row = &self.table[(self.place * Self::PHASES as f64).round() as usize];
        let mut out = [0.0; 2];
        for (w, r) in row.iter().zip(&self.recent) {
            out[0] += w * r[0];
            out[1] += w * r[1];
        }
        out
    }
}

fn start<T: SizedSample + FromSample<f32>>(device: &cpal::Device, config: cpal::StreamConfig, shared: &Arc<Shared>) -> Result<cpal::Stream, cpal::Error> {
    let s = shared.clone();
    let on_error = shared.clone();
    let channels = config.channels.max(1) as usize;
    let ramp = 1.0 / (config.sample_rate as f32 * 0.004);
    let mut hurried = false;
    let mut bank: Option<Arc<Bank>> = None;
    let mut pos = 0usize;
    let mut fade = 0.0f32;
    let mut smooth = 0.0f32;
    let mut mixer = Mixer { gains: [1.0; 4], split: 0.0, peaks: [0.0; 4] };
    let mut between = Between::new(config.sample_rate);
    device.build_output_stream::<T, _, _>(
        config,
        move |data, _| {
            if !std::mem::replace(&mut hurried, true) {
                hurry();
            }
            let volume = f32::from_bits(s.volume.load(Relaxed));
            let targets = s.gains.each_ref().map(|g| f32::from_bits(g.load(Relaxed)));
            let ready = bank.as_ref().map_or(0, |b| b.ready());
            let (mut sum, mut n) = (0.0f32, 0u32);
            for frame in data.chunks_mut(channels) {
                let swapping = s.swap.load(Acquire);
                let seeking = s.seek.load(Relaxed) != NO_SEEK;
                let want = if s.playing.load(Relaxed) && !swapping && !seeking { 1.0 } else { 0.0 };
                fade += (want - fade).clamp(-ramp, ramp);
                if fade <= 0.0 {
                    // Silent: the only moment it is safe to change anything.
                    if swapping && let Ok(mut next) = s.next.try_lock() {
                        let old = std::mem::replace(&mut bank, next.take());
                        s.swap.store(false, Release);
                        drop(next);
                        if let Some(old) = old
                            && let Ok(mut r) = s.retired.try_lock()
                            && r.len() < r.capacity()
                        {
                            r.push(old);
                        }
                    } else if seeking && !swapping {
                        pos = s.seek.swap(NO_SEEK, Relaxed) as usize;
                    }
                }
                let mut v = [0.0; 2];
                if fade > 0.0
                    && let Some(b) = &bank
                {
                    v = between.next(|| {
                        let v = if pos < b.frames() { mixer.frame(b, pos, ready, &targets) } else { [0.0; 2] };
                        pos += 1;
                        v
                    });
                    if pos >= b.frames() + REACH {
                        s.ended.store(true, Relaxed);
                    }
                }
                smooth += (volume - smooth) * 0.002;
                sum += v[0] * v[0] + v[1] * v[1];
                n += 2;
                let g = fade * gain(smooth);
                for (c, out) in frame.iter_mut().enumerate() {
                    let x = if channels == 1 { (v[0] + v[1]) * 0.5 } else if c < 2 { v[c] } else { 0.0 };
                    *out = T::from_sample((x * g).clamp(-1.0, 1.0));
                }
            }
            if !s.swap.load(Relaxed) && s.seek.load(Relaxed) == NO_SEEK {
                s.position.store(pos as u64, Relaxed);
            }
            s.level.store((sum / n.max(1) as f32).sqrt().to_bits(), Relaxed);
            for (to, p) in s.peaks.iter().zip(&mut mixer.peaks) {
                to.store(std::mem::take(p).to_bits(), Relaxed);
            }
        },
        move |e| {
            if !matches!(e.kind(), cpal::ErrorKind::Xrun | cpal::ErrorKind::RealtimeDenied | cpal::ErrorKind::DeviceChanged) {
                on_error.broken.store(true, Relaxed);
            }
        },
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn other_rates_keep_the_tone() {
        for rate in [44_100, 48_000, 96_000] {
            let mut between = Between::new(rate);
            let mut i = 0;
            let out: Vec<f32> = (0..rate as usize / 2)
                .map(|_| {
                    between.next(|| {
                        i += 1;
                        let v = (TAU * 1000.0 * i as f32 / Bank::RATE as f32).sin();
                        [v, v]
                    })[0]
                })
                .collect();
            // What is left after taking away the best fitting tone.
            let steady = &out[1000..1000 + rate as usize / 10];
            let part = |f: fn(f32) -> f32| {
                steady.iter().enumerate().map(|(i, v)| v * f(TAU * 1000.0 * i as f32 / rate as f32)).sum::<f32>() * 2.0 / steady.len() as f32
            };
            let (s, c) = (part(f32::sin), part(f32::cos));
            let worst = steady.iter().enumerate().fold(0f32, |w, (i, v)| {
                let a = TAU * 1000.0 * i as f32 / rate as f32;
                w.max((v - s * a.sin() - c * a.cos()).abs())
            });
            assert!((s.hypot(c) - 1.0).abs() < 0.002 && worst < 0.004, "{rate}: {} {worst}", s.hypot(c));
        }
    }

    #[test]
    fn muted_stems_are_silent_and_the_song_fills_the_rest() {
        let tone = |k: f32| -> [Vec<f32>; 2] { [vec![k; 40_000], vec![k; 40_000]] };
        let bank = Arc::new(Bank::new(&tone(0.5)));
        let mut mixer = Mixer { gains: [1.0; 4], split: 0.0, peaks: [0.0; 4] };
        for i in 0..5000 {
            assert!((mixer.frame(&bank, i, bank.ready(), &[0.0; 4])[0] - 0.5).abs() < 1e-3);
        }
        let stems = [tone(0.2), tone(0.1), tone(0.1), tone(0.1)];
        crate::bank::Filler::new(bank.clone()).push(stems.each_ref());
        let last = (5000..20_000).map(|i| mixer.frame(&bank, i, bank.ready(), &[1.0, 0.0, 0.0, 0.0])[0]).last();
        assert!((last.unwrap() - 0.2).abs() < 1e-3);
    }
}
