//! Splits whole songs: cuts them into overlapping chunks, runs the networks on
//! each, and fades the results into one another.

use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::checkpoint::Checkpoint;
use crate::cpu::Cpu;
use crate::decode::Audio;
use crate::dsp::{self, C32};
use crate::gpu::Gpu;
use crate::model::{BINS, CHUNK, EncoderShape, HOP, Model, PATCH, PATCHES, Quality, RATE, Stem, WINDOW, Weights};
use crate::net::{Backend, Encoder, Peek, Rotary, Separator, pad};
use crate::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// The GPU, or the processor if there is no suitable GPU.
    Auto,
    Gpu,
    Cpu,
}

#[derive(Debug, Clone)]
pub struct Options {
    pub model: Model,
    pub device: Device,
    /// Name of the GPU to use, one of [`crate::gpus`]. The best one if not said, or if it is gone.
    pub gpu: Option<String>,
    /// Stems to separate. The large model skips the networks it does not need.
    pub stems: Vec<Stem>,
    /// Whether the networks take turns on the GPU, which needs less memory and more time, and
    /// gives the same stems. If not said, they do on small graphics cards. They always do once
    /// memory ran out.
    pub turns: Option<bool>,
}

/// Separated stems, at the rate and length of the song.
pub type Stems = Vec<(Stem, [Vec<f32>; 2])>;

/// The network's answer at some point, much reduced: energy per stem, moment and pitch.
#[derive(Debug, Clone)]
pub struct Look {
    /// What `energy` is about. A network that only knows one stem also says what is left.
    pub stem: Option<Stem>,
    /// [`Look::TIMES`] by [`Look::PITCHES`], low pitches first.
    pub energy: Vec<f32>,
}

impl Look {
    pub const TIMES: usize = 200;
    pub const PITCHES: usize = 48;
    /// Song frames per time.
    const STEP: usize = 4;
}

#[derive(Debug, Clone)]
pub enum Event {
    /// Work on a chunk begins. Places are in samples at 44.1 kHz. The first chunks may start
    /// before the song. `mix` is the energy of the song itself in the [`CHUNK`] from `start`
    /// on, or from the beginning of the song if that comes later.
    Chunk { index: usize, count: usize, start: i64, len: usize, mix: Look },
    /// The encoder has listened to the chunk.
    Heard,
    /// The network has an opinion on who plays what, after `layer` of `layers`
    /// in one pass, which is `step` of the `steps` of this chunk.
    Look { looks: Vec<Look>, layer: usize, layers: usize, step: usize, steps: usize },
    /// This part of the stems is final. `ahead` follows it, and will be heard again.
    Done { start: usize, stems: Stems, ahead: Stems },
}

/// A loaded model, ready for songs.
pub struct Splitter {
    /// Gone while it is being replaced.
    engine: Option<Box<dyn Engine + Send>>,
    folders: Vec<PathBuf>,
    options: Options,
    /// Whether the GPU ran out of memory with everything on it.
    tight: bool,
    pub model: Model,
    /// What it runs on, for people.
    pub device: String,
    /// Why that is the processor, if a GPU was tried.
    pub trouble: Option<String>,
    stems: Vec<Stem>,
}

/// NVIDIA's Vulkan driver watches what runs on a device, and after about 15,000 kernels it
/// swaps in versions that count what they do. Products of matrices then take many times as
/// long, for as long as it pleases. It has no switch for that, but it starts over with every
/// device, so a new one is opened before that happens. That takes less than a second.
const PATIENCE: u32 = 14_000;

/// An engine, what it runs on, and why not on the GPU.
type Loaded = (Box<dyn Engine + Send>, String, Option<String>);

trait Engine {
    /// Kernels run on a device that has only so much [`PATIENCE`].
    fn worked(&self) -> u32;
    /// Stems in the order `chunk` returns them.
    fn stems(&self) -> Vec<Stem>;
    fn trouble(&self) -> Option<String>;
    /// Separates [`CHUNK`] samples, of which `samples` are real.
    fn chunk(&mut self, mix: &[Vec<f32>; 2], samples: usize, passes: usize, looks: bool, tell: &mut dyn FnMut(Event), stop: &dyn Fn() -> bool) -> Option<Vec<[Vec<f32>; 2]>>;
}

/// Where a complete copy of `weights` lies, if anywhere.
pub fn locate(folders: &[PathBuf], weights: Weights) -> Option<PathBuf> {
    folders.iter().map(|f| f.join(weights.file)).find(|p| Path::metadata(p).is_ok_and(|m| m.len() == weights.bytes))
}

fn find(folders: &[PathBuf], weights: Weights) -> Result<PathBuf, Error> {
    locate(folders, weights).ok_or_else(|| Error::Weights(format!("{} is missing", weights.file)))
}

impl Splitter {
    /// Loads the weights, whose files may lie in any of `folders`.
    pub fn load(folders: &[PathBuf], options: &Options) -> Result<Self, Error> {
        let mut tight = options.turns == Some(true);
        let (engine, device, trouble) = Self::engine(folders, options, &mut tight)?;
        let stems = if options.stems.is_empty() { Stem::ALL.to_vec() } else { options.stems.clone() };
        Ok(Self { engine: Some(engine), folders: folders.to_vec(), options: options.clone(), tight, model: options.model, device, trouble, stems })
    }

    fn engine(folders: &[PathBuf], options: &Options, tight: &mut bool) -> Result<Loaded, Error> {
        match options.device {
            Device::Cpu => Ok((Self::on_cpu(folders, options)?, cpu_name(), None)),
            _ => match Self::on_gpu(folders, options, *tight).or_else(|e| {
                if *tight || !short_of_memory(&e.to_string()) {
                    return Err(e);
                }
                *tight = true;
                Self::on_gpu(folders, options, true)
            }) {
                Err(Error::Gpu(e)) if options.device == Device::Auto => Ok((Self::on_cpu(folders, options)?, cpu_name(), Some(e))),
                other => other.map(|(engine, name)| (engine, name, None)),
            },
        }
    }

    /// The engine, fresh if the next chunk would outlast the [`PATIENCE`] of the driver.
    fn ready(&mut self, next: u32) -> Result<&mut (dyn Engine + Send + 'static), Error> {
        if self.engine.as_ref().is_some_and(|e| e.worked() > 0 && e.worked() + next > PATIENCE) {
            // Both at once may not fit into its memory.
            self.engine = None;
        }
        let engine = match self.engine.take() {
            Some(e) => e,
            None => {
                let (engine, device, trouble) = Self::engine(&self.folders, &self.options, &mut self.tight)?;
                self.device = device;
                // Kept if it is why the processor was chosen earlier.
                self.trouble = trouble.or(self.trouble.take());
                engine
            }
        };
        Ok(&mut **self.engine.insert(engine))
    }

    fn on_cpu(folders: &[PathBuf], options: &Options) -> Result<Box<dyn Engine + Send>, Error> {
        Ok(Box::new(Nets::load(Cpu, folders, options, false)?))
    }

    fn on_gpu(folders: &[PathBuf], options: &Options, tight: bool) -> Result<(Box<dyn Engine + Send>, String), Error> {
        let (gpu, name) = Gpu::open(options.gpu.as_deref())?;
        let tight = tight || options.turns.is_none() && gpu.memory.is_some_and(|m| m < options.model.memory());
        let nets = Nets::load(gpu, folders, options, tight)?;
        match nets.on.trouble() {
            Some(e) => Err(Error::Gpu(e)),
            None => Ok((Box::new(nets), name)),
        }
    }

    /// Separates one chunk of 8 seconds, for comparisons with the original.
    #[doc(hidden)]
    pub fn chunk(&mut self, mix: &[Vec<f32>; 2], passes: usize, looks: bool) -> Vec<(Stem, [Vec<f32>; 2])> {
        let engine = self.ready(0).expect("loads");
        let out = engine.chunk(mix, CHUNK, passes, looks, &mut |_| {}, &|| false).expect("nobody stops it");
        assert_eq!(engine.trouble(), None);
        engine.stems().into_iter().zip(out).collect()
    }

    /// Splits a song. `tell` hears how it goes, and may see the network think if `looks`.
    pub fn split(&mut self, song: &Audio, quality: Quality, looks: bool, tell: &mut dyn FnMut(Event), stop: &dyn Fn() -> bool) -> Result<Stems, Error> {
        if song.is_empty() {
            return Err(Error::Empty);
        }
        let mix = song.channels.each_ref().map(|c| dsp::resample(c, song.rate, RATE, dsp::FINE));
        let samples = mix[0].len();
        let hop = CHUNK / quality.overlap();
        let margin = CHUNK - hop;
        let padding = if samples > 2 * margin { margin } else { 0 };
        let whole = samples + 2 * padding;
        let starts: Vec<usize> = (0..padding + samples).step_by(hop).collect();
        let names = self.ready(0)?.stems();
        let (mut took, mut troubles) = (0, 0);
        let mut total: Vec<[Vec<f32>; 2]> = names.iter().map(|_| [vec![0f32; whole], vec![0f32; whole]]).collect();
        let mut weight = vec![0f32; whole];
        let mut settled = 0;
        // The large model has no network for the rest: it is what the others leave.
        let rest = self.model == Model::Large && self.stems.contains(&Stem::Other);
        for (index, &start) in starts.iter().enumerate() {
            let end = (start + CHUNK).min(whole);
            let len = end - start;
            // Told before anything slow, such as opening the device anew.
            let seen = start.saturating_sub(padding);
            let own: Spectra = mix.iter().map(|c| dsp::stft(&(seen..seen + CHUNK).map(|i| c.get(i).copied().unwrap_or(0.0)).collect::<Vec<f32>>())).collect();
            let own = look(&own, dsp::frames(CHUNK), 1, &[]).remove(0);
            tell(Event::Chunk { index, count: starts.len(), start: start as i64 - padding as i64, len, mix: own });
            // What a last, short chunk lacks is mirrored if it is long enough.
            let chunk = mix.each_ref().map(|c| {
                let at = |i: usize| c[dsp::mirror((start + i) as isize - padding as isize, samples)];
                (0..CHUNK)
                    .map(|i| match i {
                        i if i < len => at(i),
                        _ if len > CHUNK / 2 => at(dsp::mirror(i as isize, len)),
                        _ => 0.0,
                    })
                    .collect::<Vec<f32>>()
            });
            let estimates = loop {
                let engine = self.ready(took)?;
                let before = engine.worked();
                let estimates = engine.chunk(&chunk, len, quality.passes(), looks, tell, stop);
                let trouble = engine.trouble();
                took = engine.worked().saturating_sub(before);
                let Some(e) = trouble else { break estimates.ok_or(Error::Stopped)? };
                self.engine = None;
                if !self.tight && short_of_memory(&e) {
                    self.tight = true;
                    continue;
                }
                self.trouble = Some(e.clone());
                troubles += 1;
                // GPUs get lost when the computer sleeps, and share their memory with games.
                match (troubles, self.options.device) {
                    (1, _) => {}
                    (2, Device::Auto) => self.options.device = Device::Cpu,
                    _ => return Err(Error::Gpu(e)),
                }
            };
            let window = fade(len, start == 0, end == whole);
            for (total, estimate) in total.iter_mut().zip(&estimates) {
                for (t, e) in total.iter_mut().zip(estimate) {
                    for ((t, e), w) in t[start..end].iter_mut().zip(e).zip(&window) {
                        *t += e * w;
                    }
                }
            }
            weight[start..end].iter_mut().zip(&window).for_each(|(t, w)| *t += w);
            // Nothing after this chunk changes what lies before the next one.
            let next = starts.get(index + 1).copied().unwrap_or(whole);
            for t in total.iter_mut().flatten() {
                t[settled..next].iter_mut().zip(&weight[settled..next]).for_each(|(t, w)| *t /= w);
            }
            // The first chunks start before the song, and may settle nothing.
            let from = settled.max(padding);
            let part = from..next.min(padding + samples).max(from);
            let ahead = part.end..end.min(padding + samples).max(part.end);
            if !part.is_empty() {
                let cut = |part: Range<usize>, draft: bool| {
                    let weigh = |i: usize, t: f32| if draft { t / weight[i].max(1e-3) } else { t };
                    let mut stems: Stems = names.iter().zip(&total).map(|(s, t)| (*s, t.each_ref().map(|c| part.clone().map(|i| weigh(i, c[i])).collect()))).collect();
                    if rest {
                        let own = mix.each_ref().map(|c| c[part.start - padding..part.end - padding].to_vec());
                        let left = remainder(own, &stems);
                        stems.push((Stem::Other, left));
                    }
                    stems
                };
                tell(Event::Done { start: part.start - padding, stems: cut(part, false), ahead: cut(ahead, true) });
            }
            settled = next;
        }

        let mut stems: Stems = names
            .iter()
            .zip(total)
            .map(|(name, t)| {
                let back = t.map(|c| {
                    let mut c = dsp::resample(&c[padding..padding + samples], RATE, song.rate, dsp::FINE);
                    c.resize(song.len(), 0.0);
                    c
                });
                (*name, back)
            })
            .collect();
        if rest {
            let left = remainder(song.channels.clone(), &stems);
            stems.push((Stem::Other, left));
        }
        stems.retain(|(s, _)| self.stems.contains(s));
        stems.sort_by_key(|(s, _)| self.stems.iter().position(|o| o == s));
        Ok(stems)
    }
}

fn short_of_memory(trouble: &str) -> bool {
    trouble.to_lowercase().contains("memory")
}

/// What `stems` leave of a song.
fn remainder(mut song: [Vec<f32>; 2], stems: &Stems) -> [Vec<f32>; 2] {
    for (_, stem) in stems {
        for (r, s) in song.iter_mut().zip(stem) {
            r.iter_mut().zip(s).for_each(|(r, s)| *r -= s);
        }
    }
    song
}

pub fn cpu_name() -> String {
    format!("CPU, {} threads", rayon::current_num_threads())
}

/// Weights of a chunk, which fades in and out except at the ends of the song.
fn fade(len: usize, first: bool, last: bool) -> Vec<f32> {
    let edge = CHUNK / 10;
    (0..len)
        .map(|i| {
            let rise = if first { 1.0 } else { i as f32 / (edge - 1) as f32 };
            let fall = if last { 1.0 } else { (len - 1 - i) as f32 / (edge - 1) as f32 };
            rise.min(fall).min(1.0)
        })
        .collect()
}

/// The networks of a model on some backend.
struct Nets<B: Backend> {
    on: B,
    /// Where memory is tight, it is only there while it listens.
    encoder: Option<Encoder<B::W>>,
    encoder_file: Option<Checkpoint>,
    encoder_shape: EncoderShape,
    separators: Vec<(&'static [Stem], Separator<B::W>)>,
    time_rotary: Rotary<B::W>,
    /// By number of steps: the last chunk of a song may be shorter.
    encoder_rotary: HashMap<usize, Rotary<B::W>>,
}

impl<B: Backend> Nets<B> {
    fn load(on: B, folders: &[PathBuf], options: &Options, tight: bool) -> Result<Self, Error> {
        let (encoder_shape, file) = options.model.encoder();
        let file = Checkpoint::open(&find(folders, file)?)?;
        // Loaded either way, which shows that the file is right and that there is room.
        let mut encoder = Some(Encoder::load(&file, encoder_shape, &on)?);
        if tight {
            encoder = None;
            on.clear();
        }
        let encoder_file = tight.then_some(file);
        let (shape, files) = options.model.separators();
        let all = options.stems.is_empty() || (options.model == Model::Large && options.stems.contains(&Stem::Other));
        let separators = files
            .iter()
            .filter(|(stems, _)| all || stems.iter().any(|s| options.stems.contains(s)))
            .map(|(stems, file)| Ok((*stems, Separator::load(&Checkpoint::open(&find(folders, *file)?)?, shape, &on)?)))
            .collect::<Result<Vec<_>, Error>>()?;
        let time_rotary = separators[0].1.time_rotary(&on, dsp::frames(CHUNK));
        Ok(Self { on, encoder, encoder_file, encoder_shape, separators, time_rotary, encoder_rotary: HashMap::new() })
    }

    fn listen(&mut self, mix: &[Vec<f32>; 2], samples: usize, stop: &dyn Fn() -> bool) -> Option<(B::T, usize)> {
        let mono: Vec<f32> = mix[0][..samples].iter().zip(&mix[1]).map(|(l, r)| (l + r) * 0.5).collect();
        let mut mono = dsp::resample(&mono, RATE, dsp::MEL_RATE, dsp::PLAIN);
        let step = PATCH.0 * 240;
        mono.resize(mono.len().max(step), 0.0);
        let mel = dsp::log_mel(&mono);
        let steps = mel.len() / dsp::MELS / PATCH.0;
        let frames = samples.div_ceil(HOP);
        let at: Vec<(u32, f32)> = (0..frames)
            .map(|i| {
                let seconds = i as f64 * HOP as f64 / RATE as f64;
                let place = (seconds * dsp::MEL_RATE as f64 - (step - 1) as f64 / 2.0) / step as f64;
                let place = place.clamp(0.0, (steps - 1) as f64);
                (place as u32, place.fract() as f32)
            })
            .collect();
        let mut fetched = None;
        if let Some(file) = &self.encoder_file {
            self.on.clear();
            fetched = Some(Encoder::load(file, self.encoder_shape, &self.on).expect("it did before"));
        }
        let encoder = self.encoder.as_ref().or(fetched.as_ref())?;
        let rotary = self.encoder_rotary.entry(steps).or_insert_with(|| encoder.rotary(&self.on, steps));
        debug_assert_eq!(rotary.positions, steps * PATCHES);
        let features = encoder.run(&self.on, &mel, rotary, &at, stop)?;
        if fetched.take().is_some() {
            self.on.clear();
        }
        Some((features, frames))
    }
}

/// Spectra of sources, [source * 2 + channel][frame][bin].
type Spectra = Vec<Vec<C32>>;

/// Masks applied to the spectra: the estimated sources.
fn apply(masks: &[f32], frames: usize, step: usize, spectra: &Spectra, outputs: usize) -> Spectra {
    let inputs = spectra.len() / 2;
    let (half, wide) = (outputs * inputs * 2, pad(outputs * inputs * 4));
    let row = pad(BINS) * wide;
    (0..outputs * 2)
        .into_par_iter()
        .map(|o| {
            let (o, c) = (o / 2, o % 2);
            let mut out = vec![C32::default(); frames * BINS];
            for (t, out) in out.as_chunks_mut::<BINS>().0.iter_mut().enumerate() {
                for i in 0..inputs {
                    let channel = o * inputs * 2 + i * 2 + c;
                    let from = &spectra[i * 2 + c][t * step * BINS..][..BINS];
                    for ((out, m), x) in out.iter_mut().zip(masks[t * row..].chunks_exact(wide)).zip(from) {
                        *out += C32::new(m[channel], m[channel + half]) * x;
                    }
                }
            }
            out
        })
        .collect()
}

/// The bins of the spectrum behind each row of a [`Look`]: even steps in pitch from 40 Hz.
fn pitch_rows() -> Vec<Range<usize>> {
    let bin = |row: usize| {
        let hz = 40.0 * (18_000f32 / 40.0).powf(row as f32 / Look::PITCHES as f32);
        hz * (WINDOW as f32 / RATE as f32)
    };
    (0..Look::PITCHES)
        .map(|row| {
            let (low, high) = (bin(row), bin(row + 1));
            let bins = low.ceil() as usize..high.ceil() as usize;
            // Low notes lie closer together than bins do.
            if bins.is_empty() { (low + high) as usize / 2..(low + high) as usize / 2 + 1 } else { bins }
        })
        .collect()
}

fn look(sources: &Spectra, frames: usize, step: usize, stems: &[Stem]) -> Vec<Look> {
    let rows = pitch_rows();
    sources
        .par_chunks(2)
        .enumerate()
        .map(|(o, source)| {
            let mut energy = vec![0f32; Look::TIMES * Look::PITCHES];
            for (time, out) in energy.as_chunks_mut::<{ Look::PITCHES }>().0.iter_mut().enumerate() {
                let t = (time * Look::STEP / step).min(frames - 1);
                for c in source {
                    let frame = &c[t * BINS..][..BINS];
                    for (out, bins) in out.iter_mut().zip(&rows) {
                        *out += frame[bins.clone()].iter().map(|x| x.norm_sqr()).sum::<f32>();
                    }
                }
            }
            Look { stem: stems.get(o).copied(), energy }
        })
        .collect()
}

impl<B: Backend> Engine for Nets<B>
where
    B::T: Sized,
{
    fn stems(&self) -> Vec<Stem> {
        self.separators.iter().flat_map(|(s, _)| *s).copied().collect()
    }

    fn worked(&self) -> u32 {
        self.on.worked()
    }

    fn trouble(&self) -> Option<String> {
        self.on.trouble()
    }

    fn chunk(&mut self, mix: &[Vec<f32>; 2], samples: usize, passes: usize, looks: bool, tell: &mut dyn FnMut(Event), stop: &dyn Fn() -> bool) -> Option<Vec<[Vec<f32>; 2]>> {
        let (features, heard) = self.listen(mix, samples, stop)?;
        tell(Event::Heard);
        let frames = dsp::frames(CHUNK);
        let mut all = Vec::new();
        let shape = self.separators[0].1.shape;
        let passes = if shape.passes > 0 { passes } else { 1 };
        let per_pass = self.separators[0].1.layers.len() + 1;
        let steps = self.separators.len() * passes * per_pass;
        for (n, (stems, net)) in self.separators.iter().enumerate() {
            let residuals = net.adapt(&self.on, &features, heard);
            let (inputs, outputs) = (shape.inputs(), shape.outputs());
            let share = 1.0 / inputs as f32;
            // Refinement starts from equal shares of the song.
            let mut sources: Vec<Vec<f32>> = (0..inputs * 2).map(|i| mix[i % 2].iter().map(|x| x * share).collect()).collect();
            for pass in 0..passes {
                self.on.retune();
                let spectra: Spectra = sources.iter().map(|s| dsp::stft(s)).collect();
                let wide = pad(inputs * 4);
                let mut packed = vec![0f32; pad(frames) * pad(BINS) * wide];
                packed.par_chunks_mut(pad(BINS) * wide).take(frames).enumerate().for_each(|(t, row)| {
                    for (s, spectrum) in spectra.iter().enumerate() {
                        for (cell, x) in row.chunks_exact_mut(wide).zip(&spectrum[t * BINS..][..BINS]) {
                            cell[s * 2] = x.re;
                            cell[s * 2 + 1] = x.im;
                        }
                    }
                });
                let base = (n * passes + pass) * per_pass;
                let mut peek = |p: Peek| {
                    let looks = look(&apply(&p.masks, p.frames, p.step, &spectra, outputs), p.frames, p.step, stems);
                    tell(Event::Look { looks, layer: p.layer, layers: p.layers, step: base + p.layer + 1, steps });
                };
                let thin = if looks { Look::STEP } else { 0 };
                let masks = net.run(&self.on, &packed, frames, &residuals, pass, &self.time_rotary, thin, &mut peek, stop)?;
                let found = apply(&masks, frames, 1, &spectra, outputs);
                let layers = per_pass - 1;
                tell(Event::Look { looks: look(&found, frames, 1, stems), layer: layers, layers, step: base + per_pass, steps });
                sources = found.iter().map(|s| dsp::istft(s, CHUNK)).collect();
                if shape.passes > 0 {
                    // The estimates have to add up to the song.
                    for c in 0..2 {
                        for i in 0..CHUNK {
                            let sum: f32 = (0..outputs).map(|o| sources[o * 2 + c][i]).sum();
                            let missing = (mix[c][i] - sum) / outputs as f32;
                            (0..outputs).for_each(|o| sources[o * 2 + c][i] += missing);
                        }
                    }
                }
            }
            let mut sources = sources.into_iter();
            for _ in 0..shape.stems {
                if let (Some(l), Some(r)) = (sources.next(), sources.next()) {
                    all.push([l, r].map(|mut c| {
                        c.truncate(samples);
                        c
                    }));
                }
            }
        }
        self.on.report();
        Some(all)
    }
}
