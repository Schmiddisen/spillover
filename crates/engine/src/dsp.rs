//! Resampling, spectra and the mel scale, matching torch and torchaudio.

use std::cell::RefCell;
use std::f64::consts::PI;
use std::sync::{Arc, LazyLock};

use rayon::prelude::*;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::model::{BINS, HOP, WINDOW};

pub type C32 = Complex<f32>;

#[derive(Clone, Copy)]
pub enum Taper {
    /// torchaudio's default.
    Hann,
    Kaiser(f64),
}

#[derive(Clone, Copy)]
pub struct Quality {
    pub zeros: f64,
    pub rolloff: f64,
    pub taper: Taper,
}

/// What the encoder was trained with.
pub const PLAIN: Quality = Quality { zeros: 6.0, rolloff: 0.99, taper: Taper::Hann };
/// For whole songs.
pub const FINE: Quality = Quality { zeros: 64.0, rolloff: 0.95, taper: Taper::Kaiser(14.77) };

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, q) = (1.0, 1.0, x * x / 4.0);
    for k in 1..200 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// Windowed-sinc resampling.
pub fn resample(x: &[f32], from: u32, to: u32, quality: Quality) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let gcd = |mut a: usize, mut b: usize| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let g = gcd(from as usize, to as usize);
    let (from, to) = (from as usize / g, to as usize / g);
    let base = from.min(to) as f64 * quality.rolloff;
    let width = (quality.zeros * from as f64 / base).ceil() as isize;
    let whole = match quality.taper {
        Taper::Hann => 1.0,
        Taper::Kaiser(beta) => bessel_i0(beta),
    };
    // One filter per output phase.
    let taps = 2 * width as usize + 1;
    let filters: Vec<(isize, Vec<f32>)> = (0..to)
        .into_par_iter()
        .map(|phase| {
            let centre = phase as f64 * from as f64 / to as f64;
            let first = centre.floor() as isize - width;
            let filter = (0..taps + 1)
                .map(|i| {
                    let t = (first + i as isize) as f64 - centre;
                    let t = t / from as f64 * base;
                    if t.abs() >= quality.zeros {
                        return 0.0;
                    }
                    let taper = match quality.taper {
                        Taper::Hann => (t * PI / quality.zeros / 2.0).cos().powi(2),
                        Taper::Kaiser(beta) => bessel_i0(beta * (1.0 - (t / quality.zeros).powi(2)).max(0.0).sqrt()) / whole,
                    };
                    let sinc = if t == 0.0 { 1.0 } else { (PI * t).sin() / (PI * t) };
                    (sinc * taper * base / from as f64) as f32
                })
                .collect();
            (first, filter)
        })
        .collect();
    let len = (to * x.len()).div_ceil(from);
    let mut out = vec![0f32; len];
    out.par_chunks_mut(4096).enumerate().for_each(|(c, out)| {
        for (i, y) in out.iter_mut().enumerate() {
            let n = c * 4096 + i;
            let (first, filter) = &filters[n % to];
            let at = (n / to * from) as isize + first;
            let skip = (-at).max(0) as usize;
            let src = &x[(at.max(0) as usize).min(x.len())..];
            let filter = &filter[skip.min(filter.len())..];
            // Eight sums side by side, which compilers turn into vector code.
            let n = src.len().min(filter.len());
            let mut sums = [0f32; 8];
            let ((a, a_rest), (b, b_rest)) = (src[..n].as_chunks::<8>(), filter[..n].as_chunks::<8>());
            let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
            for (a, b) in a.iter().zip(b) {
                for k in 0..8 {
                    sums[k] += a[k] * b[k];
                }
            }
            *y = sums.iter().sum::<f32>() + rest;
        }
    });
    out
}

/// Index into `len` samples mirrored at both ends.
pub fn mirror(i: isize, len: usize) -> usize {
    let last = len as isize - 1;
    if last <= 0 {
        return 0;
    }
    let i = i.rem_euclid(2 * last);
    (if i > last { 2 * last - i } else { i }) as usize
}

fn hann(n: usize) -> Vec<f32> {
    (0..n).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos()) as f32).collect()
}

struct Plans {
    window: Vec<f32>,
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
}

fn plans(n: usize) -> Plans {
    let mut planner = RealFftPlanner::new();
    Plans { window: hann(n), forward: planner.plan_fft_forward(n), inverse: planner.plan_fft_inverse(n) }
}

static SONG: LazyLock<Plans> = LazyLock::new(|| plans(WINDOW));

/// Frames of a centred spectrum of `samples`.
pub fn frames(samples: usize) -> usize {
    samples / HOP + 1
}

/// Spectrum of `x`, as [frame][bin].
pub fn stft(x: &[f32]) -> Vec<C32> {
    let p = &*SONG;
    let mut out = vec![C32::default(); frames(x.len()) * BINS];
    out.par_chunks_mut(BINS).enumerate().for_each_init(
        || (vec![0f32; WINDOW], p.forward.make_scratch_vec()),
        |(buf, scratch), (t, out)| {
            let start = (t * HOP) as isize - (WINDOW / 2) as isize;
            for (i, (b, w)) in buf.iter_mut().zip(&p.window).enumerate() {
                *b = x[mirror(start + i as isize, x.len())] * w;
            }
            p.forward.process_with_scratch(buf, out, scratch).expect("the sizes are fixed");
        },
    );
    out
}

/// The `samples` that have `spectrum`, [frame][bin].
pub fn istft(spectrum: &[C32], samples: usize) -> Vec<f32> {
    let p = &*SONG;
    let count = spectrum.len() / BINS;
    let mut pieces = vec![0f32; count * WINDOW];
    pieces.par_chunks_mut(WINDOW).zip(spectrum.par_chunks(BINS)).for_each_init(
        || (vec![C32::default(); BINS], p.inverse.make_scratch_vec()),
        |(bins, scratch), (out, spectrum)| {
            bins.copy_from_slice(spectrum);
            bins[0].im = 0.0;
            bins[BINS - 1].im = 0.0;
            p.inverse.process_with_scratch(bins, out, scratch).expect("the sizes are fixed");
            for (o, w) in out.iter_mut().zip(&p.window) {
                *o *= w / WINDOW as f32;
            }
        },
    );
    let mut out = vec![0f32; samples];
    out.par_chunks_mut(HOP).enumerate().for_each(|(block, out)| {
        // Every frame that reaches this block of one hop.
        let at = block * HOP + WINDOW / 2;
        let first = if at < WINDOW { 0 } else { (at - WINDOW) / HOP + 1 };
        let mut weight = [0f32; HOP];
        for t in first..count.min((at + HOP).div_ceil(HOP)) {
            let start = t * HOP;
            let piece = &pieces[t * WINDOW..(t + 1) * WINDOW];
            for i in start.saturating_sub(at)..out.len().min(start + WINDOW - at) {
                let k = at + i - start;
                out[i] += piece[k];
                weight[i] += p.window[k] * p.window[k];
            }
        }
        for (o, w) in out.iter_mut().zip(weight) {
            *o /= w.max(1e-11);
        }
    });
    out
}

pub const MELS: usize = 128;
const MEL_WINDOW: usize = 1024;
const MEL_HOP: usize = 240;
pub const MEL_RATE: u32 = 24_000;

static VOICE: LazyLock<Plans> = LazyLock::new(|| plans(MEL_WINDOW));

/// Slaney's mel filters, as [bin][mel].
static FILTERS: LazyLock<Vec<f32>> = LazyLock::new(|| {
    let bins = MEL_WINDOW / 2 + 1;
    let top = MEL_RATE as f64 / 2.0;
    let step = 200.0 / 3.0;
    let log_step = 6.4f64.ln() / 27.0;
    let to_mel = |hz: f64| if hz >= 1000.0 { 15.0 + (hz / 1000.0).ln() / log_step } else { hz / step };
    let to_hz = |mel: f64| if mel >= 15.0 { 1000.0 * (log_step * (mel - 15.0)).exp() } else { mel * step };
    let points: Vec<f64> = (0..MELS + 2).map(|i| to_hz(to_mel(top) * i as f64 / (MELS + 1) as f64)).collect();
    let mut out = vec![0f32; bins * MELS];
    for b in 0..bins {
        let hz = top * b as f64 / (bins - 1) as f64;
        for m in 0..MELS {
            let (lo, mid, hi) = (points[m], points[m + 1], points[m + 2]);
            let v = ((hz - lo) / (mid - lo)).min((hi - hz) / (hi - mid)).max(0.0);
            out[b * MELS + m] = (v * 2.0 / (hi - lo)) as f32;
        }
    }
    out
});

/// Normalised log-mel spectrogram of mono audio at [`MEL_RATE`], as [frame][mel].
pub fn log_mel(x: &[f32]) -> Vec<f32> {
    const MEAN: f32 = -4.089_995;
    const DEVIATION: f32 = 2.024_227_7;
    thread_local!(static SCRATCH: RefCell<(Vec<f32>, Vec<C32>, Vec<C32>)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) });
    let p = &*VOICE;
    let bins = MEL_WINDOW / 2 + 1;
    let pad = (MEL_WINDOW - MEL_HOP) / 2;
    let count = (x.len() + 2 * pad - MEL_WINDOW) / MEL_HOP + 1;
    let mut out = vec![0f32; count * MELS];
    out.par_chunks_mut(MELS).enumerate().for_each(|(t, out)| {
        SCRATCH.with_borrow_mut(|(buf, spectrum, scratch)| {
            buf.resize(MEL_WINDOW, 0.0);
            spectrum.resize(bins, C32::default());
            scratch.resize(p.forward.get_scratch_len(), C32::default());
            for (i, (b, w)) in buf.iter_mut().zip(&p.window).enumerate() {
                *b = x[mirror((t * MEL_HOP + i) as isize - pad as isize, x.len())] * w;
            }
            p.forward.process_with_scratch(buf, spectrum, scratch).expect("the sizes are fixed");
            for (c, filter) in spectrum.iter().zip(FILTERS.chunks(MELS)) {
                let magnitude = (c.norm_sqr() + 1e-9).sqrt();
                for (o, f) in out.iter_mut().zip(filter) {
                    *o += magnitude * f;
                }
            }
            for o in out {
                *o = (o.max(1e-5).ln() - MEAN) / DEVIATION;
            }
        });
    });
    out
}
