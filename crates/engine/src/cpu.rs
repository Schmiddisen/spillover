//! The networks on the processor, in 32-bit floats.
//!
//! A sequence of tokens goes through a whole block on one core, so that it stays
//! in that core's cache. Weights are used straight from the mapped file.

use std::cell::RefCell;

use rayon::prelude::*;

use crate::checkpoint::Floats;
use crate::model::{FEATURES, PATCHES};
use crate::net::{Activation, Adapter, Axis, Backend, Block, Conv, Downsample, GatedConv, Grid, Linear, Norm, Rotary, Spectral, pad};

pub struct Cpu;

/// Runs `f` compiled for the best vector instructions this processor has.
#[inline(always)]
fn simd<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn avx2<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        #[target_feature(enable = "avx")]
        fn avx<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx2,fma")]
        fn avx512<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512dq") {
            // SAFETY: the processor has these instructions.
            return unsafe { avx512(f) };
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: as above.
            return unsafe { avx2(f) };
        }
        if is_x86_feature_detected!("avx") {
            // SAFETY: as above.
            return unsafe { avx(f) };
        }
    }
    f()
}

#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E + 12_582_912.0) - 12_582_912.0;
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let p = 1.987_569_1e-4;
    let p = p * r + 1.398_199_9e-3;
    let p = p * r + 8.333_452e-3;
    let p = p * r + 4.166_579_6e-2;
    let p = p * r + 1.666_666_5e-1;
    let p = p * r + 5e-1;
    let p = p * r * r + r + 1.0;
    p * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// x times the normal distribution up to x (Abramowitz and Stegun, 7.1.26).
#[inline(always)]
fn gelu(x: f32) -> f32 {
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let p = ((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_8) * t - 0.284_496_72) * t + 0.254_829_6) * t;
    let tail = 0.5 * p * exp(-z * z);
    if x > 0.0 { x - x * tail } else { x * tail }
}

/// `out` (+)= a · bᵀ or a · b, on this core. Steps are between rows and columns.
#[allow(clippy::too_many_arguments)]
fn multiply(m: usize, n: usize, k: usize, out: &mut [f32], out_step: usize, add: bool, a: &[f32], a_step: usize, b: &[f32], b_steps: (usize, usize), scale: f32) {
    assert!(m > 0 && n > 0 && k > 0);
    assert!(out.len() >= (m - 1) * out_step + n && a.len() >= (m - 1) * a_step + k);
    assert!(b.len() > (k - 1) * b_steps.0 + (n - 1) * b_steps.1);
    #[cfg(target_arch = "x86_64")]
    if crate::avx::wanted() {
        // SAFETY: AVX is there, and every element lies within the lengths checked above.
        return unsafe { crate::avx::multiply(m, n, k, out.as_mut_ptr(), out_step, add, a.as_ptr(), a_step, b.as_ptr(), b_steps, scale) };
    }
    // SAFETY: every element touched lies within the lengths checked above.
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            out.as_mut_ptr(),
            1,
            out_step as isize,
            add,
            a.as_ptr(),
            1,
            a_step as isize,
            b.as_ptr(),
            b_steps.1 as isize,
            b_steps.0 as isize,
            1.0,
            scale,
            false,
            false,
            false,
            gemm::Parallelism::None,
        );
    }
}

/// Multiplications per second on all cores, tried for about this many seconds.
pub fn speed(seconds: f64) -> f64 {
    const N: usize = 1024;
    const ROWS: usize = 256;
    let w = vec![1e-3f32; N * N];
    let started = std::time::Instant::now();
    let rounds: usize = (0..rayon::current_num_threads())
        .into_par_iter()
        .map(|_| {
            let (x, mut y) = (vec![1.0f32; ROWS * N], vec![0f32; ROWS * N]);
            let mut n = 0;
            while started.elapsed().as_secs_f64() < seconds {
                multiply(ROWS, N, N, &mut y, N, false, &x, N, &w, (1, N), 1.0);
                n += 1;
            }
            std::hint::black_box(&y);
            n
        })
        .sum();
    (rounds * ROWS * N * N) as f64 / started.elapsed().as_secs_f64()
}

impl Linear<Floats> {
    fn apply(&self, x: &[f32], out: &mut [f32], add: bool) {
        let rows = x.len() / self.n_in;
        multiply(rows, self.n_out, self.n_in, out, self.n_out, add, x, self.n_in, &self.w, (1, self.n_in), 1.0);
        if let Some(b) = &self.b {
            simd(|| {
                for row in out[..rows * self.n_out].chunks_exact_mut(self.n_out) {
                    for (o, b) in row.iter_mut().zip(b.iter()) {
                        *o += b;
                    }
                }
            });
        }
    }
}

#[inline(always)]
fn sum(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let mut sums = [0f32; 16];
    let (chunks, rest) = x.as_chunks::<16>();
    let rest: f32 = rest.iter().map(|v| f(*v)).sum();
    for c in chunks {
        for k in 0..16 {
            sums[k] += f(c[k]);
        }
    }
    sums.iter().sum::<f32>() + rest
}

impl Norm<Floats> {
    /// Without `x`, `out` is normalised in place.
    fn apply(&self, x: Option<&[f32]>, out: &mut [f32]) {
        simd(|| {
            for (i, out) in out.chunks_exact_mut(self.dim).enumerate() {
                if let Some(x) = x {
                    out.copy_from_slice(&x[i * self.dim..][..self.dim]);
                }
                let n = self.dim as f32;
                if let Some(shift) = &self.shift {
                    let mean = sum(out, |v| v) / n;
                    let k = 1.0 / (sum(out, |v| (v - mean) * (v - mean)) / n + self.eps).sqrt();
                    for ((o, s), b) in out.iter_mut().zip(self.scale.iter()).zip(shift.iter()) {
                        *o = (*o - mean) * k * s + b;
                    }
                } else {
                    let k = 1.0 / (sum(out, |v| v * v) / n + self.eps).sqrt();
                    for (o, s) in out.iter_mut().zip(self.scale.iter()) {
                        *o *= k * s;
                    }
                }
            }
        });
    }
}

/// Halves (or keeps) the width of `x`, packing the rows together.
fn activate(kind: Activation, x: &mut [f32], width: usize) -> usize {
    simd(|| match kind {
        Activation::Gelu => {
            for v in x.iter_mut() {
                *v = gelu(*v);
            }
            width
        }
        Activation::GateValue | Activation::ValueGate => {
            let half = width / 2;
            for i in 0..x.len() / width {
                let (done, row) = x.split_at_mut(i * width);
                let (a, b) = row[..width].split_at_mut(half);
                for (a, b) in a.iter_mut().zip(b.iter()) {
                    *a = if kind == Activation::GateValue { silu(*a) * b } else { *a * silu(*b) };
                }
                if i > 0 {
                    done[i * half..][..half].copy_from_slice(a);
                }
            }
            half
        }
    })
}

/// Reused memory of one thread.
#[derive(Default)]
struct Scratch {
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    scores: Vec<f32>,
    row: Vec<f32>,
}

thread_local!(static SCRATCH: RefCell<Scratch> = RefCell::default());

fn room(v: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if v.len() < n {
        v.resize(n, 0.0);
    }
    &mut v[..n]
}

/// Pointer to a tensor whose parts are written by several threads.
#[derive(Clone, Copy)]
struct Shared(*mut f32);
// SAFETY: every user writes only parts no other thread touches.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

impl Shared {
    /// SAFETY: `at..at + len` must be inside the tensor and untouched by others.
    #[allow(clippy::mut_from_ref)]
    unsafe fn part(&self, at: usize, len: usize) -> &mut [f32] {
        // SAFETY: promised by the caller.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(at), len) }
    }
}

struct Heads<'a> {
    heads: usize,
    head: usize,
    /// Width of a row of queries, keys and values.
    width: usize,
    rotary: &'a [f32],
}

impl Heads<'_> {
    fn turn(&self, qkv: &mut [f32], first: usize) {
        let head = self.head;
        simd(|| {
            for (i, row) in qkv.chunks_exact_mut(self.width).enumerate() {
                let table = &self.rotary[(first + i) * head..][..head];
                // Queries, then keys.
                for part in row[..2 * self.heads * head].chunks_exact_mut(head) {
                    for (x, t) in part.as_chunks_mut::<2>().0.iter_mut().zip(table.as_chunks::<2>().0) {
                        (x[0], x[1]) = (x[0] * t[0] - x[1] * t[1], x[0] * t[1] + x[1] * t[0]);
                    }
                }
            }
        });
    }
}

/// Softmax of every row.
fn softmax(scores: &mut [f32], width: usize) {
    simd(|| {
        for row in scores.chunks_exact_mut(width) {
            let mut tops = [f32::MIN; 16];
            for c in row.chunks(16) {
                for (t, v) in tops.iter_mut().zip(c) {
                    *t = if *v > *t { *v } else { *t };
                }
            }
            let top = tops.iter().fold(f32::MIN, |a, b| a.max(*b));
            for v in row.iter_mut() {
                *v = exp(*v - top);
            }
            let k = 1.0 / sum(row, |v| v);
            for v in row.iter_mut() {
                *v *= k;
            }
        }
    });
}

/// Attention of `rows` queries of one head over `n` keys, written to `out`, which has rows of `out_step`.
#[allow(clippy::too_many_arguments)]
fn attend(rows: usize, n: usize, head: usize, true_head: usize, q: (&[f32], usize), k: (&[f32], usize), v: (&[f32], usize), bias: Option<(&[f32], usize)>, out: &mut [f32], out_step: usize, scores: &mut Vec<f32>) {
    let scores = room(scores, rows * n);
    multiply(rows, n, head, scores, n, false, q.0, q.1, k.0, (1, k.1), 1.0 / (true_head as f32).sqrt());
    if let Some((bias, step)) = bias {
        simd(|| {
            for (row, bias) in scores.chunks_exact_mut(n).zip(bias.chunks(step)) {
                for (s, b) in row.iter_mut().zip(bias) {
                    *s += b;
                }
            }
        });
    }
    softmax(scores, n);
    multiply(rows, head, n, out, out_step, false, scores, n, v.0, (v.1, 1), 1.0);
}

/// Queries per call of [`attend`], so that their scores stay in the cache.
const ROWS: usize = 96;

fn feed(norm: &Norm<Floats>, up: &Linear<Floats>, kind: Activation, down: &Linear<Floats>, x: &mut [f32], s: &mut Scratch) {
    let dim = norm.dim;
    for x in x.chunks_mut(64 * dim) {
        let rows = x.len() / dim;
        let a = room(&mut s.a, rows * dim);
        norm.apply(Some(x), a);
        let b = room(&mut s.b, rows * up.n_out);
        up.apply(a, b, false);
        let width = activate(kind, b, up.n_out);
        down.apply(&b[..rows * width], x, true);
    }
}

fn convolve(conv: &Conv<Floats>, x: &[f32], out: &mut [f32], stride: usize) {
    let dim = conv.dim;
    let n = x.len() / dim;
    let reach = conv.kernel / 2;
    simd(|| {
        for (t, out) in out.chunks_exact_mut(dim).enumerate() {
            out.copy_from_slice(&conv.b[..dim]);
            for k in 0..conv.kernel {
                let Some(from) = (t * stride + k).checked_sub(reach).filter(|f| *f < n) else { continue };
                for ((o, x), w) in out.iter_mut().zip(&x[from * dim..][..dim]).zip(&conv.w[k * dim..][..dim]) {
                    *o += x * w;
                }
            }
        }
    });
}

fn gated_conv(c: &GatedConv<Floats>, x: &mut [f32], s: &mut Scratch) {
    let dim = c.norm_in.dim;
    let rows = x.len() / dim;
    let a = room(&mut s.a, rows * dim);
    c.norm_in.apply(Some(x), a);
    let b = room(&mut s.b, rows * 2 * dim);
    c.proj_in.apply(a, b, false);
    simd(|| {
        for (a, b) in a.chunks_exact_mut(dim).zip(b.chunks_exact(2 * dim)) {
            let (value, gate) = b.split_at(dim);
            for ((a, v), g) in a.iter_mut().zip(value).zip(gate) {
                *a = v * sigmoid(*g);
            }
        }
    });
    let b = room(&mut s.b, rows * dim);
    convolve(&c.conv, a, b, 1);
    c.norm_out.apply(None, b);
    simd(|| b.iter_mut().for_each(|v| *v = silu(*v)));
    c.proj_out.apply(b, x, true);
}

/// One sequence through a whole block, on this core.
fn sequence(x: &mut [f32], block: &Block<Floats>, rotary: &[f32], s: &mut Scratch) {
    let (dim, heads, head) = (block.dim, block.heads, block.head);
    let n = x.len() / dim;
    let width = 3 * heads * head;
    let a = room(&mut s.a, n * dim);
    block.norm_attention.apply(Some(x), a);
    let qkv = room(&mut s.b, n * width);
    block.qkv.apply(a, qkv, false);
    Heads { heads, head, width, rotary }.turn(qkv, 0);
    let out = room(&mut s.c, n * heads * head);
    for h in 0..heads {
        for first in (0..n).step_by(ROWS) {
            let rows = ROWS.min(n - first);
            let q = &qkv[first * width + h * head..];
            let k = &qkv[(heads + h) * head..];
            let v = &qkv[(2 * heads + h) * head..];
            attend(rows, n, head, head, (q, width), (k, width), (v, width), None, &mut out[(first * heads + h) * head..], heads * head, &mut s.scores);
        }
    }
    if let Some(gate) = &block.gate {
        let gates = room(&mut s.row, n * gate.n_out);
        gate.apply(a, gates, false);
        simd(|| {
            for ((out, gates), qkv) in out.chunks_exact_mut(heads * head).zip(gates.chunks_exact(gate.n_out)).zip(qkv.chunks_exact(width)) {
                for (h, out) in out.chunks_exact_mut(head).enumerate() {
                    let open = sigmoid(gates[h]);
                    let gain = block.value_gain.as_ref().map_or(0.0, |g| g[h]);
                    for (o, v) in out.iter_mut().zip(&qkv[(2 * heads + h) * head..][..head]) {
                        *o = (*o + gain * v) * open;
                    }
                }
            }
        });
    }
    block.out.apply(out, x, true);
    if let Some(c) = &block.conv {
        gated_conv(c, x, s);
    }
    feed(&block.norm_feed, &block.feed_in, block.activation, &block.feed_out, x, s);
    if let Some(norm) = &block.norm {
        norm.apply(None, x);
    }
}

/// One long sequence, shared by all cores.
fn long_sequence(x: &mut [f32], block: &Block<Floats>, rotary: &[f32]) {
    let (dim, heads, head) = (block.dim, block.heads, block.head);
    let n = x.len() / dim;
    let width = 3 * heads * head;
    const PART: usize = 32;
    let mut qkv = vec![0f32; n * width];
    qkv.par_chunks_mut(PART * width).zip(x.par_chunks(PART * dim)).enumerate().for_each(|(i, (qkv, x))| {
        SCRATCH.with_borrow_mut(|s| {
            let a = room(&mut s.a, x.len());
            block.norm_attention.apply(Some(x), a);
            block.qkv.apply(a, qkv, false);
            Heads { heads, head, width, rotary }.turn(qkv, i * PART);
        });
    });
    let mut out = vec![0f32; n * heads * head];
    let whole = Shared(out.as_mut_ptr());
    let rows = ROWS / 2;
    (0..heads * n.div_ceil(rows)).into_par_iter().for_each(|job| {
        let (h, first) = (job % heads, job / heads * rows);
        let rows = rows.min(n - first);
        SCRATCH.with_borrow_mut(|s| {
            let part = room(&mut s.a, rows * head);
            let q = &qkv[first * width + h * head..];
            let k = &qkv[(heads + h) * head..];
            let v = &qkv[(2 * heads + h) * head..];
            attend(rows, n, head, head, (q, width), (k, width), (v, width), None, part, head, &mut s.scores);
            for (i, row) in part.chunks_exact(head).enumerate() {
                // SAFETY: this head of these rows belongs to this job alone.
                unsafe { whole.part(((first + i) * heads + h) * head, head) }.copy_from_slice(row);
            }
        });
    });
    x.par_chunks_mut(PART * dim).zip(out.par_chunks(PART * heads * head)).for_each(|(x, out)| {
        SCRATCH.with_borrow_mut(|s| {
            block.out.apply(out, x, true);
            feed(&block.norm_feed, &block.feed_in, block.activation, &block.feed_out, x, s);
        });
    });
}

impl Backend for Cpu {
    type W = Floats;
    type T = Vec<f32>;

    fn weights(&self, values: Floats) -> Floats {
        values
    }

    fn embed(&self, patches: &[f32], linear: &Linear<Floats>, norm: &Norm<Floats>) -> Vec<f32> {
        let mut x = vec![0f32; patches.len() / linear.n_in * linear.n_out];
        x.par_chunks_mut(64 * linear.n_out).zip(patches.par_chunks(64 * linear.n_in)).for_each(|(x, p)| {
            linear.apply(p, x, false);
            norm.apply(None, x);
        });
        x
    }

    fn norm(&self, x: &mut Vec<f32>, norm: &Norm<Floats>) {
        x.par_chunks_mut(256 * norm.dim).for_each(|x| norm.apply(None, x));
    }

    fn block(&self, x: &mut Vec<f32>, grid: Grid, axis: Axis, block: &Block<Floats>, rotary: &Rotary<Floats>) {
        let (dim, stride) = (block.dim, grid.stride());
        if grid.bands == 1 {
            // Bands are padded for the others, but a lone sequence is packed.
            return long_sequence(&mut x[..grid.frames * dim], block, &rotary.table);
        }
        match axis {
            Axis::Band => x[..grid.frames * stride * dim].par_chunks_mut(stride * dim).for_each(|x| {
                SCRATCH.with_borrow_mut(|s| sequence(&mut x[..grid.bands * dim], block, &rotary.table, s));
            }),
            Axis::Time => {
                let whole = Shared(x.as_mut_ptr());
                (0..grid.bands).into_par_iter().for_each_init(Vec::new, |own, band| {
                    let own = room(own, grid.frames * dim);
                    // SAFETY: this band belongs to this job alone.
                    let row = |t: usize| unsafe { whole.part((t * stride + band) * dim, dim) };
                    for (t, own) in own.chunks_exact_mut(dim).enumerate() {
                        own.copy_from_slice(row(t));
                    }
                    SCRATCH.with_borrow_mut(|s| sequence(own, block, &rotary.table, s));
                    for (t, own) in own.chunks_exact(dim).enumerate() {
                        row(t).copy_from_slice(own);
                    }
                });
            }
        }
    }

    fn features(&self, steps: usize, layers: usize) -> Vec<f32> {
        vec![0f32; steps * layers * FEATURES]
    }

    fn pool(&self, x: &Vec<f32>, dim: usize, features: &mut Vec<f32>, _steps: usize, layer: usize, layers: usize) {
        let per_patch = FEATURES / PATCHES;
        let group = dim / per_patch;
        features.par_chunks_mut(layers * FEATURES).enumerate().for_each(|(step, out)| {
            let out = &mut out[layer * FEATURES..][..FEATURES];
            for (o, x) in out.iter_mut().zip(x[step * PATCHES * dim..].chunks_exact(group)) {
                *o = x.iter().sum::<f32>() / group as f32;
            }
        });
    }

    fn interpolate(&self, features: &Vec<f32>, steps: usize, layers: usize, at: &[(u32, f32)]) -> Vec<f32> {
        let row = layers * FEATURES;
        let mut out = vec![0f32; at.len() * row];
        out.par_chunks_mut(row).zip(at).for_each(|(out, (left, weight))| {
            let left = *left as usize;
            let right = (left + 1).min(steps - 1);
            simd(|| {
                for ((o, a), b) in out.iter_mut().zip(&features[left * row..][..row]).zip(&features[right * row..][..row]) {
                    *o = a + (b - a) * weight;
                }
                for out in out.as_chunks_mut::<FEATURES>().0 {
                    let mean = sum(out, |v| v) / FEATURES as f32;
                    let k = 1.0 / (sum(out, |v| (v - mean) * (v - mean)) / FEATURES as f32 + 1e-5).sqrt();
                    for o in out {
                        *o = (*o - mean) * k;
                    }
                }
            });
        });
        out
    }

    fn adapt(&self, features: &Vec<f32>, frames: usize, stride: usize, a: &Adapter<Floats>) -> Vec<f32> {
        let dim = a.proj_out.n_out;
        let row = a.layers * FEATURES;
        let mut y = vec![0f32; frames * dim];
        y.par_chunks_mut(16 * dim).enumerate().for_each(|(part, y)| {
            SCRATCH.with_borrow_mut(|s| {
                let rows = y.len() / dim;
                let mixed = room(&mut s.a, rows * FEATURES);
                simd(|| {
                    for (i, out) in mixed.as_chunks_mut::<FEATURES>().0.iter_mut().enumerate() {
                        out.copy_from_slice(&a.bias);
                        let from = &features[(part * 16 + i) * stride * row..][..row];
                        for (f, w) in from.as_chunks::<FEATURES>().0.iter().zip(a.weight.as_chunks::<FEATURES>().0) {
                            for ((o, f), w) in out.iter_mut().zip(f).zip(w) {
                                *o += f * w;
                            }
                        }
                    }
                });
                let b = room(&mut s.b, rows * dim);
                a.proj_in.apply(mixed, b, false);
                activate(Activation::Gelu, b, dim);
                a.proj_out.apply(b, y, false);
            });
        });
        let mut out = vec![0f32; frames * dim];
        convolve(&a.conv, &y, &mut out, 1);
        out
    }

    fn spectrum(&self, spectrum: &[f32]) -> Vec<f32> {
        spectrum.to_vec()
    }

    fn conv(&self, x: &Vec<f32>, grid: Grid, conv: &Linear<Floats>) -> Vec<f32> {
        let dim = conv.n_in / 9;
        let (stride, frames, bands) = (grid.stride(), grid.frames as isize, grid.bands as isize);
        let mut out = vec![0f32; grid.rows() * conv.n_out];
        out.par_chunks_mut(stride * conv.n_out).take(grid.frames).enumerate().for_each(|(t, out)| {
            SCRATCH.with_borrow_mut(|s| {
                // The neighbourhood of a cell, as one long row.
                let near = room(&mut s.a, 128 * conv.n_in);
                for first in (0..grid.bands).step_by(128) {
                    let count = 128.min(grid.bands - first);
                    for (i, near) in near.chunks_exact_mut(conv.n_in).take(count).enumerate() {
                        for (tap, near) in near.chunks_exact_mut(dim).enumerate() {
                            let (t, f) = (t as isize + tap as isize / 3 - 1, (first + i) as isize + tap as isize % 3 - 1);
                            if t < 0 || t >= frames || f < 0 || f >= bands {
                                near.fill(0.0);
                            } else {
                                near.copy_from_slice(&x[(t as usize * stride + f as usize) * dim..][..dim]);
                            }
                        }
                    }
                    conv.apply(&near[..count * conv.n_in], &mut out[first * conv.n_out..], false);
                }
            });
        });
        out
    }

    fn spectral(&self, mut x: Vec<f32>, grid: Grid, a: &Spectral<Floats>) -> Vec<f32> {
        let dim = a.dim;
        let (stride, queries, keys) = (grid.stride(), a.queries, a.keys);
        let width = a.heads * a.wide;
        let out_grid = Grid { frames: grid.frames, bands: queries };
        let mut y = vec![0f32; out_grid.rows() * dim];
        y.par_chunks_mut(out_grid.stride() * dim).zip(x.par_chunks_mut(stride * dim)).take(grid.frames).for_each(|(y, x)| {
            SCRATCH.with_borrow_mut(|s| {
                let y = &mut y[..queries * dim];
                let x = &mut x[..keys * dim];
                a.norm.apply(None, x);
                let kv = room(&mut s.b, keys * 2 * width);
                a.key_value.apply(x, kv, false);
                let out = room(&mut s.c, queries * width);
                for h in 0..a.heads {
                    let q = &a.query[h * pad(queries) * a.wide..];
                    let bias = &a.bias[h * pad(queries) * pad(keys)..];
                    for first in (0..queries).step_by(ROWS) {
                        let rows = ROWS.min(queries - first);
                        attend(
                            rows,
                            keys,
                            a.wide,
                            a.head,
                            (&q[first * a.wide..], a.wide),
                            (&kv[2 * h * a.wide..], 2 * width),
                            (&kv[(2 * h + 1) * a.wide..], 2 * width),
                            Some((&bias[first * pad(keys)..], pad(keys))),
                            &mut out[first * width + h * a.wide..],
                            width,
                            &mut s.scores,
                        );
                    }
                }
                a.out.apply(out, y, false);
                feed(&a.norm_feed, &a.feed_in, Activation::ValueGate, &a.feed_out, y, s);
            });
        });
        y
    }

    fn read(&self, x: &Vec<f32>, len: usize) -> Vec<f32> {
        x[..len].to_vec()
    }

    fn add_everywhere(&self, x: &mut Vec<f32>, row: &Floats, dim: usize) {
        x.par_chunks_mut(dim).for_each(|x| x.iter_mut().zip(row.iter()).for_each(|(x, r)| *x += r));
    }

    fn add_rows(&self, x: &mut Vec<f32>, grid: Grid, dim: usize, rows: &Vec<f32>, count: usize) {
        x.par_chunks_mut(grid.stride() * dim).zip(rows.par_chunks(dim)).take(count).for_each(|(x, row)| {
            for x in x.chunks_exact_mut(dim) {
                x.iter_mut().zip(row).for_each(|(x, r)| *x += r);
            }
        });
    }

    fn downsample(&self, x: &Vec<f32>, grid: Grid, down: &Downsample<Floats>) -> Vec<f32> {
        let (dim, stride) = (down.conv.dim, grid.stride());
        let short = Grid { frames: grid.frames.div_ceil(2), bands: grid.bands };
        let mut out = vec![0f32; short.rows() * dim];
        out.par_chunks_mut(stride * dim).take(short.frames).enumerate().for_each(|(t, out)| {
            SCRATCH.with_borrow_mut(|s| {
                let mixed = room(&mut s.a, stride * dim);
                simd(|| {
                    for row in mixed.chunks_exact_mut(dim) {
                        row.copy_from_slice(&down.conv.b[..dim]);
                    }
                    for k in 0..down.conv.kernel {
                        let Some(from) = (2 * t + k).checked_sub(down.conv.kernel / 2).filter(|f| *f < grid.frames) else { continue };
                        let w = &down.conv.w[k * dim..][..dim];
                        for (o, x) in mixed.chunks_exact_mut(dim).zip(x[from * stride * dim..].chunks_exact(dim)) {
                            for ((o, x), w) in o.iter_mut().zip(x).zip(w) {
                                *o += x * w;
                            }
                        }
                    }
                });
                down.proj.apply(mixed, out, false);
                down.norm.apply(None, out);
                simd(|| out.iter_mut().for_each(|v| *v = silu(*v)));
            });
        });
        out
    }

    fn upsample(&self, x: &Vec<f32>, skip: &Vec<f32>, grid: Grid, proj: &Linear<Floats>) -> Vec<f32> {
        let row = grid.stride() * proj.n_out;
        let last = grid.frames.div_ceil(2) - 1;
        let mut out = vec![0f32; grid.rows() * proj.n_out];
        out.par_chunks_mut(row).zip(skip.par_chunks(row)).take(grid.frames).enumerate().for_each(|(t, (out, skip))| {
            proj.apply(skip, out, false);
            let (a, b) = (&x[t / 2 * row..][..row], &x[(t / 2 + t % 2).min(last) * row..][..row]);
            simd(|| {
                for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
                    *o += (a + b) * 0.5;
                }
            });
        });
        out
    }

    fn thin(&self, x: &Vec<f32>, grid: Grid, dim: usize, step: usize) -> Vec<f32> {
        let few = Grid { frames: grid.frames.div_ceil(step), bands: grid.bands };
        let row = grid.stride() * dim;
        let mut out = vec![0f32; few.rows() * dim];
        for (o, x) in out.chunks_mut(row).take(few.frames).zip(x.chunks(row).step_by(step)) {
            o.copy_from_slice(x);
        }
        out
    }
}
