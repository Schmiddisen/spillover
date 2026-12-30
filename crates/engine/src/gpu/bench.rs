//! Times one kernel at a time against another version of itself, and compares every bit they
//! write. For finding faster kernels; see `examples/kernels.rs`.

use std::path::Path;
use std::time::Instant;

use super::{Attention, Gpu, Into, Tensor, shader};
use crate::net::{Axis, Linear, Norm, pad};

/// What one case came to.
pub struct Found {
    pub name: String,
    /// Seconds of the fastest round, built-in and tried.
    pub seconds: [f64; 2],
    /// Multiplications in one run, 0 where they are not what counts.
    pub work: f64,
    /// 16-bit numbers written, and how many of them differ.
    pub numbers: usize,
    pub differ: usize,
    /// Of the bits the built-in one wrote, to compare builds with each other.
    pub print: u64,
    pub trouble: Option<String>,
}

enum Case {
    /// Rows, channels in and out, then: bias, add to what is there, GELU, a 3x3 convolution.
    Product { rows: usize, n_in: usize, n_out: usize, bias: bool, add: bool, gelu: bool, conv: bool },
    /// As in the blocks: queries, keys and values side by side.
    Own { n: usize, heads: usize, head: usize, batches: usize, gated: bool, along_time: bool },
    /// Learned queries over the bands.
    Learned { queries: usize, keys: usize, heads: usize, head: usize, batches: usize },
    Norm { rows: usize, dim: usize, layer: bool, copy: bool },
}

/// Shapes of the networks, with fewer rows where there are many. Large ones have an L.
fn cases() -> Vec<(&'static str, Case)> {
    let product = |rows, n_in, n_out, bias, add, gelu| Case::Product { rows, n_in, n_out, bias, add, gelu, conv: false };
    vec![
        ("qkv encoder", product(1616, 1024, 3072, true, false, false)),
        ("up encoder", product(1616, 1024, 8192, true, false, false)),
        ("down encoder", product(1616, 4096, 1024, true, true, false)),
        ("qkv separator", product(8192, 384, 1152, false, false, false)),
        ("up separator", product(8192, 384, 1536, true, false, true)),
        ("down separator", product(8192, 1536, 384, true, true, false)),
        ("out separator", product(8192, 384, 384, false, true, false)),
        ("gate separator", product(8192, 384, 16, true, false, false)),
        ("up spectral", product(16640, 128, 512, true, false, false)),
        ("conv in", Case::Product { rows: 16 * 1040, n_in: 9 * 16, n_out: 128, bias: true, add: false, gelu: false, conv: true }),
        ("conv back", Case::Product { rows: 32 * 1040, n_in: 9 * 128, n_out: 128, bias: true, add: false, gelu: false, conv: true }),
        ("qkv encoder L", product(1616, 1280, 3840, true, false, false)),
        ("up separator L", product(8192, 512, 2048, true, false, true)),
        ("down separator L", product(8192, 2048, 512, true, true, false)),
        ("attention encoder", Case::Own { n: 1608, heads: 16, head: 64, batches: 1, gated: false, along_time: true }),
        ("attention time", Case::Own { n: 801, heads: 6, head: 64, batches: 16, gated: true, along_time: true }),
        ("attention short time", Case::Own { n: 101, heads: 6, head: 64, batches: 128, gated: true, along_time: true }),
        ("attention band", Case::Own { n: 128, heads: 6, head: 64, batches: 128, gated: true, along_time: false }),
        ("attention encoder L", Case::Own { n: 1608, heads: 16, head: 80, batches: 1, gated: false, along_time: true }),
        ("attention band L", Case::Own { n: 256, heads: 8, head: 64, batches: 64, gated: true, along_time: false }),
        ("squeeze", Case::Learned { queries: 128, keys: 1025, heads: 4, head: 32, batches: 32 }),
        ("expand", Case::Learned { queries: 1025, keys: 128, heads: 4, head: 32, batches: 32 }),
        ("norm separator", Case::Norm { rows: 32768, dim: 384, layer: false, copy: true }),
        ("norm encoder", Case::Norm { rows: 8192, dim: 1024, layer: true, copy: true }),
    ]
}

/// Numbers that look like activations: mostly small, some large, the same every time.
fn numbers(count: usize, seed: u32, size: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9) | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s as f32 / u32::MAX as f32 - 0.5
    };
    (0..count).map(|_| (next() + next() + next()) * 2.0 * size).collect()
}

/// Everything a case needs, made once.
struct Ready {
    case: Case,
    linear: Option<Linear<wgpu::Buffer>>,
    norm: Option<Norm<wgpu::Buffer>>,
    x: Tensor,
    before: Vec<f32>,
    y: Tensor,
    len: usize,
    gate: Option<Tensor>,
    gain: Option<wgpu::Buffer>,
    query: Option<wgpu::Buffer>,
    bias: Option<wgpu::Buffer>,
    work: f64,
}

impl Gpu {
    fn storage(&self, values: Vec<f32>) -> wgpu::Buffer {
        use crate::net::Backend;
        self.weights(values.into())
    }

    /// Rows of `n` channels, as far apart as the networks have them.
    fn apart(&self, values: Vec<f32>, n: usize) -> Tensor {
        let step = self.pitch(n);
        let mut out = vec![0.0; values.len() / n * step];
        out.chunks_mut(step).zip(values.chunks(n)).for_each(|(o, v)| o[..n].copy_from_slice(v));
        self.upload(&out)
    }

    fn ready(&self, case: Case) -> Ready {
        use crate::net::Backend;
        let mut r = Ready { linear: None, norm: None, x: self.tensor(16), before: Vec::new(), y: self.tensor(16), len: 0, gate: None, gain: None, query: None, bias: None, work: 0.0, case };
        match r.case {
            Case::Product { rows, n_in, n_out, bias, conv, .. } => {
                let near = if conv { (rows / 1040 + 2) * (1040 + 16) * (n_in / 9) } else { rows * n_in };
                r.x = if conv { self.upload(&numbers(near, 1, 1.0)) } else { self.apart(numbers(near, 1, 1.0), n_in) };
                r.linear = Some(Linear {
                    w: self.matrix(numbers(n_in * n_out, 2, 1.0 / (n_in as f32).sqrt()).into(), n_in),
                    b: bias.then(|| self.storage(numbers(n_out, 3, 0.2))),
                    n_in,
                    n_out,
                });
                r.len = rows * n_out;
                r.work = (rows * n_in * n_out) as f64;
            }
            Case::Own { n, heads, head, batches, gated, along_time } => {
                // A lone sequence is packed.
                let rows = pad(n) * if batches == 1 { 1 } else { pad(batches) };
                let (lie, size) = self.own(n, heads, head, batches, along_time);
                let values = numbers(rows * 3 * heads * head, 4, 1.0);
                let mut x = vec![0.0; size];
                for (row, v) in values.chunks(3 * heads * head).enumerate() {
                    let at = row % lie.stride * lie.step + row / lie.stride * lie.leap;
                    v.iter().enumerate().for_each(|(c, v)| x[at + c] = *v);
                }
                r.x = self.upload(&x);
                r.len = rows * heads * head;
                if gated {
                    r.gate = Some(self.upload(&numbers(rows * pad(heads), 5, 1.0)));
                    r.gain = Some(self.storage(numbers(pad(heads), 6, 0.3)));
                }
                r.work = (2 * n * n * heads * head * batches) as f64;
            }
            Case::Learned { queries, keys, heads, head, batches } => {
                r.x = self.apart(numbers(batches * pad(keys) * 2 * heads * head, 7, 1.0), 2 * heads * head);
                r.query = Some(self.storage(numbers(heads * pad(queries) * head, 8, 1.0)));
                r.bias = Some(self.storage(numbers(heads * pad(queries) * pad(keys), 9, 2.0)));
                r.len = batches * pad(queries) * heads * head;
                r.work = (2 * queries * keys * heads * head * batches) as f64;
            }
            Case::Norm { rows, dim, layer, .. } => {
                r.x = self.upload(&numbers(rows * dim, 10, 1.0));
                r.norm = Some(Norm { scale: self.storage(numbers(dim, 11, 1.0)), shift: layer.then(|| self.storage(numbers(dim, 12, 0.2))), dim, eps: 1e-5 });
                r.len = rows * dim;
            }
        }
        r.before = numbers(r.len, 13, 1.0);
        r.y = self.upload(&r.before);
        r
    }

    /// How the networks lay out a case, and the numbers that takes.
    fn own(&self, n: usize, heads: usize, head: usize, batches: usize, along_time: bool) -> (Into, usize) {
        let batches = if batches == 1 { 1 } else { pad(batches) };
        // The encoder is a lone sequence along time.
        if along_time || batches == 1 { self.lie(heads, head, Axis::Time, batches, pad(n)) } else { self.lie(heads, head, Axis::Band, pad(n), batches) }
    }

    fn once(&self, r: &Ready) {
        match r.case {
            Case::Product { rows, n_in, n_out, add, gelu, conv, .. } => {
                let l = r.linear.as_ref().expect("made for products");
                let grid = if conv { [1040, 1056] } else { [1, 0] };
                let step = if conv { n_in / 9 } else { self.pitch(n_in) };
                self.multiply(l, &r.x, &r.y, [rows, 0, grid[0], grid[1], step, 0], Into::rows(0, n_out), add, gelu, &[if conv { "CONV" } else { "FLAT" }]);
            }
            Case::Own { n, heads, head, batches, along_time, .. } => {
                let (lie, _) = self.own(n, heads, head, batches, along_time);
                let (next, along) = if along_time { (1, lie.stride) } else { (lie.stride, 1) };
                let (per_batch, per_row) = if along_time { (lie.step, lie.leap) } else { (lie.leap, lie.step) };
                let part = |i: usize| [i * heads * head, per_batch, head, per_row];
                let wide = pad(heads);
                let a = Attention {
                    queries: n,
                    keys: n,
                    heads,
                    batches,
                    head,
                    true_head: head,
                    q: part(0),
                    k: part(1),
                    v: part(2),
                    o: [0, next * heads * head, head, along * heads * head],
                    g: [0, next * wide, 1, along * wide],
                    bias: (0, 0),
                };
                self.attention(a, &r.x.buffer, &r.x, &r.y, None, r.gate.as_ref(), r.gain.as_ref());
            }
            Case::Learned { queries, keys, heads, head, batches } => {
                let width = heads * head;
                let both = self.pitch(2 * width);
                let a = Attention {
                    queries,
                    keys,
                    heads,
                    batches,
                    head,
                    true_head: head,
                    q: [0, 0, pad(queries) * head, head],
                    k: [0, pad(keys) * both, 2 * head, both],
                    v: [head, pad(keys) * both, 2 * head, both],
                    o: [0, pad(queries) * width, head, width],
                    g: [0; 4],
                    bias: (pad(queries), pad(keys)),
                };
                self.attention(a, r.query.as_ref().expect("made for these"), &r.x, &r.y, r.bias.as_ref(), None, None);
            }
            Case::Norm { rows, dim, copy, .. } => self.normal(r.norm.as_ref().expect("made for norms"), copy.then_some((&r.x, 0)), &r.y, dim, rows),
        }
    }

    fn bits(&self, r: &Ready) -> Vec<f32> {
        use crate::net::Backend;
        self.read(&r.y, r.len)
    }

    fn swap(&self, folder: Option<&Path>) {
        self.finish();
        *shader::SWAP.write().unwrap_or_else(|e| e.into_inner()) = folder.map(Path::to_path_buf);
        self.pipelines.borrow_mut().clear();
    }

    /// Runs every case whose name contains `only`, built-in and with the shaders in `folder`,
    /// taking turns for `rounds` rounds of about `seconds` each.
    pub fn compare(&self, folder: Option<&Path>, only: &str, rounds: usize, seconds: f64, tell: &mut dyn FnMut(&Found)) {
        use crate::net::Backend;
        for (name, case) in cases().into_iter().filter(|(n, _)| n.contains(only)) {
            self.clear();
            let r = self.ready(case);
            let sides = [None, folder];
            let mut found = Found { name: name.into(), seconds: [f64::INFINITY; 2], work: r.work, numbers: r.len, differ: 0, print: 0, trouble: None };
            let mut wrote = Vec::new();
            let mut repeats = [1usize; 2];
            for side in 0..2 {
                self.swap(sides[side]);
                let y = self.upload(&r.before);
                // The same start for both, as some add to what is there.
                self.copy(&y, &r.y, r.len);
                self.once(&r);
                wrote.push(self.bits(&r));
                let one = Instant::now();
                self.once(&r);
                self.finish();
                repeats[side] = (seconds / one.elapsed().as_secs_f64()).clamp(1.0, 1000.0) as usize;
            }
            // Not a number is written as different bits by different GPUs, but means the same.
            found.differ = wrote[0].iter().zip(&wrote[1]).filter(|(a, b)| a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan())).count();
            found.print = wrote[0].iter().fold(0xcbf2_9ce4_8422_2325, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3));
            for _ in 0..rounds {
                for side in 0..2 {
                    self.swap(sides[side]);
                    self.once(&r);
                    self.finish();
                    let one = Instant::now();
                    for _ in 0..repeats[side] {
                        self.once(&r);
                    }
                    self.finish();
                    found.seconds[side] = found.seconds[side].min(one.elapsed().as_secs_f64() / repeats[side] as f64);
                }
            }
            self.swap(None);
            found.trouble = self.trouble();
            tell(&found);
            if found.trouble.is_some() {
                // One broken shader should not hide the others.
                *self.lost.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
        }
    }

    fn copy(&self, from: &Tensor, to: &Tensor, len: usize) {
        self.commands
            .borrow_mut()
            .get_or_insert_with(|| self.device.create_command_encoder(&Default::default()))
            .copy_buffer_to_buffer(&from.buffer, 0, &to.buffer, 0, (len as u64 * super::NUMBER).next_multiple_of(4));
        self.submit();
    }
}
