// Copies a grid into a larger one with a border of zeros.
struct P { frames: u32, bands: u32, stride: u32, wide: u32, n: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<vec4<F>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<F>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let i = id.x + wg.y * 2097152u;
    let n = p.n / 4u;
    let cell = i / n;
    let t = cell / p.wide;
    let f = cell % p.wide;
    if t > p.frames + 1u { return; }
    var v = vec4<F>();
    if t > 0u && t <= p.frames && f > 0u && f <= p.bands { v = x[((t - 1u) * p.stride + f - 1u) * n + i % n]; }
    y[i] = v;
}
