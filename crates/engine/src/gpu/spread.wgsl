// Adds one row to every cell, or row t to every band of frame t.
struct P { frames: u32, stride: u32, n: u32, by_frame: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<vec4<F>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<F>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let i = id.x + wg.y * 2097152u;
    let n = p.n / 4u;
    let t = i / (p.stride * n);
    if t < p.frames { y[i] = vec4<F>(vec4<f32>(y[i]) + vec4<f32>(x[t * p.by_frame * n + i % n])); }
}
