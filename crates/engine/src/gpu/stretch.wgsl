// Doubles the frames, with averages in between.
struct P { frames: u32, row: u32, last: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<vec4<F>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<F>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let i = id.x + wg.y * 2097152u;
    let row = p.row / 4u;
    let t = i / row;
    if t >= p.frames { return; }
    let a = vec4<f32>(x[t / 2u * row + i % row]);
    let b = vec4<f32>(x[min(t / 2u + t % 2u, p.last) * row + i % row]);
    y[i] = vec4<F>((a + b) * 0.5);
}
