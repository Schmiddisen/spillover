// Every so many frames.
struct P { frames: u32, row: u32, step: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<vec4<F>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<F>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let i = id.x + wg.y * 2097152u;
    let row = p.row / 4u;
    let t = i / row;
    if t < p.frames { y[i] = x[t * p.step * row + i % row]; }
}
