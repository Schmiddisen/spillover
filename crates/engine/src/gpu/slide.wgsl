// Every channel convolved with its own kernel along time.
struct P { frames: u32, stride: u32, n: u32, kernel: u32, step: u32, out_frames: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<vec4<F>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<F>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<F>>;
@group(0) @binding(3) var<storage, read> b: array<vec4<F>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let i = id.x + wg.y * 2097152u;
    let n = p.n / 4u;
    let row = p.stride * n;
    let t = i / row;
    if t >= p.out_frames { return; }
    let c = i % n;
    var sum = vec4<f32>(b[c]);
    for (var k = 0u; k < p.kernel; k++) {
        // Wraps far beyond the last frame when before the first.
        let start = t * p.step + k - p.kernel / 2u;
        if start < p.frames { sum += vec4<f32>(x[start * row + i % row]) * vec4<f32>(w[k * n + c]); }
    }
    y[i] = vec4<F>(sum);
}
