// Weighted sum of all layers of features.
struct P { frames: u32, step: u32, layers: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<vec4<F>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<F>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<F>>;
@group(0) @binding(3) var<storage, read> b: array<vec4<F>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let t = id.x / 256u;
    let c = id.x % 256u;
    if t >= p.frames { return; }
    var sum = vec4<f32>(b[c]);
    for (var l = 0u; l < p.layers; l++) {
        sum += vec4<f32>(x[(t * p.step * p.layers + l) * 256u + c]) * vec4<f32>(w[l * 256u + c]);
    }
    y[id.x] = vec4<F>(sum);
}
