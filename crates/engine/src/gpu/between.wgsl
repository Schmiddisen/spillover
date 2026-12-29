// Features between two steps of the encoder, layer-normalised.
struct P { frames: u32, layers: u32, steps: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<vec4<F>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<F>>;
// The step before, and how far on.
@group(0) @binding(2) var<storage, read> places: array<vec2<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let t = id.x / p.layers;
    let layer = id.x % p.layers;
    if t >= p.frames { return; }
    let left = u32(places[t].x);
    let a = (left * p.layers + layer) * 256u;
    let b = (min(left + 1u, p.steps - 1u) * p.layers + layer) * 256u;
    let k = places[t].y;
    var mean = 0.0;
    var size = 0.0;
    for (var i = 0u; i < 256u; i++) { mean += dot(mix(vec4<f32>(x[a + i]), vec4<f32>(x[b + i]), k), vec4<f32>(1.0)); }
    mean /= 1024.0;
    for (var i = 0u; i < 256u; i++) {
        let v = mix(vec4<f32>(x[a + i]), vec4<f32>(x[b + i]), k) - mean;
        size += dot(v, v);
    }
    let s = inverseSqrt(size / 1024.0 + 1e-5);
    for (var i = 0u; i < 256u; i++) {
        y[id.x * 256u + i] = vec4<F>((mix(vec4<f32>(x[a + i]), vec4<f32>(x[b + i]), k) - mean) * s);
    }
}
