// Averages groups of channels of all patches of a step, for one layer of features.
struct P { steps: u32, layer: u32, layers: u32, group: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<vec4<F>>;
@group(0) @binding(1) var<storage, read> x: array<F>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let step = id.x / 256u;
    if step >= p.steps { return; }
    var v = vec4<f32>();
    for (var c = 0u; c < 4u; c++) {
        for (var i = 0u; i < p.group; i++) { v[c] += f32(x[(id.x * 4u + c) * p.group + i]); }
    }
    y[(step * p.layers + p.layer) * 256u + id.x % 256u] = vec4<F>(v / f32(p.group));
}
