struct P { count: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<vec4<F>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let i = id.x + wg.y * 2097152u;
    if i < p.count { y[i] = vec4<F>(silu(vec4<f32>(y[i]))); }
}
