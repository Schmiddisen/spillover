// One half of the channels gates the other.
struct P { count: u32, half: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<vec4<F>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<F>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let i = id.x + wg.y * 2097152u;
    if i >= p.count { return; }
    let h = p.half / 4u;
    let at = i / h * 2u * h + i % h;
    let a = vec4<f32>(x[at]);
    let b = vec4<f32>(x[at + h]);
    //?GATEVALUE y[i] = vec4<F>(silu(a) * b);
    //?VALUEGATE y[i] = vec4<F>(a * silu(b));
    //?GLU y[i] = vec4<F>(a * sigmoid4(b));
}
