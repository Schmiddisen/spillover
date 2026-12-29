fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn sigmoid4(x: vec4<f32>) -> vec4<f32> { return 1.0 / (1.0 + exp(-x)); }
fn silu(x: vec4<f32>) -> vec4<f32> { return x / (1.0 + exp(-x)); }

// x times the normal distribution up to x (Abramowitz and Stegun, 7.1.26).
fn gelu4(x: vec4<f32>) -> vec4<f32> {
    let z = abs(x) * 0.70710678;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let s = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    let tail = 0.5 * s * exp(-z * z);
    return x * select(tail, 1.0 - tail, x > vec4<f32>());
}
fn gelu(x: f32) -> f32 { return gelu4(vec4<f32>(x)).x; }
