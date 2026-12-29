// As matmul.wgsl, for GPUs without matrix units: every invocation makes 8 by 8
// numbers of the result.

struct P {
    rows: u32,
    x_at: u32,
    y_at: u32,
    n_in: u32,
    n_out: u32,
    stride: u32,
    x_stride: u32,
}
var<immediate> p: P;

@group(0) @binding(0) var<storage, read> x: array<vec4<F>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<F>>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<F>>;
//?BIAS @group(0) @binding(3) var<storage, read> b: array<vec4<F>>;

// Eight rows by eight columns each: half the reading of four by four.
@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_id) me: vec3<u32>) {
    let col = (id.x * 8u + me.x) * 8u;
    let row = ((id.y + id.z * 32768u) * 8u + me.y) * 8u;
    if row >= p.rows || col >= p.n_out { return; }
    var s00 = mat4x4<f32>();
    var s01 = mat4x4<f32>();
    var s10 = mat4x4<f32>();
    var s11 = mat4x4<f32>();
    let n = p.n_in / 4u;
    let m = n / TAPS;
    let w0 = col * n;
    for (var tap = 0u; tap < TAPS; tap++) {
        let x0 = p.x_at / 4u + place(row, tap) * m;
        let x1 = p.x_at / 4u + place(row + 4u, tap) * m;
        for (var k = 0u; k < m; k++) {
            let a = x0 + k;
            let b = x1 + k;
            let c = w0 + tap * m + k;
            let d = c + 4u * n;
            let a0 = mat4x4<F>(x[a], x[a + m], x[a + 2u * m], x[a + 3u * m]);
            let a1 = mat4x4<F>(x[b], x[b + m], x[b + 2u * m], x[b + 3u * m]);
            let w0 = mat4x4<F>(w[c], w[c + n], w[c + 2u * n], w[c + 3u * n]);
            let w1 = mat4x4<F>(w[d], w[d + n], w[d + 2u * n], w[d + 3u * n]);
            s00 += product(a0, w0);
            s01 += product(a0, w1);
            s10 += product(a1, w0);
            s11 += product(a1, w1);
        }
    }
    store(row, col, s00);
    store(row, col + 4u, s01);
    store(row + 4u, col, s10);
    store(row + 4u, col + 4u, s11);
}

// Every row of a times every row of c.
fn product(a: mat4x4<F>, c: mat4x4<F>) -> mat4x4<f32> {
    return mat4x4<f32>(vec4<f32>(a[0] * c), vec4<f32>(a[1] * c), vec4<f32>(a[2] * c), vec4<f32>(a[3] * c));
}

fn store(row: u32, col: u32, sum: mat4x4<f32>) {
    if col >= p.n_out { return; }
    for (var r = 0u; r < 4u; r++) {
        var v = sum[r];
        //?BIAS v += vec4<f32>(b[col / 4u]);
        //?GELU v = gelu4(v);
        if row + r < p.rows {
            let at = (p.y_at + (row + r) * p.n_out + col) / 4u;
            //?ADD v += vec4<f32>(y[at]);
            y[at] = vec4<F>(v);
        }
    }
}

// Where the neighbour `tap` of cell `row` lies in x.
fn place(row: u32, tap: u32) -> u32 {
    //?CONV return (row / p.stride + tap / 3u) * p.x_stride + row % p.stride + tap % 3u;
    //?FLAT return row;
}
