// y = act(x * w^T + b), or y += the same.
//
// Every workgroup makes a block of ROWS by COLS of the result. Matrix units
// multiply it in tiles; the block then passes through workgroup memory, where
// single numbers can be reached.

struct P {
    rows: u32,      // of the grid when CONV
    x_at: u32,
    y_at: u32,
    n_in: u32,
    n_out: u32,
    stride: u32,    // CONV: cells per frame in y
    x_stride: u32,  // CONV: cells per frame in x, with its border
}
var<immediate> p: P;

//?FOURS @group(0) @binding(0) var<storage, read> x: array<vec4<F>>;
//?FOURS @group(0) @binding(1) var<storage, read> w: array<vec4<F>>;
//?SINGLE @group(0) @binding(0) var<storage, read> x: array<F>;
//?SINGLE @group(0) @binding(1) var<storage, read> w: array<F>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<F>>;
//?BIAS @group(0) @binding(3) var<storage, read> b: array<vec4<F>>;

//?FOURS var<workgroup> block: array<vec4<R>, ROWS * COLS / 4u>;
//?SINGLE var<workgroup> block: array<R, ROWS * COLS>;

@compute @workgroup_size(GROUP)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) me: u32) {
    // Neighbours share rows of x, which stay in the cache that way.
    let col = id.x * COLS;
    let row = (id.y + id.z * 32768u) * ROWS;
    //#MULTIPLY
    workgroupBarrier();
    for (var i = me; i < ROWS * COLS / 4u; i += GROUP) {
        let r = i / (COLS / 4u);
        let c = i % (COLS / 4u);
        if row + r >= p.rows { break; }
        //?FOURS var v = vec4<f32>(block[i]);
        //?SINGLE var v = vec4<f32>(vec4<R>(block[4u * i], block[4u * i + 1u], block[4u * i + 2u], block[4u * i + 3u]));
        //?BIAS v += vec4<f32>(b[col / 4u + c]);
        //?GELU v = gelu4(v);
        let at = (p.y_at + (row + r) * p.n_out + col) / 4u + c;
        //?ADD v += vec4<f32>(y[at]);
        y[at] = vec4<F>(v);
    }
}
