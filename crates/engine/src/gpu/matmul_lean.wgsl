// As matmul.wgsl, for Apple's GPUs. They run many more groups side by side if those need
// little memory, so sums stay in registers, and leave them a few tiles at a time. Several
// subgroups may share a block: what one of them reads is then in the cache for the others.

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

@group(0) @binding(0) var<storage, read> x: array<F>;
@group(0) @binding(1) var<storage, read> w: array<F>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<F>>;
//?BIAS @group(0) @binding(3) var<storage, read> b: array<vec4<F>>;

var<workgroup> tiles: array<R, 2u * TILE * TILE * DOWN * ACROSS>;

@compute @workgroup_size(GROUP * DOWN * ACROSS)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(subgroup_id) team: u32, @builtin(subgroup_invocation_id) lane: u32) {
    let col = (id.x * ACROSS + team % ACROSS) * COLS;
    let row = ((id.y + id.z * 32768u) * DOWN + team / ACROSS) * ROWS;
    let own = team * 2u * TILE * TILE;
    //#MULTIPLY
}

// Where row `row` of x starts for the neighbour `tap`.
fn place(row: u32, tap: u32) -> u32 {
    //?CONV return ((row / p.stride + tap / 3u) * p.x_stride + row % p.stride + tap % 3u) * (p.n_in / TAPS);
    //?FLAT return p.x_at + row * p.n_in;
}

// Writes `count` tiles side by side.
fn put(own: u32, lane: u32, row: u32, col: u32, count: u32) {
    for (var i = lane; i < count * TILE * TILE / 4u; i += GROUP) {
        let r = i / (TILE / 4u) % TILE;
        let c = i % (TILE / 4u) * 4u + i / (TILE * TILE / 4u) * TILE;
        if row + r >= p.rows { continue; }
        let start = own + i * 4u;
        var v = vec4<f32>(vec4<R>(tiles[start], tiles[start + 1u], tiles[start + 2u], tiles[start + 3u]));
        //?BIAS v += vec4<f32>(b[(col + c) / 4u]);
        //?GELU v = gelu4(v);
        let at = (p.y_at + (row + r) * p.n_out + col + c) / 4u;
        //?ADD v += vec4<f32>(y[at]);
        y[at] = vec4<F>(v);
    }
}
