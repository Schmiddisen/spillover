// As attention.wgsl, for Apple's GPUs: every subgroup takes 16 queries and keeps what it
// gathers in registers. Scores are exponentiated against a level near the highest so far.
// It moves only when a score is far above it, as everything gathered has to shrink then.

struct P {
    queries: u32,
    keys: u32,
    heads: u32,
    q: vec4<u32>,
    k: vec4<u32>,
    v: vec4<u32>,
    o: vec4<u32>,
    g: vec4<u32>,
    bias_rows: u32,
    bias_cols: u32,
    scale: f32,
}
var<immediate> p: P;

@group(0) @binding(0) var<storage, read> q: array<F>;
@group(0) @binding(1) var<storage, read> kv: array<F>;
@group(0) @binding(2) var<storage, read_write> o: array<vec4<F>>;
//?BIAS @group(0) @binding(3) var<storage, read> bias: array<F>;
//?GATE @group(0) @binding(4) var<storage, read> gate: array<F>;
//?GAIN @group(0) @binding(5) var<storage, read> gain: array<F>;

var<workgroup> score: array<R, 16u * SPAN * TEAMS>;
var<workgroup> prob: array<F, 16u * SPAN * TEAMS>;
var<workgroup> tiles: array<R, 2u * TILE * TILE * TEAMS>;
var<workgroup> note: array<f32, GROUP * TEAMS>;
var<workgroup> shrink: array<f32, 16u * TEAMS>;
var<workgroup> fades: u32;
var<workgroup> total: array<f32, 16u * TEAMS>;

const LANES = GROUP / 16u;
// exp(8) times the values still fits into 16 bits.
const ROOM = 8.0;

@compute @workgroup_size(GROUP * TEAMS)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) me: u32, @builtin(subgroup_id) team: u32, @builtin(subgroup_invocation_id) lane: u32) {
    let first = (id.x * TEAMS + team) * 16u;
    let place = vec4<u32>(1u, id.z, id.y, first);
    let q0 = dot(p.q, place);
    let k0 = dot(p.k, vec4<u32>(1u, id.z, id.y, 0u));
    let v0 = dot(p.v, vec4<u32>(1u, id.z, id.y, 0u));
    let mine = lane % 16u;
    let part_of = lane / 16u;
    let notes = team * GROUP;
    let rows = team * 16u;
    let own = team * 2u * TILE * TILE;
    let spans = team * 16u * SPAN;
    // Of the query that is mine.
    var level = -1e30;
    var sum_all = 0.0;
    //#START
    for (var j0 = 0u; j0 < p.keys; j0 += SPAN) {
        let n = min(SPAN, p.keys - j0);
        //#SCORES
        workgroupBarrier();
        var high = -1e30;
        for (var j = part_of; j < n; j += LANES) {
            let at = spans + j * 16u + mine;
            var s = f32(score[at]) * p.scale;
            //?BIAS if first + mine < p.queries { s += f32(bias[(id.y * p.bias_rows + first + mine) * p.bias_cols + j0 + j]); }
            score[at] = R(s);
            high = max(high, s);
        }
        note[notes + lane] = high;
        workgroupBarrier();
        for (var l = 0u; l < LANES; l++) { high = max(high, note[notes + mine + 16u * l]); }
        var less = 1.0;
        if high > level + ROOM {
            less = exp(level - high);
            level = high;
        }
        if lane < 16u { shrink[rows + lane] = less; }
        var sum = 0.0;
        for (var j = part_of; j < SPAN; j += LANES) {
            let at = spans + j * 16u + mine;
            var e = 0.0;
            if j < n { e = exp(f32(score[at]) - level); }
            prob[at] = F(e);
            sum += e;
        }
        sum_all = sum_all * less + sum;
        workgroupBarrier();
        // All teams have to agree, as they wait for each other below.
        if me == 0u {
            var least = 1.0;
            for (var i = 0u; i < 16u * TEAMS; i++) { least = min(least, shrink[i]); }
            fades = select(0u, 1u, least < 1.0 && j0 > 0u);
        }
        let fade_all = workgroupUniformLoad(&fades);
        if fade_all == 1u {
            //#SHRINK
        }
        //#GATHER
        workgroupBarrier();
    }
    note[notes + lane] = sum_all;
    workgroupBarrier();
    if lane < 16u {
        var t = 0.0;
        for (var l = 0u; l < LANES; l++) { t += note[notes + lane + 16u * l]; }
        total[rows + lane] = t;
    }
    //#PUT
}

// Four values from place `at`.
fn four(at: u32) -> vec4<f32> { return vec4<f32>(vec4<F>(kv[at], kv[at + 1u], kv[at + 2u], kv[at + 3u])); }

// Shrinks `count` tiles side by side, from query `rows` of the group.
fn fade(own: u32, lane: u32, rows: u32, count: u32) {
    for (var i = lane; i < count * TILE * TILE; i += GROUP) {
        tiles[own + i] = R(f32(tiles[own + i]) * shrink[rows + i / TILE % TILE]);
    }
}

// Writes `count` tiles side by side, from row `r0` of the team and channel `c0`.
fn put(id: vec3<u32>, own: u32, lane: u32, first: u32, rows: u32, r0: u32, c0: u32, v0: u32, count: u32) {
    for (var i = lane; i < count * TILE * TILE / 4u; i += GROUP) {
        let r = r0 + i / (TILE / 4u) % TILE;
        let c = c0 + i % (TILE / 4u) * 4u + i / (TILE * TILE / 4u) * TILE;
        if first + r >= p.queries { continue; }
        let start = own + i * 4u;
        var value = vec4<f32>(vec4<R>(tiles[start], tiles[start + 1u], tiles[start + 2u], tiles[start + 3u])) / total[rows + r];
        //?GAIN value += f32(gain[id.y]) * four(v0 + (first + r) * p.v.w + c);
        //?GATE value *= sigmoid(f32(gate[dot(p.g, vec4<u32>(1u, id.z, id.y, first + r))]));
        o[(dot(p.o, vec4<u32>(1u, id.z, id.y, first + r)) + c) / 4u] = vec4<F>(value);
    }
}
