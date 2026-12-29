// Attention of 16 queries over all keys. Keys come in spans: scores of a span
// are exponentiated against the highest score so far, and when a later span
// has a higher one, what was gathered shrinks to match. So scores never have
// to be stored for the whole sequence.

struct P {
    queries: u32,
    keys: u32,
    heads: u32,
    // First place, and steps per batch, per head and per row.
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

//?FOURS @group(0) @binding(0) var<storage, read> q: array<vec4<F>>;
//?FOURS @group(0) @binding(1) var<storage, read> kv: array<vec4<F>>;
//?SINGLE @group(0) @binding(0) var<storage, read> q: array<F>;
//?SINGLE @group(0) @binding(1) var<storage, read> kv: array<F>;
@group(0) @binding(2) var<storage, read_write> o: array<vec4<F>>;
//?BIAS @group(0) @binding(3) var<storage, read> bias: array<F>;
//?GATE @group(0) @binding(4) var<storage, read> gate: array<F>;
//?GAIN @group(0) @binding(5) var<storage, read> gain: array<F>;

// By key, then query: invocations side by side then read places side by side.
var<workgroup> score: array<R, 16u * SPAN>;
var<workgroup> prob: array<F, 16u * SPAN>;
var<workgroup> part: array<R, 16u * HEAD>;
var<workgroup> found: array<f32, 16u * HEAD>;
var<workgroup> lane: array<f32, GROUP>;
var<workgroup> top: array<f32, 16>;
var<workgroup> total: array<f32, 16>;
var<workgroup> shrink: array<f32, 16>;

const LANES = GROUP / 16u;

// Four keys or values from place `at`.
//?FOURS fn four(at: u32) -> vec4<f32> { return vec4<f32>(kv[at / 4u]); }
//?SINGLE fn four(at: u32) -> vec4<f32> { return vec4<f32>(vec4<F>(kv[at], kv[at + 1u], kv[at + 2u], kv[at + 3u])); }

@compute @workgroup_size(GROUP)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) me: u32) {
    let first = id.x * 16u;
    let place = vec4<u32>(1u, id.z, id.y, first);
    let q0 = dot(p.q, place);
    let k0 = dot(p.k, vec4<u32>(1u, id.z, id.y, 0u));
    let v0 = dot(p.v, vec4<u32>(1u, id.z, id.y, 0u));
    for (var i = me; i < 16u * HEAD; i += GROUP) { found[i] = 0.0; }
    if me < 16u {
        top[me] = -1e30;
        total[me] = 0.0;
    }
    let mine = me % 16u;
    let part_of = me / 16u;

    for (var j0 = 0u; j0 < p.keys; j0 += SPAN) {
        let n = min(SPAN, p.keys - j0);
        workgroupBarrier();
        //#SCORES
        // Four queries by four keys each.
        //?PLAIN for (var i = me; i < SPAN; i += GROUP) {
        //?PLAIN     let r = i % 4u * 4u;
        //?PLAIN     let j = i / 4u * 4u;
        //?PLAIN     if j >= n { break; }
        //?PLAIN     let a = (q0 + r * p.q.w) / 4u;
        //?PLAIN     let b = (k0 + (j0 + j) * p.k.w) / 4u;
        //?PLAIN     let down = p.q.w / 4u;
        //?PLAIN     let next = p.k.w / 4u;
        //?PLAIN     var s = mat4x4<f32>();
        //?PLAIN     for (var c = 0u; c < HEAD / 4u; c++) {
        //?PLAIN         let m = mat4x4<F>(q[a + c], q[a + down + c], q[a + 2u * down + c], q[a + 3u * down + c]);
        //?PLAIN         let k = mat4x4<F>(kv[b + c], kv[b + next + c], kv[b + 2u * next + c], kv[b + 3u * next + c]);
        //?PLAIN         for (var l = 0u; l < 4u; l++) { s[l] += vec4<f32>(k[l] * m); }
        //?PLAIN     }
        //?PLAIN     for (var l = 0u; l < 16u; l++) { score[(j + l / 4u) * 16u + r + l % 4u] = R(s[l / 4u][l % 4u]); }
        //?PLAIN }
        workgroupBarrier();
        var high = -1e30;
        for (var j = part_of; j < n; j += LANES) {
            let at = j * 16u + mine;
            var s = f32(score[at]) * p.scale;
            //?BIAS s += f32(bias[(id.y * p.bias_rows + first + mine) * p.bias_cols + j0 + j]);
            score[at] = R(s);
            high = max(high, s);
        }
        lane[me] = high;
        workgroupBarrier();
        if me < 16u {
            var t = top[me];
            for (var l = 0u; l < LANES; l++) { t = max(t, lane[me + 16u * l]); }
            shrink[me] = exp(top[me] - t);
            top[me] = t;
        }
        workgroupBarrier();
        var sum = 0.0;
        for (var j = part_of; j < SPAN; j += LANES) {
            let at = j * 16u + mine;
            var e = 0.0;
            if j < n { e = exp(f32(score[at]) - top[mine]); }
            prob[at] = F(e);
            sum += e;
        }
        lane[me] = sum;
        workgroupBarrier();
        if me < 16u {
            var t = total[me] * shrink[me];
            for (var l = 0u; l < LANES; l++) { t += lane[me + 16u * l]; }
            total[me] = t;
        }
        //#GATHER
        // Four queries by four channels each.
        //?PLAIN for (var i = me; i < HEAD; i += GROUP) {
        //?PLAIN     let r = i / (HEAD / 4u) * 4u;
        //?PLAIN     let c = i % (HEAD / 4u);
        //?PLAIN     var s = mat4x4<f32>();
        //?PLAIN     for (var j = 0u; j < n; j++) {
        //?PLAIN         let v = vec4<f32>(kv[(v0 + (j0 + j) * p.v.w) / 4u + c]);
        //?PLAIN         for (var l = 0u; l < 4u; l++) { s[l] += f32(prob[j * 16u + r + l]) * v; }
        //?PLAIN     }
        //?PLAIN     for (var l = 0u; l < 16u; l++) { part[(r + l / 4u) * HEAD + c * 4u + l % 4u] = R(s[l / 4u][l % 4u]); }
        //?PLAIN }
        workgroupBarrier();
        for (var i = me; i < 16u * HEAD; i += GROUP) {
            found[i] = found[i] * shrink[i / HEAD] + f32(part[i]);
        }
    }

    // Others wrote what is read next.
    workgroupBarrier();
    for (var i = me; i < 4u * HEAD; i += GROUP) {
        let r = i / (HEAD / 4u);
        let c = i % (HEAD / 4u);
        if first + r >= p.queries { break; }
        let at = r * HEAD + c * 4u;
        var value = vec4<f32>(found[at], found[at + 1u], found[at + 2u], found[at + 3u]) / total[r];
        //?GAIN value += f32(gain[id.y]) * four(v0 + (first + r) * p.v.w + c * 4u);
        //?GATE value *= sigmoid(f32(gate[dot(p.g, vec4<u32>(1u, id.z, id.y, first + r))]));
        o[dot(p.o, vec4<u32>(1u, id.z, id.y, first + r)) / 4u + c] = vec4<F>(value);
    }
}
