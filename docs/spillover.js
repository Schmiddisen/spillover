"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const clamp = (x, a = 0, b = 1) => Math.min(Math.max(x, a), b);
  const lerp = (a, b, t) => a + (b - a) * t;
  const smooth = (t) => { t = clamp(t); return t * t * (3 - 2 * t); };
  // Vocals, drums, bass, other (crates/app/src/theme.rs).
  const STEMS = [[243, 190, 87], [226, 91, 69], [88, 159, 224], [116, 192, 114]];

  // Light the button for the visitor's system.
  const agent = navigator.userAgent;
  const os = /Android|iPhone|iPad/.test(agent) || (/Mac/.test(agent) && navigator.maxTouchPoints > 1) ? null
    : /Windows/.test(agent) ? "windows" : /Mac/.test(agent) ? "mac" : /Linux|X11/.test(agent) ? "linux" : null;
  const mine = os && document.querySelector(`[data-os=${os}] .button`);
  if (mine) {
    mine.classList.add("lit");
    $("get").href = mine.href;
    $("get").textContent = mine.textContent;
  }

  // A canvas as sharp as the screen. Says whether it had to change.
  function sharp(canvas, most = 3) {
    const r = Math.min(devicePixelRatio || 1, most), w = Math.round(canvas.clientWidth * r), h = Math.round(canvas.clientHeight * r);
    if (canvas.width === w && canvas.height === h) return false;
    canvas.width = w; canvas.height = h;
    return true;
  }

  // ---- The tank (crates/app/src/tank.rs): drops that push each other apart. Bass is the
  // heaviest and vocals the lightest, so whatever is stirred up settles into layers again.
  // Everything is in the app's points; `scale` is how many pixels of the page one of them is.
  const REACH = 8, GRAVITY = 0.045, REST = 2.3, PRESSURE = 0.075, NEAR = 0.16, FASTEST = 3, WEIGHT = [0.7, 0.9, 1, 0.8], PACE = 120;
  class Tank {
    constructor(canvas, { full, scale, spouts }) {
      Object.assign(this, { canvas, full, scale, spouts });
      this.drops = []; this.calm = 0; this.owed = 0; this.heard = [0, 0, 0, 0]; this.clear = 3.5;
      this.pairs = { a: new Uint16Array(60000), b: new Uint16Array(60000), q: new Float32Array(60000) };
      this.paint = painter(canvas);
      this.fit();
    }
    fit() {
      const w = this.canvas.clientWidth / this.scale, h = this.canvas.clientHeight / this.scale;
      if (w === this.w && h === this.h) return;
      this.w = w; this.h = h; this.calm = 0; this.stale = true;
    }
    get asleep() { return this.calm > 8 * PACE; }
    count() { const n = [0, 0, 0, 0]; for (const d of this.drops) n[d.s]++; return n; }

    /** `amounts` are parts of a full tank, `levels` how loud each stem is, `shove` how the tank jerked. */
    flow(dt, amounts, levels, shove = 0) {
      const want = amounts.map((a) => Math.round(a * this.full)), have = this.count();
      if (still.matches) return this.lay(want, have);
      const kicks = levels.map((l, s) => Math.max(l - this.heard[s] - 0.05, 0));
      this.heard = levels.map((l, s) => Math.max(l, this.heard[s] - dt * 1.6));
      if (want.some((n, s) => n !== have[s]) || Math.abs(shove) > 0.02 || kicks.some((k) => k > 0)) this.calm = 0;
      const empty = !want.some((n) => n);
      if (this.asleep || (empty && !this.drops.length)) return false;
      const from = kicks.map(() => Math.random() * this.w);
      for (const d of this.drops) {
        d.vy -= shove;
        const k = kicks[d.s];
        if (k > 0) {
          const off = (d.x - from[d.s]) / 22, push = k * Math.exp(-off * off);
          d.vx += off * push * 1.6; d.vy -= push * 3.4;
        }
      }
      this.owed = Math.min(this.owed + dt * PACE, 5);
      for (; this.owed >= 1; this.owed--) { this.trade(want, empty); this.step(empty); this.calm++; }
      this.stale = true;
      return true;
    }
    lay(want, have) {
      if (want.every((n, s) => n === have[s]) && !this.stale) return false;
      this.drops = [];
      const gap = 3, across = Math.max(Math.floor(this.w / gap), 1);
      for (const s of [2, 1, 3, 0]) for (let k = 0; k < want[s]; k++) {
        const i = this.drops.length;
        this.drops.push({ x: (i % across + 0.5) * gap, y: this.h - gap * (0.5 + Math.floor(i / across)), vx: 0, vy: 0, s });
      }
      return this.stale = true;
    }
    /** A finger or pointer at x, y that moved by dx, dy, in pixels of the page. */
    stir(x, y, dx, dy, reach = 16) {
      const k = this.scale, cap = (v) => clamp(v * 0.35 / k, -2.5, 2.5);
      for (const d of this.drops) {
        const near = 1 - Math.hypot(d.x - x / k, d.y - y / k) / reach;
        if (near > 0) { d.vx += cap(dx) * near; d.vy += cap(dy) * near; }
      }
      if (this.drops.length) this.calm = 0;
    }
    trade(want, empty) {
      const have = this.count(), { drops } = this;
      if (empty) {
        for (let k = 0; k < 6; k++) {
          const i = drops.findIndex((d) => Math.hypot(d.x - this.w / 2, d.y - this.h) < 8);
          if (i >= 0) drops.splice(i, 1);
        }
        return;
      }
      for (let s = 0; s < 4; s++) if (have[s] > want[s]) {
        const all = drops.filter((d) => d.s === s);
        drops.splice(drops.indexOf(all[Math.floor(Math.random() * all.length)]), 1);
      }
      for (const spout of this.spouts) for (let k = 0; k < 5; k++) {
        const short = want.map((n, s) => Math.max(n - have[s], 0)), all = short.reduce((a, b) => a + b);
        if (!all) return;
        let pick = Math.random() * all, s = 0;
        while (s < 3 && pick >= short[s]) pick -= short[s++];
        const x = this.w * spout + (Math.random() - 0.5) * 7;
        if (drops.every((d) => Math.hypot(d.x - x, d.y - 1) > 2.2)) { drops.push({ x, y: 1, vx: (Math.random() - 0.5) * 0.1, vy: 1.5, s }); have[s]++; }
      }
    }
    step(draining) {
      const { drops, w, h } = this, { a, b, q } = this.pairs, n = drops.length;
      // Neighbours are found by going along x. The order hardly changes between steps.
      for (let i = 1; i < n; i++) {
        const d = drops[i];
        let j = i - 1;
        for (; j >= 0 && drops[j].x > d.x; j--) drops[j + 1] = drops[j];
        drops[j + 1] = d;
      }
      let m = 0;
      for (let i = 0; i < n; i++) {
        const d = drops[i];
        d.heavy = WEIGHT[d.s]; d.around = 1; d.far = d.close = 0; d.px = d.x; d.py = d.y;
        for (let j = i + 1; j < n && drops[j].x - d.x < REACH; j++) {
          const x = drops[j].x - d.x, y = drops[j].y - d.y, l = x * x + y * y;
          if (l < REACH * REACH && m < q.length) { a[m] = i; b[m] = j; q[m++] = 1 - Math.sqrt(l) / REACH; }
        }
      }
      for (let k = 0; k < m; k++) {
        const d = drops[a[k]], e = drops[b[k]], g = q[k];
        d.heavy += g * WEIGHT[e.s]; d.around += g; e.heavy += g * WEIGHT[d.s]; e.around += g;
        const x = (e.vx - d.vx) * 0.05 * g, y = (e.vy - d.vy) * 0.05 * g;
        d.vx += x; d.vy += y; e.vx -= x; e.vy -= y;
      }
      const tired = 1 - 0.003 - 0.12 * clamp((this.calm / PACE - 4) / 3);
      for (const d of drops) {
        d.vy += GRAVITY * (1 + (WEIGHT[d.s] - d.heavy / d.around) * 6);
        if (draining) d.vx += Math.sign(w / 2 - d.x) * 0.004;
        const slow = tired * Math.min(1, FASTEST / Math.max(Math.hypot(d.vx, d.vy), 1e-6));
        d.x += d.vx *= slow; d.y += d.vy *= slow;
      }
      for (let k = 0; k < m; k++) {
        const d = drops[a[k]], e = drops[b[k]], g = q[k] = Math.max(1 - Math.hypot(e.x - d.x, e.y - d.y) / REACH, 0);
        d.far += g * g; e.far += g * g; d.close += g * g * g; e.close += g * g * g;
      }
      // Walls count as more of the same, or the liquid would climb them.
      const wall = (v) => Math.max(1 - 2 * Math.max(v, 0) / REACH, 0);
      for (const d of drops) {
        const l = wall(d.x), r = wall(w - d.x), f = wall(h - d.y);
        d.far += 1.6 * (l * l + r * r + f * f); d.close += 1.6 * (l * l * l + r * r * r + f * f * f);
        const by = (g) => 0.8 * (PRESSURE * Math.max(d.far - REST, 0) * g + NEAR * d.close * g * g);
        d.x += by(l) - by(r); d.y -= by(f);
      }
      for (let k = 0; k < m; k++) {
        const g = q[k];
        if (g <= 0) continue;
        const d = drops[a[k]], e = drops[b[k]], x = e.x - d.x, y = e.y - d.y, l = Math.hypot(x, y);
        const press = PRESSURE * (Math.max(d.far - REST, -0.4) + Math.max(e.far - REST, -0.4)) / 2;
        const push = (press * g + NEAR * (d.close + e.close) / 2 * g * g) / 2 / Math.max(l, 1e-3);
        d.x -= x * push; d.y -= y * push; e.x += x * push; e.y += y * push;
      }
      for (const d of drops) {
        d.x = clamp(d.x, 1.2, w - 1.2); d.y = clamp(d.y, -4.8, h - 1.2);
        d.vx = d.x - d.px; d.vy = d.y - d.py;
      }
    }
    draw() {
      if (sharp(this.canvas, 2)) this.stale = true;
      if (!this.stale) return;
      this.stale = false;
      this.paint(this);
    }
  }

  // Every drop adds a soft spot to the colour channel of its stem. Where there is enough of
  // them there is liquid, in the colour of whoever has the most.
  function painter(canvas) {
    const gl = canvas.getContext("webgl", { premultipliedAlpha: true, antialias: false, preserveDrawingBuffer: true });
    if (!gl) return plain(canvas);
    const build = (v, f) => {
      const p = gl.createProgram();
      for (const [kind, text] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, "precision highp float;" + f]]) {
        const s = gl.createShader(kind);
        gl.shaderSource(s, text); gl.compileShader(s); gl.attachShader(p, s);
      }
      gl.bindAttribLocation(p, 0, "at"); gl.linkProgram(p);
      return p;
    };
    const spots = build("attribute vec3 at; uniform vec2 size; uniform float r; varying vec4 one; void main() { gl_Position = vec4(at.x / size.x * 2. - 1., 1. - at.y / size.y * 2., 0, 1); gl_PointSize = r; one = vec4(equal(vec4(at.z), vec4(0, 1, 2, 3))); }",
      "varying vec4 one; void main() { vec2 p = gl_PointCoord * 2. - 1.; float l = max(1. - dot(p, p), 0.); gl_FragColor = one * .3 * l * l; }");
    const glass = build("attribute vec3 at; varying vec2 uv; void main() { uv = at.xy; gl_Position = vec4(at.xy * 2. - 1., 0, 1); }",
      `varying vec2 uv; uniform sampler2D field; uniform float edge, up, clear;
      float sum(vec4 f) { return 2. * dot(f, vec4(1)); }
      void main() {
        vec4 f = texture2D(field, uv); float all = sum(f);
        float cover = clamp((all - .42) * edge + .5, 0., 1.);
        vec4 w = pow(f * 2. / max(all, .01), vec4(clear));
        vec3 c = (w.x * vec3(.953, .745, .341) + w.y * vec3(.886, .357, .271) + w.z * vec3(.345, .624, .878) + w.w * vec3(.455, .753, .447)) / max(dot(w, vec4(1)), 1e-4);
        float skin = clamp((all - sum(texture2D(field, uv + vec2(0, up)))) * 1.1, 0., 1.) * clamp(1. - (all - .42) / 1.6, 0., 1.);
        c = mix(c * (.68 + .3 * uv.y), vec3(1), .55 * skin);
        gl_FragColor = vec4(c, 1) * cover;
      }`);
    const at = (p, n) => gl.getUniformLocation(p, n);
    const points = gl.createBuffer(), corners = gl.createBuffer(), field = gl.createTexture(), frame = gl.createFramebuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, corners);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]), gl.STATIC_DRAW);
    gl.bindTexture(gl.TEXTURE_2D, field);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.enableVertexAttribArray(0);
    let was = "";
    return (tank) => {
      const { width: W, height: H } = canvas;
      if (!W || !H) return;
      const perPoint = W / tank.w, w = Math.ceil(W / 2), h = Math.ceil(H / 2);
      if (was !== (was = w + "x" + h)) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
        gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, field, 0);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
      gl.viewport(0, 0, w, h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); gl.useProgram(spots);
      gl.uniform2f(at(spots, "size"), tank.w, tank.h); gl.uniform1f(at(spots, "r"), 6 * perPoint);
      const list = new Float32Array(tank.drops.length * 3);
      // Between two steps of the liquid, where the drops would be by now.
      const t = still.matches ? 0 : tank.owed;
      tank.drops.forEach((d, i) => list.set([d.x + d.vx * t, d.y + d.vy * t, d.s], i * 3));
      gl.bindBuffer(gl.ARRAY_BUFFER, points); gl.bufferData(gl.ARRAY_BUFFER, list, gl.DYNAMIC_DRAW);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0); gl.drawArrays(gl.POINTS, 0, tank.drops.length);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, W, H); gl.clear(gl.COLOR_BUFFER_BIT); gl.disable(gl.BLEND); gl.useProgram(glass);
      gl.uniform1f(at(glass, "edge"), 2.8 * perPoint); gl.uniform1f(at(glass, "up"), 1.5 / tank.h); gl.uniform1f(at(glass, "clear"), tank.clear);
      gl.bindBuffer(gl.ARRAY_BUFFER, corners); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    };
  }
  function plain(canvas) {
    const c = canvas.getContext("2d");
    return (tank) => {
      const k = canvas.width / tank.w;
      c.clearRect(0, 0, canvas.width, canvas.height);
      for (const d of tank.drops) { c.fillStyle = `rgb(${STEMS[d.s]})`; c.beginPath(); c.arc(d.x * k, d.y * k, 2.6 * k, 0, 7); c.fill(); }
    };
  }

  // ---- The console. What it shows was recorded: the lamps, layer by layer, and the stems
  // are what Spillover made of this tune.
  const TIMES = 200, PITCHES = 48, SECONDS = 8;
  const LAYER = 0.42, FALL = 0.72, SPREAD = 0.3;
  const { sure: SURE, peaks: PEAKS } = window.demo;
  const box = $("console"), lampsAt = $("lamps"), fallAt = $("fall"), says = $("says"), clockAt = $("clock"), playAt = $("play"), again = $("again");
  const lanes = [...box.querySelectorAll(".lane")].map((el) => ({ el, wave: el.querySelector("canvas"), mute: el.querySelector(".m"), solo: el.querySelector(".s") }));
  const lampsTo = lampsAt.getContext("2d"), fallTo = fallAt.getContext("2d");
  const small = Object.assign(document.createElement("canvas"), { width: TIMES, height: PITCHES }), smallTo = small.getContext("2d"), pixels = smallTo.createImageData(TIMES, PITCHES);
  const N = TIMES * PITCHES;
  const muted = [false, false, false, false], soloed = [false, false, false, false];
  const hears = (s) => soloed.some(Boolean) ? soloed[s] : !muted[s];
  let glow = null, opinions = null, shares = new Float32Array(N * 4), lit = new Float32Array(N), holes = null;
  // Where the show is: nothing yet, splitting, falling, or done. `age` counts from its start.
  let act = "wait", age = 0, sparks = [], strength = 0, landed = 0;
  const gains = [1, 1, 1, 1];
  const mixture = PEAKS.map((p) => p.reduce((a, b) => a + b));
  const whole = mixture.reduce((a, b) => a + b);
  const tank = new Tank($("tank"), { full: 860, scale: 1, spouts: [0.78] });

  async function load() {
    const packed = await fetch("demo/film.gz");
    if (!packed.ok) throw Error(packed.status);
    const all = new Uint8Array(await new Response(packed.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
    glow = Float32Array.from(all.subarray(0, N), (v) => v / 255);
    opinions = SURE.map((_, k) => all.subarray(N + k * 2 * N, N + (k + 1) * 2 * N));
  }
  const share = (k, i, s) => { const v = opinions[k][i + (s >> 1) * N]; return (s & 1 ? v & 15 : v >> 4) / 15; };
  const winner = (i) => { let best = 0; for (let s = 1; s < 4; s++) if (shares[4 * i + s] > shares[4 * i + best]) best = s; return best; };

  function split() {
    stop();
    act = "split"; age = 0; sparks = []; landed = 0; shares.fill(0); lit.fill(0); strength = 1;
    again.disabled = true;
    if (still.matches) finish();
    wake();
  }
  function finish() {
    const last = opinions.length - 1;
    for (let i = 0; i < N; i++) for (let s = 0; s < 4; s++) shares[4 * i + s] = share(last, i, s);
    act = "done"; age = 0; landed = 1; strength = still.matches ? 1 : 0; lit.set(glow); again.disabled = false;
  }
  function spill() {
    act = "fall"; age = 0;
    const most = box.clientWidth < 600 ? 1300 : 3000, all = [];
    for (let i = 0; i < N; i++) if (glow[i] > 0.12) all.push(i);
    const step = Math.max(Math.ceil(all.length / most), 1);
    for (let k = 0; k < all.length; k += step) {
      const i = all[k], time = Math.floor(i / PITCHES), pitch = i % PITCHES, jitter = Math.sin(time * 12.9 + pitch * 78.2) * 0.5 + 0.5;
      sparks.push({ time, pitch, s: winner(i), glow: glow[i], wait: SPREAD * (0.5 * jitter + 0.5 * pitch / PITCHES) });
    }
    lit.fill(0);
  }

  function step(dt) {
    age += dt;
    if (act === "split") {
      const layer = Math.floor((age - 0.6) / LAYER);
      const near = 1 - Math.exp(-dt * 12);
      for (let i = 0; i < N; i++) {
        lit[i] += (glow[i] - lit[i]) * near;
        if (layer >= 0) for (let s = 0; s < 4; s++) shares[4 * i + s] += (share(Math.min(layer, SURE.length - 1), i, s) - shares[4 * i + s]) * near;
      }
      tank.clear = 0.8 + 3 * (SURE[clamp(layer, 0, SURE.length - 1)] ?? 0);
      tank.stale = true;
      tell(layer < 0 ? "Listening" : `${layer < 1 ? "First guess" : `Layer ${Math.min(layer, SURE.length - 1)} of ${SURE.length - 1}`}, ${Math.round(100 * SURE[clamp(layer, 0, SURE.length - 1)])}% sure`);
      if (layer >= SURE.length) spill();
    } else if (act === "fall") {
      tell("Pouring");
      landed = clamp((age - FALL * 0.9) / 0.5);
      if (age > FALL + SPREAD + 0.3) { finish(); sparks = []; }
    } else if (act === "done") {
      strength = Math.min(strength + dt * 2.2, 1);
      tank.clear = 3.5;
      tell("");
    }
  }
  let said = "";
  const tell = (text) => { if (said !== text) says.textContent = said = text; };

  function drawLamps() {
    if (sharp(lampsAt, 2) || !holes) {
      // A sheet with a hole per lamp, round or tall, lies on top.
      const { width: W, height: H } = lampsAt, wide = W / TIMES, high = H / PITCHES, radius = Math.min(wide, high) / 2;
      holes = Object.assign(document.createElement("canvas"), { width: W, height: H });
      const c = holes.getContext("2d"), sheet = c.createImageData(W, H), fine = wide < 3 ? 0.5 : 1;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const dx = Math.max(Math.abs((x + 0.5) % wide - wide / 2) - (wide / 2 - radius), 0), dy = Math.max(Math.abs((y + 0.5) % high - high / 2) - (high / 2 - radius), 0);
        const i = 4 * (y * W + x);
        sheet.data[i] = 23; sheet.data[i + 1] = 25; sheet.data[i + 2] = 26; sheet.data[i + 3] = 255 * fine * clamp(Math.hypot(dx, dy) - radius + 0.55);
      }
      c.putImageData(sheet, 0, 0);
    }
    const { width: W, height: H } = lampsAt;
    const at = playing || head > 0 ? head / SECONDS * TIMES : -1, data = pixels.data;
    for (let t = 0; t < TIMES; t++) {
      const behind = at - t, light = playing ? 0.65 + (behind >= 0 && behind < 18 ? 0.8 * (1 - behind / 18) ** 2 : 0) : 1;
      for (let p = 0; p < PITCHES; p++) {
        const i = t * PITCHES + p, to = 4 * ((PITCHES - 1 - p) * TIMES + t);
        let on = lit[i] * strength, R = 32, G = 35, B = 36;
        if (on > 0.01) {
          let r2 = 0, g2 = 0, b2 = 0, sum = 1e-6, top = 0, who = 0;
          for (let s = 0; s < 4; s++) {
            const v = shares[4 * i + s], q = v * v, c = STEMS[s];
            sum += q; r2 += q * c[0]; g2 += q * c[1]; b2 += q * c[2];
            if (v > top) { top = v; who = s; }
          }
          if (act === "done") on *= light * lerp(0.07, 1, gains[who]);
          const known = smooth((top - 0.28) / 0.4), glare = Math.max(on - 0.75, 0) * 0.9, k = 0.08 + 0.92 * Math.min(on, 1);
          const tone = (grey, c) => { const v = lerp(grey, c / sum, known); return v + (255 - v) * glare; };
          R = lerp(R, tone(125, r2), k); G = lerp(G, tone(126, g2), k); B = lerp(B, tone(120, b2), k);
        }
        data[to] = R; data[to + 1] = G; data[to + 2] = B; data[to + 3] = 255;
      }
    }
    smallTo.putImageData(pixels, 0, 0);
    lampsTo.imageSmoothingEnabled = false;
    lampsTo.drawImage(small, 0, 0, W, H);
    lampsTo.drawImage(holes, 0, 0);
  }

  function drawWaves() {
    lanes.forEach(({ wave }, s) => {
      sharp(wave);
      const c = wave.getContext("2d"), r = wave.width / wave.clientWidth, w = wave.clientWidth, h = wave.clientHeight;
      c.setTransform(r, 0, 0, r, 0, 0); c.clearRect(0, 0, w, h);
      if (act === "wait" || act === "split") return;
      const count = Math.floor(w / 3), peaks = PEAKS[s], loud = lerp(0.12, 1, gains[s]);
      for (let i = 0; i < count; i++) {
        const along = i / count, from = Math.floor(along * peaks.length), to = Math.max(Math.floor((i + 1) / count * peaks.length), from + 1);
        let peak = 0;
        for (let k = from; k < to; k++) peak += peaks[k] / 100 / (to - from);
        const t = act === "done" ? 1 : clamp((age - FALL * 0.9 - SPREAD * along) / 0.3), grown = t * (1 + 0.5 * (1 - t)) * loud;
        const y = Math.min(Math.max(peak ** 0.7 * h * 0.5 * grown, 0.7 * t), h / 2);
        const past = head > 0 && along < head / SECONDS;
        c.fillStyle = `rgb(${STEMS[s].map((v) => past ? v + (255 - v) * 0.4 : v * lerp(0.5, 1, gains[s]))})`;
        c.fillRect(i * 3, h / 2 - y, 2, 2 * y);
      }
      if (head > 0) { c.fillStyle = "#fff"; c.fillRect(head / SECONDS * w - 0.75, 0, 1.5, h); }
    });
  }

  let drawn = false;
  function drawFall() {
    if (!sparks.length) { if (drawn) fallTo.clearRect(0, 0, fallAt.width, fallAt.height); drawn = false; return; }
    drawn = true;
    sharp(fallAt, 2);
    const base = fallAt.getBoundingClientRect(), r = fallAt.width / base.width, from = lampsAt.getBoundingClientRect(), cell = from.width / TIMES;
    const rows = lanes.map(({ wave }) => wave.getBoundingClientRect());
    fallTo.setTransform(r, 0, 0, r, 0, 0); fallTo.clearRect(0, 0, base.width, base.height);
    for (const p of sparks) {
      const t = Math.max((age - p.wait) / FALL, 0);
      if (t >= 1) continue;
      const x0 = from.left + (p.time + 0.5) * cell - base.left, y0 = from.bottom - (p.pitch + 0.5) * from.height / PITCHES - base.top, row = rows[p.s];
      const ease = smooth(t), x = lerp(x0, row.left - base.left + p.time / TIMES * row.width, ease);
      const y = lerp(y0, (row.top + row.bottom) / 2 - base.top - (p.pitch / PITCHES - 0.5) * 0.5 * row.height, t * t), size = lerp(Math.max(cell * 0.85, 1.6), 1.8, ease);
      fallTo.globalAlpha = (0.35 + 0.65 * p.glow) * (1 - Math.max(t - 0.85, 0) * 5) * (hears(p.s) ? 1 : clamp(1 - 2.5 * t));
      fallTo.fillStyle = `rgb(${STEMS[p.s]})`;
      fallTo.fillRect(x - size / 2, y - size / 2, size, size * (1 + 1.2 * t));
    }
    fallTo.globalAlpha = 1;
  }

  // ---- Sound. Nothing is fetched or heard before someone presses play.
  let sound = null, playing = false, head = 0, began = 0, loading = false;
  const PAD = 0.25;
  async function open() {
    const context = new (window.AudioContext || window.webkitAudioContext)();
    const names = ["vocals", "drums", "bass", "other"];
    const buffers = await Promise.all(names.map(async (n) => {
      const answer = await fetch(`demo/${n}.mp3`);
      if (!answer.ok) throw Error(answer.status);
      return context.decodeAudioData(await answer.arrayBuffer());
    }));
    const out = context.createGain();
    out.gain.value = 0.7; out.connect(context.destination);
    const parts = buffers.map((buffer) => {
      const gain = context.createGain(), ear = context.createAnalyser();
      ear.fftSize = 1024; gain.connect(ear); ear.connect(out);
      return { buffer, gain, ear, wave: new Float32Array(1024) };
    });
    return { context, parts };
  }
  async function start(from = head) {
    if (loading) return;
    try {
      loading = true;
      sound ??= await open();
      await sound.context.resume();
    } catch { sound = null; tell("The tune did not load"); return; } finally { loading = false; }
    halt();
    const when = sound.context.currentTime + 0.04;
    sound.parts.forEach((p, s) => {
      const source = p.source = sound.context.createBufferSource();
      Object.assign(source, { buffer: p.buffer, loop: true, loopStart: PAD, loopEnd: PAD + SECONDS });
      source.connect(p.gain); p.gain.gain.value = hears(s) ? 1 : 0;
      source.start(when, PAD + from);
    });
    began = when - from; playing = true; mark(); wake();
  }
  const halt = () => sound?.parts.forEach((p) => { p.source?.stop(); p.source = null; });
  function stop() { halt(); playing = false; mark(); }
  const mark = () => { playAt.classList.toggle("on", playing); playAt.setAttribute("aria-label", playing ? "Pause" : "Play"); };
  function levels() {
    if (!playing) return [0, 0, 0, 0];
    return sound.parts.map((p) => { p.ear.getFloatTimeDomainData(p.wave); let top = 0; for (const v of p.wave) top = Math.max(top, Math.abs(v)); return Math.min(Math.sqrt(top), 1); });
  }

  playAt.onclick = () => playing ? (stop(), wake()) : start();
  again.onclick = () => { head = 0; split(); };
  function mix() {
    lanes.forEach(({ el, mute, solo }, s) => {
      mute.setAttribute("aria-pressed", muted[s]); solo.setAttribute("aria-pressed", soloed[s]); el.classList.toggle("off", !hears(s));
      if (sound) sound.parts[s].gain.gain.setTargetAtTime(hears(s) ? 1 : 0, sound.context.currentTime, 0.012);
    });
    wake();
  }
  lanes.forEach(({ wave, mute, solo }, s) => {
    mute.onclick = () => { muted[s] = !muted[s]; mix(); };
    solo.onclick = (e) => {
      if (e.ctrlKey || e.metaKey) { const alone = soloed[s] && soloed.filter(Boolean).length === 1; soloed.fill(false); soloed[s] = !alone; } else soloed[s] = !soloed[s];
      mix();
    };
    seekable(wave);
  });
  function seekable(el) {
    const go = (e) => { const r = el.getBoundingClientRect(); head = clamp((e.clientX - r.left) / r.width, 0, 0.999) * SECONDS; if (playing) start(head); else wake(); };
    el.addEventListener("click", (e) => { if (act === "done") go(e); });
  }
  seekable(lampsAt);
  document.addEventListener("keydown", (e) => {
    if (!seen || e.ctrlKey || e.metaKey || e.altKey || e.target.closest("input, textarea")) return;
    if (e.key >= "1" && e.key <= "4") lanes[e.key - 1].solo.click();
  });

  // ---- The puddle at the end of the page. It takes four liquids, a pointer and scrolling.
  const puddleAt = $("puddle"), puddle = new Tank(puddleAt, { full: 1000, scale: 5, spouts: [0.12, 0.38, 0.62, 0.88] });
  let filled = false, extra = [0, 0, 0, 0], turn = 0;
  function size() {
    // About as many drops on every screen, and the same depth.
    puddle.scale = clamp(puddleAt.clientWidth / 290, 1.9, 6);
    puddle.fit();
    puddle.full = Math.min(Math.round(puddle.w * puddle.h / 7.5), 1500);
    tank.fit(); wake();
  }
  const puddleHolds = () => (filled ? [0.12, 0.13, 0.12, 0.13] : [0, 0, 0, 0]).map((v, s) => v + extra[s]);
  function stirs(t) {
    let last = null;
    t.canvas.addEventListener("pointermove", (e) => {
      const r = t.canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      if (last && !still.matches) { t.stir(x, y, x - last[0], y - last[1], t === puddle ? 22 : 16); wake(); }
      last = [x, y];
    });
    t.canvas.addEventListener("pointerleave", () => { last = null; });
  }
  stirs(tank); stirs(puddle);
  puddleAt.addEventListener("click", () => {
    // One more glass of the next stem, until it is nearly full.
    if (extra.reduce((a, b) => a + b) > 0.27) extra = [0, 0, 0, 0]; else extra[turn++ % 4] += 0.06;
    wake();
  });

  // ---- One clock for all of it. It stops when nothing moves or nothing is in view.
  let raf = 0, was = 0, seen = false, low = false, scrolled = scrollY, sway = 0;
  function wake() { if (!raf) { was = performance.now(); raf = requestAnimationFrame(tick); } }
  function tick(now) {
    raf = 0;
    const dt = clamp((now - was) / 1000, 0, 0.05);
    // Wheels scroll in jumps, which the puddle should not feel one by one.
    const speed = dt ? (scrollY - scrolled) / puddle.scale / (dt * PACE) : 0;
    sway += (speed - sway) * (1 - Math.exp(-dt * 9));
    const shove = clamp(sway * dt * 1.6, -0.5, 0.5);
    was = now; scrolled = scrollY;
    let busy = playing;
    if (seen && glow) {
      if (act !== "wait") step(dt);
      if (playing) head = ((sound.context.currentTime - began) % SECONDS + SECONDS) % SECONDS;
      gains.forEach((g, s) => { const to = +hears(s); gains[s] = Math.abs(to - g) < 0.01 || still.matches ? to : g + (to - g) * (1 - Math.exp(-dt * 14)); busy ||= gains[s] !== to; });
      drawLamps(); drawWaves(); drawFall();
      const loud = levels();
      lanes.forEach(({ el }, s) => el.style.setProperty("--loud", loud[s].toFixed(2)));
      const amounts = mixture.map((m, s) => Math.round(m / whole * 0.8 * landed * +hears(s) * 40) / 40);
      busy = tank.flow(dt, amounts, loud) || busy || act === "split" || act === "fall" || strength < 1;
      tank.draw();
      clockAt.textContent = `0:0${Math.floor(head)}`;
    }
    if (low) { busy = puddle.flow(dt, puddleHolds(), [0, 0, 0, 0], shove) || busy; puddle.draw(); }
    if (busy) raf = requestAnimationFrame(tick);
  }
  new IntersectionObserver(([e]) => {
    seen = e.isIntersecting;
    if (seen && act === "wait" && glow) split();
    if (seen) wake();
  }, { threshold: 0.15 }).observe(box);
  new IntersectionObserver(([e]) => { low = e.isIntersecting; filled ||= low; if (low) wake(); }).observe(puddleAt);
  addEventListener("scroll", () => { if (low) wake(); }, { passive: true });
  new ResizeObserver(size).observe(document.body);
  still.addEventListener("change", wake);
  size();
  load().then(() => { if (seen) split(); }, () => tell("The demo needs a newer browser"));
})();
