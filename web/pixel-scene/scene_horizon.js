// scene_horizon.js -- shape-based horizon outlines for the `far` band (scene-graph v4 `layer far: <words> ~<shape>`).
//
// ES module, zero dependencies, runs in the browser and in Node. Pure functions, no DOM.
//
//   horizonHeights(kind, W, seed, maxH)       -> { h:Int16Array(W) (pixels above the band's bottom row, >= 1), meta }
//   horizonTopRows(kind, W, seed, y0, y1)     -> Int16Array(W): first painted row of every column (the outline), within [y0, y1-1]
//   drawHorizon(buf, W, H, opts)              -> paints the band into an RGBA buffer (opaque pixels only, crisp, no anti-aliasing)
//
// Shapes (all seeded 1-D generators, deterministic for (kind, W, seed, band rows)):
//   jagged   sharp mountain peaks (max over cones with steep slopes + 1px jitter); lit/shadow faces; occasional snow rows
//            near the top of the tallest peaks when the layer colours contain a light colour (sprite palette or accent colour)
//   rolling  smooth low-frequency sines (dunes / hills); lit side where the crest rises to the right, shadow side where it
//            falls, a 1px crest highlight
//   blocky   rectangular building tops of varying width / height (+ the odd antenna); a few 1px lit windows at night / dusk
//   spiky    dense triangular conifer tops, lit left flank, dithered foliage rows on the shadow flank
//   flat     near-flat line with tiny 1px variation
// Colours are passed in (they come from the sprite-derived, time/weather-tinted layer colours); nothing here is a word list.

export const SHAPES = ['jagged', 'rolling', 'blocky', 'spiky', 'flat'];
const KIND_MAX_H = { jagged: 38, rolling: 18, blocky: 34, spiky: 24, flat: 5 };

export function hashString(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}
export function mulberry32(seed) {
  let a = (seed >>> 0) || 1;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
// stateless 2-D hash -> [0,1)
export function hash2(x, y, seed) {
  let h = (Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263) + Math.imul(seed | 0, 2147483647)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const mixc = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const lumc = (c) => (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255;
const rgb = (c) => [Math.round(c[0]), Math.round(c[1]), Math.round(c[2])];
const BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]].map((r) => r.map((v) => v / 16));

// ---------------------------------------------------------------------------------------------
// generators: heights in pixels above the band bottom (>= 1) + per-shape metadata
// ---------------------------------------------------------------------------------------------
function genJagged(W, rng, maxH, seed) {
  const peaks = [];
  let x = -rng() * 24;
  while (x < W + 24) {
    const H = Math.round(maxH * (0.42 + 0.58 * Math.pow(rng(), 0.75)));
    peaks.push({ x, H, s: 0.95 + rng() * 0.9 });
    x += 12 + rng() * 22;
  }
  const h = new Int16Array(W);
  for (let i = 0; i < W; i++) {
    let v = 3;
    for (const p of peaks) v = Math.max(v, 3 + p.H - p.s * Math.abs(i - p.x));
    const j = hash2(i >> 1, 5, seed);
    v += j < 0.22 ? -1 : j > 0.8 ? 1 : 0;
    h[i] = clamp(Math.round(v), 2, maxH);
  }
  return { h, meta: { peaks } };
}
function genRolling(W, rng, maxH) {
  const comps = [
    { A: 0.6, f: 1 / (70 + rng() * 40), ph: rng() * 6.283 },
    { A: 0.3, f: 1 / (34 + rng() * 16), ph: rng() * 6.283 },
    { A: 0.1, f: 1 / (20 + rng() * 8), ph: rng() * 6.283 },
  ];
  const h = new Int16Array(W), sv = new Float32Array(W);
  let lo = 1e9, hi = -1e9;
  for (let i = 0; i < W; i++) {
    let s = 0;
    for (const c of comps) s += c.A * Math.sin(6.283185 * c.f * i + c.ph);
    sv[i] = s; lo = Math.min(lo, s); hi = Math.max(hi, s);
  }
  const span = Math.max(1e-6, hi - lo);   // normalise to the realised range: the full height budget is always used
  for (let i = 0; i < W; i++) h[i] = clamp(Math.round(4 + (maxH - 4) * ((sv[i] - lo) / span)), 3, maxH);
  return { h, meta: {} };
}
function genBlocky(W, rng, maxH) {
  const buildings = [];
  const h = new Int16Array(W);
  let x = -Math.floor(rng() * 8), prev = 0;
  while (x < W) {
    const w = 6 + Math.floor(rng() * 12);
    let bh = 8 + Math.floor(rng() * (maxH - 8 + 1));
    if (rng() < 0.22) bh = 5 + Math.floor(rng() * 5);        // low gap building
    bh -= bh % 2;
    if (Math.abs(bh - prev) < 3) bh = clamp(bh + (bh + 4 <= maxH - 3 ? 4 : -4), 5, maxH - 3);
    const spire = bh >= 22 && rng() < 0.35 ? 3 + Math.floor(rng() * 3) : 0;
    buildings.push({ x0: x, x1: x + w, h: bh, spire, shade: Math.floor(rng() * 3) });
    for (let i = Math.max(0, x); i < Math.min(W, x + w); i++) h[i] = bh;
    if (spire) { const cx = x + (w >> 1); if (cx >= 0 && cx < W) h[cx] = bh + spire; }
    prev = bh;
    x += w;
  }
  return { h, meta: { buildings } };
}
function genSpiky(W, rng, maxH) {
  const trees = [];
  let x = -4;
  while (x < W + 8) {
    const Ht = Math.round(10 + (maxH - 10) * Math.pow(rng(), 0.9));
    trees.push({ x, H: Ht, s: 1.9 + rng() * 0.9 });
    x += 4 + Math.floor(rng() * 4);
  }
  const h = new Int16Array(W);
  for (let i = 0; i < W; i++) {
    let v = 4;
    for (const t of trees) v = Math.max(v, 3 + t.H - t.s * Math.abs(i - t.x));
    h[i] = clamp(Math.round(v), 3, maxH);
  }
  return { h, meta: { trees } };
}
function genFlat(W, rng, maxH, seed) {
  const h = new Int16Array(W);
  const base = 3, o1 = rng() * 100, o2 = rng() * 100;
  const vn = (x, o) => { const i = Math.floor(x), f = x - i, a = hash2(i, 1, seed + (o | 0)), b = hash2(i + 1, 1, seed + (o | 0)); return a + (b - a) * (f * f * (3 - 2 * f)); };
  for (let i = 0; i < W; i++) h[i] = clamp(base + (vn(i / 26 + o1, 3) > 0.62 ? 1 : 0) + (vn(i / 8 + o2, 9) > 0.86 ? 1 : 0), 2, maxH);
  return { h, meta: {} };
}
const GEN = { jagged: genJagged, rolling: genRolling, blocky: genBlocky, spiky: genSpiky, flat: genFlat };

export function horizonHeights(kind, W, seed, maxH) {
  const k = SHAPES.includes(kind) ? kind : 'rolling';
  const cap = Math.max(4, Math.min(maxH | 0 || KIND_MAX_H[k], KIND_MAX_H[k]));
  const rng = mulberry32((seed >>> 0) ^ (hashString(k) * 31));
  const g = GEN[k](W, rng, cap, seed >>> 0);
  return { kind: k, maxH: cap, h: g.h, meta: g.meta };
}

const topCache = new Map();
export function horizonTopRows(kind, W, seed, y0, y1) {
  const key = `${kind}|${W}|${seed >>> 0}|${y0}|${y1}`;
  const hit = topCache.get(key);
  if (hit) return hit;
  const k = SHAPES.includes(kind) ? kind : 'rolling';
  const room = Math.max(1, y1 - y0 - 1);
  const { h } = horizonHeights(k, W, seed, Math.min(KIND_MAX_H[k], room));
  const top = new Int16Array(W);
  for (let x = 0; x < W; x++) top[x] = y1 - Math.min(h[x], room);
  if (topCache.size > 64) topCache.clear();
  topCache.set(key, top);
  return top;
}

// ---------------------------------------------------------------------------------------------
// raster
// ---------------------------------------------------------------------------------------------
// opts: { y0, y1, c0:[r,g,b], c1:[r,g,b], kind, seed, palette:[[r,g,b]...], time:'day'|'night'|'dawn'|'dusk', tick,
//         worldW (width the outline is generated at, >= W; default W), ox (layer offset: buffer column x shows layer column x + ox) }
// W is the buffer (view) width. All patterns (dither, snow, windows) are computed in layer columns, so a panning layer has no seams.
export function drawHorizon(buf, W, H, opts) {
  const { y0, y1, kind, seed } = opts;
  const GW = Math.max(W, (opts.worldW | 0) || W);
  const ox = clamp(opts.ox | 0, 0, GW - W);
  const c0 = opts.c0, c1 = opts.c1;
  const pal = opts.palette || [];
  const time = opts.time || 'day';
  const tick = opts.tick | 0;
  const top = horizonTopRows(kind, GW, seed, y0, y1);
  const k = SHAPES.includes(kind) ? kind : 'rolling';
  const room = Math.max(1, y1 - y0 - 1);
  const gen = horizonHeights(k, GW, seed, Math.min(KIND_MAX_H[k], room));
  const hgt = (x) => y1 - top[clamp(x, 0, GW - 1)];
  const lit = rgb(mixc(c0, c1, 0.38)), mid = rgb(mixc(c0, c1, 0.18)), shade = rgb(mixc(c0, [0, 0, 0], 0.28)), body = rgb(c0);
  const put = (wx, y, c) => {   // wx: layer column
    const x = wx - ox;
    if (x < 0 || x >= W || y < y0 || y >= y1 || y >= H) return;
    const i = (y * W + x) * 4;
    buf[i] = c[0]; buf[i + 1] = c[1]; buf[i + 2] = c[2]; buf[i + 3] = 255;
  };
  // lightest colour among the accent and the sprite palette: used for snow caps / lit windows when it is actually light
  let light = c1;
  for (const p of pal) if (lumc(p) > lumc(light)) light = p;
  const lightOK = lumc(light) >= 0.6;

  if (k === 'blocky') {
    const night = time === 'night', dusk = time === 'dusk' || time === 'dawn';
    const lamp = rgb(lumc(c1) > 0.5 ? c1 : mixc(c1, [255, 220, 130], 0.75));
    const pLit = night ? 0.16 : dusk ? 0.07 : 0;
    for (const b of gen.meta.buildings) {
      const bc = rgb(mixc(c0, c1, 0.04 * b.shade));
      const x0 = Math.max(ox, b.x0), x1 = Math.min(ox + W, GW, b.x1);
      for (let x = x0; x < x1; x++) {
        const t = top[x];
        const spireX = b.spire ? b.x0 + ((b.x1 - b.x0) >> 1) : -999;
        for (let y = t; y < y1; y++) {
          let col = bc;
          if (x === spireX && y < y1 - b.h) col = shade;                                   // antenna
          else if (y === y1 - b.h || (x === spireX && y === y1 - b.h)) col = mid;         // roof line
          else if (x === b.x1 - 1) col = shade;                                            // shadowed right wall
          put(x, y, col);
        }
      }
      // windows: 1px on a 3px grid, lit ones at night (slow twinkle: a few toggle every 16 ticks)
      const wTop = y1 - b.h + 3;
      for (let wx = b.x0 + 2; wx < b.x1 - 2; wx += 3) for (let wy = wTop; wy < y1 - 2; wy += 3) {
        if (wx < ox || wx >= ox + W || wx >= GW || wy < top[wx]) continue;
        const r = hash2(wx, wy, seed + 17);
        const flick = hash2(wx, wy, seed + 31) < 0.08 && (tick >> 4) % 2 === 1;
        if (pLit > 0 && r < pLit && !flick) put(wx, wy, lamp);
        else if (pLit === 0 && r < 0.22) put(wx, wy, shade);
      }
    }
    return;
  }

  // snow line for jagged: top part of the tallest peaks
  const snowLine = gen.maxH * 0.72;
  for (let x = ox; x < ox + W; x++) {
    const hh = hgt(x), sl = hgt(x + 1) - hgt(x - 1);     // slope > 0: ridge rises to the right (left-facing, lit flank)
    const faceDepth = k === 'jagged' ? Math.max(3, Math.round(hh * 0.55)) : k === 'rolling' ? Math.min(8, Math.round(hh * 0.5)) : k === 'spiky' ? Math.min(7, Math.round(hh * 0.5)) : 1;
    for (let y = top[x]; y < y1; y++) {
      const d = y - top[x];
      const bay = BAYER[y & 3][x & 3];
      let col = body;
      if (k === 'flat') {
        col = d === 0 ? mid : (d === 1 && bay < 0.2) ? mid : body;
      } else if (k === 'rolling') {
        if (d === 0) col = sl >= 0 ? lit : mid;
        else if (d < faceDepth) {
          const f = d / faceDepth;
          if (sl > 0) col = bay > f * 1.05 ? lit : body;
          else if (sl < 0) col = bay < 0.9 - f ? shade : body;
        }
      } else if (k === 'jagged') {
        if (d === 0) col = sl >= 0 ? lit : mid;
        else if (d < faceDepth) {
          const f = d / faceDepth;
          if (sl > 0) col = bay > f * 1.05 ? mid : body;
          else if (sl < 0) col = bay < 0.95 - f ? shade : body;
        }
        if (lightOK && hh >= snowLine && hgt(x) - (y1 - y) >= -1) {
          const cap = (hh - snowLine) + (hash2(x >> 1, 3, seed) * 2 - 0.5);
          if (d <= cap && (d === 0 || hash2(x, y, seed + 5) > 0.18)) col = sl < 0 ? rgb(mixc(light, c0, 0.35)) : rgb(light);
        }
      } else if (k === 'spiky') {
        if (d === 0) col = sl > 0 ? mid : body;
        else if (d < faceDepth) {
          if (sl > 0) col = bay > d / faceDepth ? mid : body;
          else if (sl <= 0 && ((x + y) & 1) === 0 && d % 3 === 1) col = shade;
        }
      }
      put(x, y, col);
    }
  }
}
