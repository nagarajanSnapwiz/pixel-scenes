// scene_anim.js -- deterministic pixel animation for the pixel-scene renderer (scene-graph v4 `~anim`).
// Implements sections 2-3 of the deterministic pixel animation guide: five integer-math operators on the RENDERED
// (scaled, trimmed) sprite bitmap, contact-pivot pinning and kinematic inheritance down the on/in/hang/ride hierarchy.
//
// ES module, zero dependencies, no DOM. Everything is a pure function of (items, tick): a 12-tick cycle at ~8 fps.
//
//   buildBitmap(sprite, trimW, trimH, useHalf, flipX)  -> bmp {w,h,data:Uint8ClampedArray RGBA}
//   computeFacing(items)                               -> Map(id -> flipX)     (`faces`: sprites are drawn facing +x natively)
//   planMotion(anim, bmp, k, o)                        -> { tx, ty, disp(x,y)->[dx,dy]|null, heading }
//   computeFrame(items, k, opts)                       -> Map(id -> { anim, flipX, bmp, ox, oy, own:{tx,ty}, carrier:{x,y}, extras })
//   drawWeather(buf, W, H, weather, k, seed)           -> rain / snow particles (deterministic per seed + tick)
//
// Operators (all keep the contact pivot fixed: bottom row for standing things, top row for `rel hang`):
//   breathe  bottom-up waist overlap: on exhale ticks the rows above the 60% line shift 1px toward the pivot (upper torso
//            overlaps one waist row; no gap opens; planted feet never move)
//   patrol   alternating foot-row lift (bottom 25%, left / right half of the columns) + horizontal translation bounded to the
//            support span, sprite flipped on the return leg
//   sway     non-linear cantilever shear: rigid 30% near the pivot, then dx = round(A sin(2 pi k/12) * ((|v - vp| - .3)/.7)^1.35)
//   bob      rigid hull +-1px heave + 1px bow-to-stern column pitch; the world waterline (band sink) stays fixed so the renderer's
//            sink mask re-masks 1-2 hull rows every wave cycle
//   flicker  flame sway (warm luminous pixels only, wave rising up the flame) +
//            relative-luminance emitter mask (L >= .78 Lmax when Lmax >= 180); sparks rise only where there is air above, capped
//            (hooded) emitters just pulse + a 4x4 Bayer halo
// Micro-sprite protection: no internal shear / squash / foot lift when the rendered trim height < 8px (rigid motion still applies).
// Kinematic inheritance: x_child(k) = x_parent + disp_parent(contact point, k) + (own translation); a rigid `none` child
// therefore heaves / pitches in exact lockstep with its host, a living child adds its own intrinsic motion on top.

import { hash2, hashString } from './scene_horizon.js';

export const TICKS = 12;
export const FPS = 8;
export const ANIMS = ['none', 'breathe', 'sway', 'bob', 'flicker', 'patrol'];
export const MIN_INTERNAL_H = 8;
// Native facing is per sprite (spriteFacing below): the diffusion model draws side-view animals facing -x (left), the hand-drawn
// built-ins mostly face +x. A sprite is flipped when the heading it should show differs from its native facing.
export const NATIVE_FACING_RIGHT = true;       // legacy default, used only for mirror-symmetric sprites (where a flip is invisible)

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const sround = (v) => (v < 0 ? -Math.floor(-v + 0.5) : Math.floor(v + 0.5));   // symmetric rounding (no -0)
const BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]].map((r) => r.map((v) => v / 16));
const lumaOf = (r, g, b) => 0.299 * r + 0.587 * g + 0.114 * b;

// ---------------------------------------------------------------------------------------------
// bitmaps
// ---------------------------------------------------------------------------------------------
// Pixel-art upscaling (Scale2x / Scale3x, a.k.a. EPX / AdvMAME): enlarges by an integer factor and rounds staircase edges while
// keeping hard pixels and the sprite's own palette (never invents a colour, never blurs). Pixels compare equal on exact RGBA,
// transparent pixels all compare equal. Input / output: { w, h, rgba } with straight RGBA.
function pxKey(rgba, w, h, x, y) {
  if (x < 0) x = 0; else if (x >= w) x = w - 1;
  if (y < 0) y = 0; else if (y >= h) y = h - 1;
  const i = (y * w + x) * 4;
  return rgba[i + 3] === 0 ? -1 : (rgba[i] << 16) | (rgba[i + 1] << 8) | rgba[i + 2];
}
function epx(img, f) {
  const { w, h, rgba } = img, W = w * f, out = new Uint8ClampedArray(W * h * f * 4);
  const put = (X, Y, sx, sy) => { const si = (sy * w + sx) * 4, di = (Y * W + X) * 4; out[di] = rgba[si]; out[di + 1] = rgba[si + 1]; out[di + 2] = rgba[si + 2]; out[di + 3] = rgba[si + 3]; };
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const k = (dx, dy) => pxKey(rgba, w, h, x + dx, y + dy);
    const A = k(-1, -1), B = k(0, -1), C = k(1, -1), D = k(-1, 0), E = k(0, 0), F = k(1, 0), G = k(-1, 1), H = k(0, 1), I = k(1, 1);
    // each output cell takes E or one of its 4-neighbours (offsets into the source)
    let cells;
    if (B !== H && D !== F) {
      if (f === 2) {
        cells = [D === B ? [-1, 0] : [0, 0], B === F ? [1, 0] : [0, 0], D === H ? [-1, 0] : [0, 0], H === F ? [1, 0] : [0, 0]];
      } else {
        cells = [
          D === B ? [-1, 0] : [0, 0],
          (D === B && E !== C) || (B === F && E !== A) ? [0, -1] : [0, 0],
          B === F ? [1, 0] : [0, 0],
          (D === B && E !== G) || (D === H && E !== A) ? [-1, 0] : [0, 0],
          [0, 0],
          (B === F && E !== I) || (H === F && E !== C) ? [1, 0] : [0, 0],
          D === H ? [-1, 0] : [0, 0],
          (D === H && E !== I) || (H === F && E !== G) ? [0, 1] : [0, 0],
          H === F ? [1, 0] : [0, 0],
        ];
      }
    } else cells = new Array(f * f).fill([0, 0]);
    for (let cy = 0; cy < f; cy++) for (let cx = 0; cx < f; cx++) {
      const [ox, oy] = cells[cy * f + cx];
      put(x * f + cx, y * f + cy, clamp(x + ox, 0, w - 1), clamp(y + oy, 0, h - 1));
    }
  }
  return { w: W, h: h * f, rgba: out };
}
// Smallest chain of x2 / x3 passes that reaches at least `need` (1 = no pass): 2, 3, 4 = 2x2, 6 = 2x3.
export function upscalePixelArt(img, need) {
  const steps = need <= 1 ? [] : need <= 2 ? [2] : need <= 3 ? [3] : need <= 4 ? [2, 2] : [2, 3];
  return steps.reduce((cur, f) => epx(cur, f), img);
}
const upCache = new WeakMap();
function trimmedSource(src, grid, factor) {
  let m = upCache.get(src); if (!m) upCache.set(src, (m = new Map()));
  if (m.has(factor)) return m.get(factor);
  const base = new Uint8ClampedArray(src.trimW * src.trimH * 4);
  for (let y = 0; y < src.trimH; y++) for (let x = 0; x < src.trimW; x++) {
    const si = ((src.trimY + y) * grid + src.trimX + x) * 4, di = (y * src.trimW + x) * 4;
    base[di] = src.rgba[si]; base[di + 1] = src.rgba[si + 1]; base[di + 2] = src.rgba[si + 2]; base[di + 3] = src.rgba[si + 3];
  }
  const img = upscalePixelArt({ w: src.trimW, h: src.trimH, rgba: base }, factor);
  m.set(factor, img);
  return img;
}
// Trimmed source box scaled to trimW x trimH. Enlargements go through Scale2x/3x first (sharp, smooth-edged), then nearest-neighbour
// to the exact size (an exact integer factor needs no resampling at all); reductions stay plain nearest-neighbour. Optional flip.
export function buildBitmap(sprite, trimW, trimH, useHalf = false, flipX = false) {
  const src = useHalf && sprite.half ? sprite.half : sprite;
  const grid = useHalf && sprite.half ? 8 : 16;
  const need = Math.max(trimW / src.trimW, trimH / src.trimH);
  const img = trimmedSource(src, grid, need >= 1.5 ? Math.min(6, need) : 1);
  const data = new Uint8ClampedArray(trimW * trimH * 4);
  for (let dy = 0; dy < trimH; dy++) {
    const sy = Math.min(img.h - 1, Math.floor(((dy + 0.5) / trimH) * img.h));
    for (let dx = 0; dx < trimW; dx++) {
      const sx = Math.min(img.w - 1, Math.floor(((dx + 0.5) / trimW) * img.w));
      const si = (sy * img.w + sx) * 4;
      if (img.rgba[si + 3] === 0) continue;
      const x = flipX ? trimW - 1 - dx : dx;
      const di = (dy * trimW + x) * 4;
      data[di] = img.rgba[si]; data[di + 1] = img.rgba[si + 1]; data[di + 2] = img.rgba[si + 2]; data[di + 3] = 255;
    }
  }
  return { w: trimW, h: trimH, data };
}
const cloneBitmap = (b) => ({ w: b.w, h: b.h, data: new Uint8ClampedArray(b.data), padX: b.padX || 0 });

// Forward-map a bitmap through a displacement field: pixel (x,y) moves to (x+dx, y+dy). Static pixels are written first, moved
// pixels afterwards in bottom-up order so that the moved part overlaps (never leaves a gap in) the static part. Output has the
// same size; pixels pushed outside are dropped.
// `pad` extra columns are added on both sides (bmp.padX = pad) so sheared rows are never clipped at the trim box.
export function applyField(bmp, disp, pad = 0) {
  if (!disp) return bmp;
  const { w, h, data } = bmp;
  const ow = w + 2 * pad;
  const out = new Uint8ClampedArray(ow * h * 4);
  const moved = [];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y * w + x) * 4;
    if (data[i + 3] === 0) continue;
    const d = disp(x, y);
    if (d[0] === 0 && d[1] === 0) { const j = (y * ow + x + pad) * 4; out[j] = data[i]; out[j + 1] = data[i + 1]; out[j + 2] = data[i + 2]; out[j + 3] = 255; }
    else moved.push([x, y, d[0], d[1]]);
  }
  moved.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
  for (const [x, y, dx, dy] of moved) {
    const nx = x + dx + pad, ny = y + dy;
    if (nx < 0 || nx >= ow || ny < 0 || ny >= h) continue;
    const i = (y * w + x) * 4, j = (ny * ow + nx) * 4;
    out[j] = data[i]; out[j + 1] = data[i + 1]; out[j + 2] = data[i + 2]; out[j + 3] = 255;
  }
  return { w: ow, h, data: out, padX: pad };
}

// ---------------------------------------------------------------------------------------------
// motion planning (one operator per anim)
// ---------------------------------------------------------------------------------------------
const phaseOf = (seed) => hashString(`phase|${seed}`) % TICKS;

// triangle-wave position along [lo, hi] at speed 1px / 2 ticks
export function patrolPos(k, seed, lo, hi) {
  const L = hi - lo;
  if (L < 2) return { dx: Math.round((lo + hi) / 2), heading: 1, moving: false };
  const off = hashString(`pp|${seed}`) % (2 * L);
  const u = (Math.floor(k / 2) + off) % (2 * L);
  return { dx: lo + (u < L ? u : 2 * L - u), heading: u < L ? 1 : -1, moving: true };
}

// o: { seed, pivot:'bottom'|'top', lo, hi (patrol x range relative to the home position), noTravel }
export function planMotion(anim, bmp, k, o = {}) {
  const { w, h } = bmp;
  const seed = o.seed ?? 1;
  const ph = phaseOf(seed);
  const hang = o.pivot === 'top';
  const internal = h >= MIN_INTERNAL_H;             // micro-sprite protection
  const plan = { tx: 0, ty: 0, disp: null, heading: 1, padX: 0 };
  const cyc = (k + ph) % TICKS;      // integer position in the 12-tick cycle (no float drift at the thresholds)
  if (anim === 'breathe' && internal) {
    const exhale = cyc >= TICKS / 2;
    const split = Math.floor(0.6 * h);
    if (exhale) plan.disp = hang ? (x, y) => [0, y >= h - split ? -1 : 0] : (x, y) => [0, y < split ? 1 : 0];
  } else if (anim === 'sway' && internal) {
    const A = clamp(Math.round(h * 0.09), 1, 3);
    const s = Math.sin((2 * Math.PI * cyc) / TICKS), vp = hang ? 0 : 1;
    plan.padX = A;
    plan.disp = (x, y) => {
      const v = h > 1 ? y / (h - 1) : 0;
      const wgt = Math.pow(Math.max(0, (Math.abs(v - vp) - 0.3) / 0.7), 1.35);
      return [sround(A * s * wgt), 0];
    };
  } else if (anim === 'flicker' && internal) {
    // flames sway as well as flicker: only the warm luminous pixels (the flame) lean, as a wave that travels up the flame;
    // the wick / logs / lamp body underneath stay put. Rigid bottom 25% of the flame, tip moves most.
    const fl = flameMask(bmp);
    if (fl) {
      const H = fl.bottom - fl.top + 1, A = H >= 10 ? 2 : 1;
      plan.padX = A;
      plan.disp = (x, y) => {
        if (!fl.mask[y * w + x]) return [0, 0];
        const u = H > 1 ? (fl.bottom - y) / (H - 1) : 0;            // 0 at the flame base, 1 at the tip
        const wgt = Math.pow(Math.max(0, (u - 0.25) / 0.75), 1.2);
        return [sround(A * wgt * Math.sin((2 * Math.PI * (cyc - 2 * u)) / TICKS)), 0];
      };
    }
  } else if (anim === 'bob') {
    const ang = (2 * Math.PI * cyc) / TICKS;
    const sv = Math.sin(ang), cv = Math.cos(ang);
    const heave = sv > 0.34 ? 1 : sv < -0.34 ? -1 : 0;
    const tilt = cv > 0.5 ? 1 : cv < -0.5 ? -1 : 0;
    plan.ty = heave;
    if (tilt && w >= 6) {
      const mid = (w - 1) / 2;
      plan.disp = (x) => [0, Math.abs(x - mid) >= w / 4 ? clamp(heave + tilt * (x < mid ? -1 : 1), -1, 1) - heave : 0];
    }
  } else if (anim === 'patrol') {
    const stepOdd = Math.floor(cyc / 3) % 2 === 1;
    const zoneTop = Math.floor(0.75 * h), midX = w / 2;
    if (internal) plan.disp = (x, y) => [0, y >= zoneTop && (stepOdd ? x >= midX : x < midX) ? -1 : 0];
    if (!o.noTravel && o.hi != null && o.lo != null) {
      const p = patrolPos(k, seed, o.lo, o.hi);
      plan.tx = p.dx; plan.heading = p.moving ? p.heading : 0;
    }
  }
  return plan;
}

// Flame pixels: warm (red clearly above blue) and luminous (L >= .5 Lmax, Lmax >= 180), i.e. the same envelope the flicker
// operator lights up, minus white / grey highlights (candle wax, metal). null when the sprite has no flame.
export function flameMask(bmp) {
  const { w, h, data } = bmp;
  let Lmax = 0;
  for (let i = 0; i < w * h; i++) if (data[i * 4 + 3]) Lmax = Math.max(Lmax, lumaOf(data[i * 4], data[i * 4 + 1], data[i * 4 + 2]));
  if (Lmax < 180) return null;
  const mask = new Uint8Array(w * h);
  let top = h, bottom = -1, n = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y * w + x) * 4;
    if (!data[i + 3]) continue;
    const r = data[i], g = data[i + 1], b = data[i + 2];
    if (lumaOf(r, g, b) >= 0.5 * Lmax && r - b >= 60 && r + 20 >= g) { mask[y * w + x] = 1; n++; if (y < top) top = y; if (y > bottom) bottom = y; }
  }
  return n >= 3 && bottom - top >= 2 ? { mask, top, bottom } : null;
}

// flicker: colour pulse on the emitter mask + sparks (only where air is above) + Bayer halo. Returns { bmp, extras }.
export function flickerFrame(bmp, k, seed, o = {}) {
  const { w, h, data } = bmp;
  const out = cloneBitmap(bmp);
  const extras = [];
  let Lmax = 0;
  const L = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    if (data[i * 4 + 3] === 0) continue;
    L[i] = lumaOf(data[i * 4], data[i * 4 + 1], data[i * 4 + 2]);
    if (L[i] > Lmax) Lmax = L[i];
  }
  if (Lmax < 180) return { bmp: out, extras, emitters: 0 };
  const emit = new Uint8Array(w * h);
  let n = 0, er = 0, eg = 0, eb = 0;
  for (let i = 0; i < w * h; i++) if (data[i * 4 + 3] && L[i] >= 0.78 * Lmax) { emit[i] = 1; n++; er += data[i * 4]; eg += data[i * 4 + 1]; eb += data[i * 4 + 2]; }
  if (!n) return { bmp: out, extras, emitters: 0 };
  // pulse: deterministic per (seed, tick); emitter pixels dim by one or two steps, everything else stays static
  const r = hash2(k, 7, seed);
  const f = r < 0.25 ? 0.78 : r < 0.55 ? 0.9 : 1;
  for (let i = 0; i < w * h; i++) if (emit[i]) for (let c = 0; c < 3; c++) out.data[i * 4 + c] = Math.round(data[i * 4 + c] * f);
  const alphaAt = (x, y) => (x < 0 || x >= w || y < 0 ? 0 : y >= h ? 255 : data[(y * w + x) * 4 + 3]);
  // sparks: columns with an emitter pixel whose column-top pixel is part of the luminous envelope (L >= .5 Lmax) and has air above
  for (let x = 0; x < w; x++) {
    let topY = -1, hasEmit = false;
    for (let y = 0; y < h; y++) {
      if (topY < 0 && data[(y * w + x) * 4 + 3]) topY = y;
      if (emit[y * w + x]) hasEmit = true;
    }
    if (topY < 0 || !hasEmit || L[topY * w + x] < 0.5 * Lmax) continue;
    const life = 5, off = Math.floor(hash2(x, 3, seed) * life);
    const t = (k + off) % life, gen = Math.floor((k + off) / life);
    if (hash2(x, gen, seed + 11) >= 0.4) continue;
    const sy = topY - 1 - t;
    if (alphaAt(x, sy)) continue;
    const i0 = (topY * w + x) * 4;
    extras.push({ x, y: sy, r: data[i0], g: data[i0 + 1], b: data[i0 + 2], a: Math.round(255 - t * 38), spark: true });
  }
  // halo: 4x4 Bayer-dithered glow around the emitter pixels (suppressed over the sprite itself)
  const base = (o.night ? 105 : o.dusk ? 78 : 42) * (0.75 + 0.25 * f);
  const hr = Math.round(er / n), hg = Math.round(eg / n), hb = Math.round(eb / n);
  const seen = new Map();
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (!emit[y * w + x]) continue;
    for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) {
      const d = Math.abs(dx) + Math.abs(dy);
      if (d === 0 || d > 4) continue;
      const px = x + dx, py = y + dy;
      if (px >= 0 && px < w && py >= 0 && py < h && data[(py * w + px) * 4 + 3]) continue;
      const key = py * 1000 + px;
      const cov = 1 - d / 5;
      if (!seen.has(key) || seen.get(key) < cov) seen.set(key, cov);
    }
  }
  for (const [key, cov] of seen) {
    const py = Math.floor((key + 500) / 1000), px = key - py * 1000;
    if (BAYER[((py % 4) + 4) % 4][((px % 4) + 4) % 4] < cov * 0.75) extras.push({ x: px, y: py, r: hr, g: hg, b: hb, a: Math.round(base * cov), halo: true });
  }
  extras.sort((a, b) => a.y - b.y || a.x - b.x);
  return { bmp: out, extras, emitters: n };
}

// ---------------------------------------------------------------------------------------------
// facing
// ---------------------------------------------------------------------------------------------
// Native facing of a 16x16 sprite from its pixels: +1 = faces +x (right), -1 = faces -x (left).
//   * an explicit sprite.facing (the hand-drawn built-ins) wins;
//   * an exactly mirror-symmetric sprite has no facing: the legacy +x (a flip is invisible anyway);
//   * otherwise score = eye + 1.5 * head mass, both in [-1, 1] relative to the opaque box centre:
//       eye   mean x of interior pixels in the top 60% that are much darker than all 4 neighbours (eyes, nostrils);
//       mass  mean x of the "thick" pixels (opaque with all 4 neighbours opaque) in the top half: heads and necks, not tails,
//             legs or ears.
//     Right only when score > 0.3; anything less clear is left, which is how the model draws side-view animals (117/117 dumped
//     diffusion sprites face left; mirrored copies are called right 92/117 times).
// Cached per sprite object (live sprites are cached per caption, so this is a per-caption cache).
const facingCache = new WeakMap();
export function spriteFacingScore(rgba) {
  const A = (x, y) => x >= 0 && y >= 0 && x < 16 && y < 16 && rgba[(y * 16 + x) * 4 + 3] > 0;
  const lum = (x, y) => { const i = (y * 16 + x) * 4; return 0.3 * rgba[i] + 0.59 * rgba[i + 1] + 0.11 * rgba[i + 2]; };
  let x0 = 16, x1 = -1, y0 = 16, y1 = -1;
  for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) if (A(x, y)) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  if (x1 < 0) return { score: 0, symmetric: true };
  let symmetric = true;
  for (let y = y0; y <= y1 && symmetric; y++) for (let x = x0; x <= x1; x++) {
    const i = (y * 16 + x) * 4, j = (y * 16 + (x0 + x1 - x)) * 4;
    if (rgba[i + 3] !== rgba[j + 3] || (rgba[i + 3] && (rgba[i] !== rgba[j] || rgba[i + 1] !== rgba[j + 1] || rgba[i + 2] !== rgba[j + 2]))) { symmetric = false; break; }
  }
  const cx = (x0 + x1) / 2, hw = Math.max(1, (x1 - x0) / 2), h = y1 - y0 + 1;
  const inner = (x, y) => A(x, y) && A(x - 1, y) && A(x + 1, y) && A(x, y - 1) && A(x, y + 1);
  let m = 0, mc = 0, e = 0, ec = 0;
  for (let y = y0; y < y0 + h * 0.5; y++) for (let x = x0; x <= x1; x++) if (inner(x, y)) { m += (x - cx) / hw; mc++; }
  for (let y = y0 + 1; y < y0 + h * 0.6; y++) for (let x = x0 + 1; x < x1; x++) {
    if (!inner(x, y)) continue;
    const L0 = lum(x, y), nb = [lum(x - 1, y), lum(x + 1, y), lum(x, y - 1), lum(x, y + 1)];
    if (nb.every((v) => v - L0 > 45) || nb.filter((v) => v - L0 > 60).length >= 3) { e += (x - cx) / hw; ec++; }
  }
  const eye = ec ? e / ec : 0, mass = mc ? m / mc : 0;
  return { score: eye + 1.5 * mass, eye, mass, symmetric };
}
export function spriteFacing(sprite) {
  if (!sprite) return 1;
  if (sprite.facing === 1 || sprite.facing === -1) return sprite.facing;
  if (facingCache.has(sprite)) return facingCache.get(sprite);
  let f = NATIVE_FACING_RIGHT ? 1 : -1;
  if (sprite.rgba && sprite.rgba.length >= 1024) {
    const r = spriteFacingScore(sprite.rgba);
    if (!r.symmetric) f = r.score > 0.3 ? 1 : -1;
  }
  facingCache.set(sprite, f);
  return f;
}
// item.raw.faces = [target ids]. The subject is flipped when the direction of its nearest target differs from the sprite's native
// facing (spriteFacing). Both halves of a mutual `faces` pair come out right.
export function computeFacing(items) {
  const byId = new Map(items.map((i) => [i.id, i]));
  const flips = new Map();
  for (const it of items) {
    const f = it.raw && it.raw.faces;
    if (!Array.isArray(f) || !f.length) continue;
    const cx = it.xBox + it.trimW / 2;
    let best = null;
    for (const id of f) {
      const t = byId.get(id);
      if (!t || t === it) continue;
      const d = Math.abs(t.xBox + t.trimW / 2 - cx);
      if (!best || d < best.d) best = { d, t };
    }
    if (!best) continue;
    const dir = Math.sign(best.t.xBox + best.t.trimW / 2 - cx);
    if (dir === 0) continue;
    flips.set(it.id, dir !== spriteFacing(it.sprite));
  }
  return flips;
}

// ---------------------------------------------------------------------------------------------
// frame computation with kinematic inheritance
// ---------------------------------------------------------------------------------------------
function cachedBitmap(item, flip) {
  const c = item._bmpCache || (item._bmpCache = {});
  const key = flip ? 'f' : 'n';
  if (!c[key]) c[key] = buildBitmap(item.sprite, item.trimW, item.trimH, !!item.useHalfSprite, flip);
  return c[key];
}
// A patrolling sprite must not walk into a neighbour on the same plane (same parent, or both roots) whose box overlaps it
// vertically. Its travel toward each neighbour is limited to the free gap; if the neighbour also patrols, to half the gap,
// so two walkers can never meet. Neighbours already overlapping on that side block travel toward them entirely.
export function patrolNeighbourBounds(it, items) {
  let lo = -Infinity, hi = Infinity;
  const cx = it.xBox + it.trimW / 2;
  for (const o of items) {
    if (o === it || o.parent === it || it.parent === o) continue;
    if ((it.isChild ? o.parent !== it.parent : o.isChild)) continue;
    const oy = Math.min(it.yBox + it.trimH, o.yBox + o.trimH) - Math.max(it.yBox, o.yBox);
    if (oy <= 0.5 * Math.min(it.trimH, o.trimH)) continue;
    const share = resolveAnim(o) === 'patrol' ? 0.5 : 1;
    const ocx = o.xBox + o.trimW / 2;
    if (ocx < cx || (ocx === cx && String(o.id) < String(it.id))) {
      const gap = it.xBox - (o.xBox + o.trimW) - 1;
      lo = Math.max(lo, gap > 0 ? -Math.floor(gap * share) : 0);
    } else {
      const gap = o.xBox - (it.xBox + it.trimW) - 1;
      hi = Math.min(hi, gap > 0 ? Math.floor(gap * share) : 0);
    }
  }
  return { lo, hi };
}

export function resolveAnim(item) {
  const a = item.raw && item.raw.anim;
  let anim = ANIMS.includes(a) ? a : 'none';
  if (anim === 'bob' && !(item.band && item.band.prim === 'ripples') && !(item.isChild)) anim = 'none';   // nothing to float on
  return anim;
}

const itemSeed = (it) => (it.raw && Number.isFinite(Number(it.raw.seed)) ? Number(it.raw.seed) : hashString(it.id)) | 0;
// Patrol range of a walking sprite (relative to its home position): a child walks its host's support span, a root walks
// +-1.2x its width inside its layer (item.layerW when the scene has a world wider than the view, else W), never into a neighbour.
export function patrolRange(it, items, W = 192) {
  let lo, hi;
  if (it.isChild && it.parent) {
    lo = it.parent.xBox - it.xBox; hi = it.parent.xBox + it.parent.trimW - (it.xBox + it.trimW);
    // ...and only where the host's top reaches the walker's feet: across the whole box, a man on a rounded boulder walked out over
    // its slopes and hung in the air. Both flips of the host (its facing is decided later) must hold him.
    const sp = it.rel !== 'hang' && it.parent.sprite ? supportedSpan(it) : null;
    if (sp) { lo = Math.max(lo, sp.lo); hi = Math.min(hi, sp.hi); }
  } else { const LW = it.layerW || W, R = clamp(Math.round(it.trimW * 1.2), 8, 24); lo = Math.max(-R, 2 - it.xBox); hi = Math.min(R, LW - 2 - (it.xBox + it.trimW)); }
  const nb = patrolNeighbourBounds(it, items);
  lo = Math.max(lo, nb.lo); hi = Math.min(hi, nb.hi);
  if (hi < lo) { lo = 0; hi = 0; }
  return { lo, hi, seed: itemSeed(it) };
}

// Centre shifts [lo, hi] of a child over which every host column under its centre has its top at most 1 px below the child's feet
// (host bitmap in both flips); null when the host has no bitmap to read.
function supportedSpan(it) {
  const p = it.parent, foot = it.yBox + it.trimH - 1 - p.yBox, c0 = Math.round(it.xBox + it.trimW / 2 - p.xBox);
  let lo = 0, hi = 0;
  for (const flip of [false, true]) {
    let b;
    try { b = cachedBitmap(p, flip); } catch { return null; }
    const ok = (x) => { if (x < 0 || x >= b.w) return false; for (let y = 0; y <= Math.min(b.h - 1, foot + 1); y++) if (b.data[(y * b.w + x) * 4 + 3]) return true; return false; };
    if (!ok(c0)) return { lo: 0, hi: 0 };
    let a = c0, z = c0;
    while (ok(a - 1)) a--;
    while (ok(z + 1)) z++;
    lo = flip ? Math.max(lo, a - c0) : a - c0; hi = flip ? Math.min(hi, z - c0) : z - c0;
  }
  return { lo, hi };
}

// opts: { time:'day'|'night'|'dawn'|'dusk', W:192 }
export function computeFrame(items, k, opts = {}) {
  const W = opts.W || 192;
  const time = opts.time || 'day';
  const flips = computeFacing(items);
  const byDepth = items.slice().sort((a, b) => (a.hierarchyDepth || 0) - (b.hierarchyDepth || 0));
  const out = new Map();
  for (const it of byDepth) {
    const anim = resolveAnim(it);
    const hang = it.isChild && it.rel === 'hang';
    const hasFaces = flips.has(it.id);
    // patrol range (relative to the home position), bounded to the support span
    const { lo, hi, seed } = anim === 'patrol' ? patrolRange(it, items, W) : { lo: 0, hi: 0, seed: itemSeed(it) };
    // facing flip: a `faces` constraint pins the heading (patrol then marches in place); otherwise the return leg flips
    let flip = flips.get(it.id) || false;
    let plan = planMotion(anim, cachedBitmap(it, flip), k, { seed, pivot: hang ? 'top' : 'bottom', lo, hi, noTravel: hasFaces });
    if (anim === 'patrol' && !hasFaces && plan.heading && plan.heading !== spriteFacing(it.sprite)) { flip = !flip; plan = planMotion(anim, cachedBitmap(it, flip), k, { seed, pivot: hang ? 'top' : 'bottom', lo, hi }); }
    const baseBmp = cachedBitmap(it, flip);
    let bmp = applyField(baseBmp, plan.disp, plan.padX);
    let extras = [];
    if (anim === 'flicker') {
      const fr = flickerFrame(bmp, k, seed, { night: time === 'night', dusk: time === 'dusk' || time === 'dawn' });
      bmp = fr.bmp; extras = fr.extras;
    }
    // passive carrier motion: parent's total displacement + the parent's displacement field at this child's contact point
    let cx = 0, cy = 0;
    if (it.isChild && it.parent && out.has(it.parent.id)) {
      const pe = out.get(it.parent.id);
      const p = it.parent;
      const px = typeof it.px === 'number' ? it.px : 5;
      let lx = it.xBox + clamp(Math.round((px / 10) * it.trimW), 0, Math.max(0, it.trimW - 1)) - p.xBox;
      if (pe.flipX) lx = p.trimW - 1 - lx;
      lx = clamp(lx, 0, p.trimW - 1);
      const ly = clamp(hang ? it.yBox - 1 - p.yBox : it.yBox + it.trimH - p.yBox, 0, p.trimH - 1);
      const d = pe.plan.disp ? pe.plan.disp(lx, ly) : [0, 0];
      cx = pe.ox + d[0]; cy = pe.oy + d[1];
      // keep the cargo on the host's box: a host pitching 1px never carries it off the canvas edge
    }
    const entry = { id: it.id, anim, flipX: flip, bmp, plan, own: { tx: plan.tx, ty: plan.ty }, carrier: { x: cx, y: cy }, ox: cx + plan.tx, oy: cy + plan.ty, extras };
    out.set(it.id, entry);
  }
  return out;
}

// `X on far`: after the layout is solved, re-seat every far-band object on the horizon ground line: the far band's bottom edge
// (= top of the ground / water band below), planted 1px into it. Sprites are drawn in front of the far outline, so nothing shows
// under the object. Children (and deeper descendants) move with their host. The foot is clamped so the sprite stays on the canvas.
export function seatFarObjects(items) {
  for (const it of items) {
    if (it.isChild || !it.raw || !Number.isFinite(Number(it.raw.yFoot)) || !it.band.isOverlay) continue;
    const foot = Math.max(it.trimH + 1, it.band.yEndPx + 1), delta = foot - it.yFoot;
    if (!delta) continue;
    const move = (o) => { o.yBox += delta; o.yFoot += delta; };
    move(it);
    for (const c of items) { let p = c.parent; while (p && p !== it) p = p.parent; if (p === it) move(c); }
  }
  return items;
}

// ---------------------------------------------------------------------------------------------
// weather particles (cheap, deterministic per seed + tick). Writes into an RGBA buffer with alpha blending.
// ---------------------------------------------------------------------------------------------
// ox: camera shift of the particle layer (world-anchored rain / snow when the camera pans; 0 = screen-fixed as before)
export function drawWeather(buf, W, H, weather, k, seed = 1, ox = 0) {
  const blend = (x, y, r, g, b, a) => {
    if (x < 0 || x >= W || y < 0 || y >= H) return;
    const i = (y * W + x) * 4, al = a / 255;
    buf[i] = Math.round(r * al + buf[i] * (1 - al)); buf[i + 1] = Math.round(g * al + buf[i + 1] * (1 - al)); buf[i + 2] = Math.round(b * al + buf[i + 2] * (1 - al)); buf[i + 3] = 255;
  };
  if (weather === 'rain' || weather === 'storm') {
    const n = weather === 'storm' ? 90 : 55, sp = weather === 'storm' ? 7 : 5;
    for (let i = 0; i < n; i++) {
      const x0 = Math.floor(hash2(i, 1, seed) * (W + H)), y0 = Math.floor(hash2(i, 2, seed) * H);
      const y = (y0 + k * sp) % H;
      const x = (x0 - Math.floor((k * sp) / 3) - Math.floor(y / 3) - ox) % W;
      const xx = ((x % W) + W) % W;
      blend(xx, y, 190, 210, 235, 150); blend(xx - 1, y + 1, 190, 210, 235, 110);
    }
  } else if (weather === 'snow') {
    for (let i = 0; i < 48; i++) {
      const x0 = hash2(i, 1, seed) * W, y0 = hash2(i, 2, seed) * H, sp = 1 + (hash2(i, 3, seed) < 0.5 ? 0 : 1);
      const y = Math.floor(y0 + (k * sp) / 2) % H;
      const x = ox ? ((Math.floor(x0 + Math.sin((k + i * 3) / 5) * 1.6 + W) - ox) % W + W) % W : Math.floor(x0 + Math.sin((k + i * 3) / 5) * 1.6 + W) % W;
      blend(x, y, 245, 248, 255, 230);
    }
  }
}
