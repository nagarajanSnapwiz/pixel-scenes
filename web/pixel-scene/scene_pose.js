// scene_pose.js -- pose stand-ins for story actors: nearest-neighbour bitmap operators on ONE rendered sprite (scene_story.js).
//
// ES module, zero dependencies, no DOM. Everything is a pure function of (base bitmap, pose state).
// Every operator is an inverse map: an output pixel looks up one or more candidate source pixels (first opaque one wins), so no
// operator ever blurs, blends or invents a colour (the sprite's palette is kept exactly) and none leaves holes inside the body.
// Bitmaps: { w, h, data: Uint8ClampedArray RGBA, padX, padTop }. The ORIGINAL sprite box sits at columns [padX, padX + W0) and rows
// [padTop, padTop + H0) of the output; padding is added symmetrically left / right and only at the top, so the foot row (the contact
// pivot) never moves and the renderer draws the bitmap at (xBox - padX, yBox - padTop). The base bitmap must face +x (front = right).
//
//   spriteMetrics(base)                    -> { W, H, x0, x1, xm, legTop, headX, headY, unit }   (cached per base bitmap)
//   poseFrame(base, st)                    -> { bmp, oy, shadowK }   st: see below
//   POSES                                  -> the pose / action names poseFrame understands
//
// st = { mode, t (ticks since the mode started), prev (previous mode), prevT (its age when it ended; transitions ease over EASE
//        ticks), phase (gait cycle 0..1 by distance travelled), face (+1 / -1), turnU (0..1 while turning), jumpT (ticks into a jump),
//        jumpH (arc height px), breathT (free-running tick for breathing) }
//   holds   stand alert sit lie crouch graze bow rear sleep
//   gaits   walk trot gallop bound sneak glide drive        jump / turn are transient actions layered on top
//   v5      fly swim climb roll float fall fight dance work emote push touch throw (ACTION_POSES)
//   extra st fields (v5): rigid (no legs, no breathing: things, vehicles), scale (grow / shrink, about the foot), vis (0..1: ordered
//           dither fade, a pixel is either kept or dropped), lean (-1..1 px-ish forward lean for push / fight / throw frames)

export const HOLD_POSES = ["stand", "alert", "sit", "lie", "crouch", "graze", "bow", "rear", "sleep"];
// sneak = crouched walk, glide = moving without leg motion (rigid things, skates), drive = a vehicle rolling (1px bob, no legs)
export const GAIT_POSES = ["walk", "trot", "gallop", "bound", "sneak", "glide", "drive"];
// v5 action poses (scene_story.js v5 motions): looping or one-shot deformations; vertical travel (hops, flight, bounces) is the
// timeline's `alt`, never the pose's oy, so every one of these keeps the foot row planted in the bitmap
export const ACTION_POSES = ["fly", "swim", "climb", "roll", "float", "fall", "fight", "dance", "work", "emote", "push", "touch", "throw"];
export const POSES = [...HOLD_POSES, ...GAIT_POSES, "jump", "turn", ...ACTION_POSES];
export const EASE = 3;                 // ticks a pose transition takes
export const JUMP_TICKS = 12;          // 2 anticipation + 7 air + 2 landing + 1 recover
export const TURN_TICKS = 4;

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const lerp = (a, b, u) => a + (b - a) * u;
const smooth = (u) => { u = clamp(u, 0, 1); return u * u * (3 - 2 * u); };

// ------------------------------------------------------------------------------------------------ metrics
const metricsCache = new WeakMap();
export function spriteMetrics(base) {
  let m = metricsCache.get(base);
  if (m) return m;
  const { w, h, data } = base;
  const px = base.padX || 0, pt = base.padTop || 0;
  const W = w - 2 * px, H = h - pt;
  const A = (x, y) => x >= 0 && y >= 0 && x < W && y < H && data[((y + pt) * w + x + px) * 4 + 3] > 0;
  let x0 = W, x1 = -1, y0 = H, sx = 0, n = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (A(x, y)) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); sx += x; n++; }
  if (!n) { x0 = 0; x1 = W - 1; y0 = 0; }
  const xm = n ? sx / n : W / 2;
  // legs: the bottom rows where the silhouette splits into 2+ runs (separate legs); clamped to a sane band of the height
  const runs = (y) => { let r = 0, prev = false; for (let x = 0; x < W; x++) { const a = A(x, y); if (a && !prev) r++; prev = a; } return r; };
  let legTop = H;
  for (let y = H - 1; y >= 0; y--) { if (runs(y) >= 2) legTop = y; else if (y < H - 2) break; }
  legTop = clamp(legTop, Math.round(y0 + 0.5 * (H - y0)), Math.round(H - Math.max(2, 0.15 * (H - y0))));
  const headX = x0 + 0.6 * (x1 - x0 + 1);          // front 40% of the body
  const headY = y0 + 0.55 * (H - y0);              // top 55%
  const unit = Math.max(1, Math.round((H - y0) / 14));   // one "sprite pixel" at the rendered scale (13-16 px source sprites)
  m = { W, H, x0, x1, y0, xm, legTop, headX, headY, unit };
  metricsCache.set(base, m);
  return m;
}

// ------------------------------------------------------------------------------------------------ operator core
// inv(bx, by) -> array of candidate source points [sx, sy] (base-frame coordinates, may be fractional: floored), first opaque wins.
function warp(inp, M, inv, addX = 0, addTop = 0) {
  addX = Math.max(0, Math.ceil(addX)); addTop = Math.max(0, Math.ceil(addTop));
  const ipx = inp.padX || 0, ipt = inp.padTop || 0;
  const padX = ipx + addX, padTop = ipt + addTop;
  const w = inp.w + 2 * addX, h = inp.h + addTop;
  const out = new Uint8ClampedArray(w * h * 4);
  for (let oy = 0; oy < h; oy++) for (let ox = 0; ox < w; ox++) {
    const cands = inv(ox - padX, oy - padTop);
    if (!cands) continue;
    for (const c of cands) {
      if (!c) continue;
      const sx = Math.floor(c[0] + ipx + 1e-6), sy = Math.floor(c[1] + ipt + 1e-6);
      if (sx < 0 || sy < 0 || sx >= inp.w || sy >= inp.h) continue;
      const si = (sy * inp.w + sx) * 4;
      if (!inp.data[si + 3]) continue;
      const di = (oy * w + ox) * 4;
      out[di] = inp.data[si]; out[di + 1] = inp.data[si + 1]; out[di + 2] = inp.data[si + 2]; out[di + 3] = 255;
      break;
    }
  }
  return { w, h, data: out, padX, padTop };
}

// uniform squash / stretch about the foot row and column cx (sx, sy > 1 enlarge)
function opScale(b, M, sx, sy, cx = M.xm + 0.5) {
  if (Math.abs(sx - 1) < 1e-3 && Math.abs(sy - 1) < 1e-3) return b;
  const H = M.H;
  return warp(b, M, (x, y) => [[cx + (x + 0.5 - cx) / sx - 0.5, H - (H - (y + 0.5)) / sy - 0.5]],
    sx > 1 ? M.W * (sx - 1) / 2 + 1 : 0, sy > 1 ? H * (sy - 1) + 1 : 0);
}
// per-column vertical scale about the foot row: s(x) (1 = unchanged)
function opColScale(b, M, s) {
  let mx = 1;
  for (let x = -2; x < M.W + 2; x++) mx = Math.max(mx, s(x));
  const H = M.H;
  return warp(b, M, (x, y) => [[x, H - (H - (y + 0.5)) / s(x) - 0.5]], 0, mx > 1 ? H * (mx - 1) + 1 : 0);
}
// per-column vertical shift d(x) (integer px, + = down) of the rows above yLimit (rows below stay; they are covered by moved pixels).
// fill: vacated pixels fall back to the unmoved pixel (stretches a neck instead of opening a gap)
function opColShift(b, M, d, yLimit, fill = false) {
  let up = 0;
  for (let x = 0; x < M.W; x++) up = Math.max(up, -d(x));
  return warp(b, M, (x, y) => {
    const dy = d(x);
    if (!dy) return [[x, y]];
    const sy = y - dy;
    const moved = sy < yLimit ? [x, sy] : null;
    const stat = y >= yLimit || fill ? [x, y] : null;
    return [moved, stat];
  }, 0, up);
}
// a region R(x,y) of the source moves by (dx, dy); vacated pixels keep the unmoved pixel when fill, else turn transparent
function opRegion(b, M, R, dx, dy, fill = true) {
  if (!dx && !dy) return b;
  return warp(b, M, (x, y) => {
    const sx = x - dx, sy = y - dy;
    const moved = R(sx, sy) ? [sx, sy] : null;
    const stat = fill || !R(x, y) ? [x, y] : null;
    return [moved, stat];
  }, Math.abs(dx), Math.max(0, -dy));
}
// per-row horizontal shift dx(y)
function opRowShift(b, M, dxf) {
  let mx = 0;
  for (let y = 0; y < M.H; y++) mx = Math.max(mx, Math.abs(dxf(y)));
  if (!mx) return b;
  return warp(b, M, (x, y) => [[x - dxf(y), y]], mx, 0);
}
export function flipBitmap(b) {
  const { w, h, data } = b, out = new Uint8ClampedArray(data.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const si = (y * w + x) * 4, di = (y * w + (w - 1 - x)) * 4;
    out[di] = data[si]; out[di + 1] = data[si + 1]; out[di + 2] = data[si + 2]; out[di + 3] = data[si + 3];
  }
  return { w, h, data: out, padX: b.padX || 0, padTop: b.padTop || 0 };
}

// quarter turns (q = 0..3, clockwise) of the original box about its centre, then dropped so the lowest opaque row sits on the foot
// row again (a rolling thing keeps touching the ground). An exact pixel permutation: no colour is ever made up.
function opRotate(b, M, q) {
  q = ((q % 4) + 4) % 4;
  if (!q) return b;
  const W = M.W, H = M.H, cx = W / 2, cy = H / 2, odd = q % 2 === 1;
  const dy = odd ? (H - W) / 2 : 0;
  const addX = odd ? Math.max(0, Math.ceil((H - W) / 2) + 1) : 0, addTop = odd ? Math.max(0, W - H + 1) : 0;
  let r = warp(b, M, (x, y) => {
    let rx = x + 0.5 - cx, ry = y - dy + 0.5 - cy;
    for (let k = 0; k < q; k++) { const t = rx; rx = ry; ry = -t; }      // inverse of (rx, ry) -> (-ry, rx)
    return [[cx + rx - 0.5, cy + ry - 0.5]];
  }, addX, addTop);
  // drop to the foot row
  let low = -1;
  for (let y = r.h - 1; y >= 0 && low < 0; y--) for (let x = 0; x < r.w; x++) if (r.data[(y * r.w + x) * 4 + 3]) { low = y; break; }
  const sh = low >= 0 ? r.h - 1 - low : 0;
  if (sh > 0) {
    const out = new Uint8ClampedArray(r.data.length);
    out.set(r.data.subarray(0, (r.h - sh) * r.w * 4), sh * r.w * 4);
    r = { ...r, data: out };
  }
  return r;
}
// ordered (Bayer 4x4) dither fade: a pixel is kept while its threshold is below vis (0..1); kept pixels keep their exact colour.
// The pattern is anchored to the original box so it does not crawl as the padding changes.
const BAYER4 = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];
function opDither(b, vis) {
  if (vis >= 1) return b;
  const out = new Uint8ClampedArray(b.data.length), px = b.padX || 0, pt = b.padTop || 0;
  for (let y = 0; y < b.h; y++) for (let x = 0; x < b.w; x++) {
    const i = (y * b.w + x) * 4;
    if (!b.data[i + 3]) continue;
    const bx = ((x - px) % 4 + 4) % 4, by = ((y - pt) % 4 + 4) % 4;
    if ((BAYER4[by][bx] + 0.5) / 16 < vis) { out[i] = b.data[i]; out[i + 1] = b.data[i + 1]; out[i + 2] = b.data[i + 2]; out[i + 3] = 255; }
  }
  return { ...b, data: out };
}
// forward lean of the body above the legs (px at the top row, + = toward the front, i.e. +x before the facing flip); legs stay planted
function opLean(b, M, px) {
  px = Math.round(px);
  if (!px) return b;
  const top = M.y0, lt = Math.max(top + 1, M.legTop);
  return opRowShift(b, M, (y) => (y >= lt ? 0 : Math.round((px * (lt - y)) / (lt - top))));
}

// ------------------------------------------------------------------------------------------------ poses (amount a in 0..1)
const tfront = (M, x, from = 0.5) => clamp((x - (M.x0 + from * (M.x1 - M.x0))) / Math.max(1, (1 - from) * (M.x1 - M.x0)), 0, 1);
const trear = (M, x, to = 0.5) => clamp(((M.x0 + to * (M.x1 - M.x0)) - x) / Math.max(1, to * (M.x1 - M.x0)), 0, 1);
const bodyH = (M) => M.H - M.y0;

function poseHold(b, M, mode, a) {
  if (a <= 0) return b;
  switch (mode) {
    case "alert": {     // head (front-top quadrant) up, neck stretched: ears pricked
      const up = Math.max(1, Math.round(a * M.unit));
      return opRegion(b, M, (x, y) => x >= M.headX && y < M.headY, 0, -up, true);
    }
    case "graze": {     // head / neck rows above the legs dip toward the ground at the front, tapering to the shoulders
      const D = Math.round(a * 0.4 * bodyH(M));
      return opColShift(b, M, (x) => Math.round(D * smooth(tfront(M, x, 0.58))), M.legTop, false);
    }
    case "crouch": return opScale(b, M, 1 + 0.08 * a, 1 - 0.24 * a);
    case "lie": case "sleep": return opScale(b, M, 1 + 0.16 * a, 1 - 0.46 * a);
    case "sit": {       // hindquarters lowered and compressed, chest stays up
      b = opColScale(b, M, (x) => 1 - a * 0.48 * smooth(trear(M, x, 0.6)));
      return opRegion(b, M, (x, y) => x >= M.headX && y < M.headY, 0, -Math.round(a * M.unit), true);   // chest / head up
    }
    case "rear": {      // front half raised: whole columns sheared up, hind feet planted
      const R = a * 0.42 * bodyH(M);
      return opColShift(b, M, (x) => -Math.round(R * tfront(M, x, 0.3)), M.H, false);
    }
    case "bow": {       // play bow: chest down at the front, rump up
      return opColScale(b, M, (x) => 1 - a * 0.34 * smooth(tfront(M, x, 0.45)) + a * 0.14 * smooth(trear(M, x, 0.45)));
    }
    default: return b;
  }
}

// breathing for idle holds: the rows above the 60% line sink 1px on the exhale half of a 24-tick cycle
function breathe(b, M, t, period = 24) {
  if (((t % period) + period) % period < period / 2) return b;
  const split = Math.floor(M.y0 + 0.4 * bodyH(M));
  return opColShift(b, M, () => 1, split, false);
}

// legs: the rows below legTop, split at the body's centre of mass into the rear and front pair. Each pair swings (a shear that is 0 at
// the leg top and sf / sr px at the hoof, so a leg never detaches from the body) and lifts (lf / lr px, leaving air under the hoof).
function opLegs(b, M, sf, sr, lf, lr) {
  if (!sf && !sr && !lf && !lr) return b;
  const span = Math.max(1, M.H - M.legTop);
  const shear = (S, y) => Math.round((S * (y - M.legTop + 1)) / span);
  const ipx = b.padX || 0, ipt = b.padTop || 0;
  const A = (x, y) => { const X = x + ipx, Y = y + ipt; return X >= 0 && Y >= 0 && X < b.w && Y < b.h && b.data[(Y * b.w + X) * 4 + 3] > 0; };
  return warp(b, M, (x, y) => {
    const out = [];
    for (const [S, L, front] of [[sf, lf, true], [sr, lr, false]]) {
      const ys = y + L;
      if (ys < M.legTop || ys >= M.H) continue;
      const xs = x - shear(S, ys);
      if ((xs >= M.xm) === front && A(xs, ys)) out.push([xs, ys]);
    }
    if (y < M.legTop) out.push([x, y]);
    return out;
  }, Math.max(Math.abs(sf), Math.abs(sr)), Math.max(0, lf, lr) > 0 ? 0 : 0);
}

// gaits: 4 key frames per stride (contact / passing / crossed / passing). Faster gaits swing and lift further, bob and rock the body.
function poseGait(b, M, mode, phase, amt = 1) {
  if (amt <= 0) return { b, oy: 0 };
  const u = M.unit;
  const q = Math.floor((((phase % 1) + 1) % 1) * 4);
  let oy = 0;
  if (mode === "walk" || mode === "trot") {
    const S = mode === "walk" ? u : u + 1, L = mode === "walk" ? u : u + 1;
    if (q === 0) b = opLegs(b, M, S, -S, 0, 0);
    else if (q === 2) b = opLegs(b, M, -S, S, 0, 0);
    else b = opLegs(b, M, 0, 0, q === 1 ? L : 0, q === 3 ? L : 0);
    if (q === 1 || q === 3) b = opRegion(b, M, (x, y) => y < M.legTop, 0, -1, true);       // passing: body rides 1px high
    else if (mode === "trot") oy = 0;
  } else if (mode === "gallop") {
    const S = 2 * u, L = u + 1;
    if (q === 0) { b = opLegs(b, M, S, -S, 0, 0); b = opColShift(b, M, (x) => -Math.round(u * tfront(M, x, 0.5)), M.legTop, true); oy = -u; }
    else if (q === 1) { b = opLegs(b, M, Math.round(S / 2), -Math.round(S / 2), L, 0); oy = -2 * u; }
    else if (q === 2) { b = opLegs(b, M, -u, u, L, L); b = opColShift(b, M, (x) => Math.round(u * tfront(M, x, 0.5)), M.legTop, true); oy = -u; }
    else { b = opLegs(b, M, 0, u, 0, L); oy = 0; }
  }
  return { b, oy: Math.round(oy * amt) };
}

// a hop (bound / jump): squash at take-off and landing, stretch + nose-up rising, nose-down falling. u in 0..1 over the air phase
function airborne(b, M, u, H) {
  const rise = u < 0.5;
  const k = 1 - Math.abs(2 * u - 1);                // 0 at take-off / landing, 1 at the apex
  const st = 0.12 * (1 - k);                        // stretch strongest leaving / reaching the ground
  b = opScale(b, M, 1 - st * 0.6, 1 + st);
  const tilt = Math.round((rise ? -1 : 1) * M.unit * (1 - k));
  b = opColShift(b, M, (x) => Math.round(tilt * (tfront(M, x, 0.5) - trear(M, x, 0.5)) ), M.H, false);
  // legs tucked near the apex
  if (k > 0.5) b = opRegion(b, M, (x, y) => y >= M.legTop, 0, -M.unit, false);
  return { b, oy: -Math.round(H * 4 * u * (1 - u)) };
}
function squashLand(b, M, a) { return opScale(b, M, 1 + 0.12 * a, 1 - 0.2 * a); }

// v5 action poses. t = ticks since the mode started (loops are pure functions of t), st.phase = distance-driven cycle (roll, push).
function poseAction(b, M, mode, t, st) {
  const rigid = !!st.rigid, u = M.unit;
  const cyc = (n) => ((t % n) + n) % n;
  switch (mode) {
    case "fly": {          // wing flap: the top of the body lifts / spreads on the up-stroke, legs tucked under (rows pulled up 1 unit)
      const k = cyc(4);
      if (!rigid) b = opRegion(b, M, (x, y) => y >= M.legTop, 0, -Math.min(u, Math.max(0, M.H - M.legTop - 1)), true);
      if (k === 0) { b = opRegion(b, M, (x, y) => y < M.y0 + 0.45 * bodyH(M), 0, -1, true); b = opScale(b, M, 1.06, 1); }
      else if (k === 2) b = opColShift(b, M, () => 1, Math.floor(M.y0 + 0.3 * bodyH(M)), false);
      return b;
    }
    case "swim": {         // porpoising: front and back tilt in turn (6-tick cycle)
      const k = Math.floor(cyc(12) / 6) ? 1 : -1;
      return opColShift(b, M, (x) => Math.round(k * (tfront(M, x, 0.5) - trear(M, x, 0.5))), M.H, false);
    }
    case "climb": {        // reared up, legs pumping
      b = poseHold(b, M, "rear", 0.45);
      if (!rigid) b = opLegs(b, M, cyc(6) < 3 ? u : -u, cyc(6) < 3 ? -u : u, cyc(6) < 3 ? u : 0, 0);   // front legs reach, hind legs push
      return b;
    }
    case "roll": return opRotate(b, M, Math.floor((st.phase || 0) * 4));
    case "float": return opLean(b, M, cyc(24) < 12 ? 1 : -1);
    case "fall": return opLean(opScale(b, M, 0.94, 1.08), M, 2);
    case "fight": {        // lunge (2 ticks), hold low (3), recoil (3)
      const k = cyc(8);
      b = poseHold(b, M, "crouch", 0.35);
      return opLean(b, M, k < 2 ? 2 * u : k < 5 ? u : -u);
    }
    case "dance": {        // squash / stretch with the hop (the hop height is the timeline's alt)
      const k = cyc(10);
      const sy = [0.86, 1.1, 1.06, 1.1, 0.9, 1, 1, 1, 1, 1][k];
      b = opScale(b, M, 2 - sy > 1 ? 1 + (1 - sy) * 0.6 : 1 - (sy - 1) * 0.5, sy);
      return k >= 5 && k < 9 ? opLean(b, M, k < 7 ? u : -u) : b;
    }
    case "work": {         // busy bob: dip toward the work and back (6-tick cycle)
      const k = cyc(6);
      if (k >= 3) return b;
      return rigid ? opLean(b, M, u) : poseHold(b, M, "graze", k === 1 ? 0.45 : 0.25);
    }
    case "emote": {        // squash / stretch bounce
      const k = cyc(6);
      return k === 0 ? opScale(b, M, 1.08, 0.9) : k <= 2 ? opScale(b, M, 0.95, 1.08) : b;
    }
    case "push": {         // lean into it, legs walking
      b = opLean(b, M, 2 * u);
      if (!rigid) b = poseGait(b, M, "walk", st.phase || 0, 1).b;
      return b;
    }
    case "touch": return opLean(b, M, u);
    case "throw": return opLean(b, M, t < 4 ? -2 * u : t < 7 ? 2 * u : 0);
    default: return b;
  }
}

// ------------------------------------------------------------------------------------------------ icons (emote / sleep)
// tiny overlays drawn above an actor's head (simple.html): 1 = outline (dark), 2 = fill. Not sprite pixels: they carry their own colour.
const ICON_ROWS = {
  heart: ["0110110", "1221221", "1222221", "1222221", "0122210", "0012100", "0001000"],
  bang: ["111", "121", "121", "121", "111", "121", "111"],
  ques: ["01110", "12221", "11121", "01221", "01210", "01110", "01210", "01110"],
  note: ["00110", "00121", "00121", "01121", "12221", "12210", "0110"],
  drop: ["00100", "01210", "12221", "12221", "01110"],
  zed: ["11111", "12221", "00121", "01210", "12221", "11111"],
  spark: ["00100", "01210", "12221", "01210", "00100"]
};
export const ICONS = Object.keys(ICON_ROWS);
export const ICON_COLORS = { heart: [226, 70, 92], bang: [250, 214, 72], ques: [250, 250, 250], note: [130, 190, 255], drop: [120, 190, 250], zed: [236, 236, 250], spark: [255, 236, 140] };
export function iconBitmap(name) {
  const rows = ICON_ROWS[name];
  if (!rows) return null;
  const w = Math.max(...rows.map((r) => r.length)), h = rows.length, fill = ICON_COLORS[name], ink = [24, 26, 38];
  const data = new Uint8ClampedArray(w * h * 4);
  rows.forEach((r, y) => { for (let x = 0; x < r.length; x++) { const c = r[x] === "1" ? ink : r[x] === "2" ? fill : null; if (!c) continue; const i = (y * w + x) * 4; data[i] = c[0]; data[i + 1] = c[1]; data[i + 2] = c[2]; data[i + 3] = 255; } });
  return { w, h, data };
}
// icon for an emote verb ("laugh", "gasp", ...) or null (then the emote is just a bounce)
const ICON_WORDS = {
  heart: "love adore hug cuddle kiss blush smile beam grin admire swoon nuzzle snuggle cherish",
  bang: "gasp startle shock surprise scream shriek panic cheer yell shout jump flinch yelp exclaim alarm",
  ques: "wonder puzzle confuse shrug ponder scratch frown squint question doubt hesitate",
  note: "sing hum whistle chirp tweet chant yodel serenade",
  drop: "cry sob weep sweat sigh pout sniffle shiver tremble wail mourn",
  spark: "laugh giggle chuckle clap celebrate twinkle sparkle glow shine wink"
};
const ICON_OF = new Map(Object.entries(ICON_WORDS).flatMap(([k, ws]) => ws.split(" ").map((w) => [w, k])));
export function iconForVerb(verb) {
  for (const w0 of String(verb || "").toLowerCase().split(/[^a-z]+/).filter(Boolean)) {
    for (const w of [w0, w0.replace(/(ies)$/, "y"), w0.replace(/(es|s|ed|ing|d)$/, ""), w0.replace(/(ed|ing)$/, "e")]) if (ICON_OF.has(w)) return ICON_OF.get(w);
  }
  return null;
}

// ------------------------------------------------------------------------------------------------ frame
// The full pose of one actor at one tick. Transient actions first (jump / turn), then the gait or the eased hold.
export function poseFrame(base, st = {}) {
  const M = spriteMetrics(base);
  let b = base, oy = 0, shadowK = 1;
  const mode = st.mode || "stand";
  const t = st.t || 0;
  if (mode === "jump") {
    const j = st.jumpT ?? t, H = st.jumpH ?? Math.round(0.45 * bodyH(M));
    if (j < 2) b = squashLand(b, M, (j + 1) / 2);                      // anticipation: sink into a crouch
    else if (j < 9) { const r = airborne(b, M, (j - 2 + 0.5) / 7, H); b = r.b; oy = r.oy; shadowK = 1 - 0.35 * Math.min(1, -oy / Math.max(1, H)); }
    else if (j < 11) b = squashLand(b, M, j === 9 ? 1 : 0.5);         // landing
  } else if (mode === "bound") {
    // hop cycle: 1 tick squash on the ground, 4 ticks air, 1 tick landing squash (phase by distance: no sliding on the ground)
    const p = (((st.phase || 0) % 1) + 1) % 1, k = Math.floor(p * 6);
    const H = Math.max(3, Math.round(0.28 * bodyH(M)));
    if (k === 0) b = squashLand(b, M, 0.8);
    else if (k === 5) b = squashLand(b, M, 0.5);
    else { const r = airborne(b, M, (p * 6 - 1) / 4, H); b = r.b; oy = r.oy; shadowK = 1 - 0.3 * Math.min(1, -oy / H); }
  } else if (ACTION_POSES.includes(mode)) {
    b = poseAction(b, M, mode, t, st);
  } else if (GAIT_POSES.includes(mode)) {
    // ease out of a hold into the gait (2 ticks), then the stride
    if (st.prev && HOLD_POSES.includes(st.prev) && st.prev !== "stand" && t < EASE) b = poseHold(b, M, st.prev, 1 - (t + 1) / EASE);
    const q = Math.floor((((st.phase || 0) % 1) + 1) % 1 * 4);
    if (mode === "sneak") {                     // crouched, slow stride
      b = poseHold(b, M, "crouch", 0.7);
      if (!st.rigid) { const r = poseGait(b, M, "walk", st.phase || 0, 1); b = r.b; }
    } else if (mode === "glide") {              // no legs: a slight forward lean while moving
      if (!st.rigid) b = opLean(b, M, 1);
    } else if (mode === "drive") {              // a vehicle: the body above the wheels rides 1px high every other quarter
      if (q % 2 === 1) b = opRegion(b, M, (x, y) => y < M.y0 + 0.8 * bodyH(M), 0, -1, true);
    } else if (st.rigid) {                      // a thing that walks (a moving object): a 1px bounce instead of legs
      if (q % 2 === 1) b = opRegion(b, M, (x, y) => y < M.y0 + 0.8 * bodyH(M), 0, -1, true);
    } else {
      const r = poseGait(b, M, mode, st.phase || 0, 1);
      b = r.b; oy = r.oy;
    }
  } else {
    // holds: the previous pose unwinds while the new one winds in (EASE ticks); idle holds breathe, alert holds still
    const a = smooth((t + 1) / EASE);
    if (st.prev && st.prev !== mode && HOLD_POSES.includes(st.prev) && a < 1) b = poseHold(b, M, st.prev, 1 - a);
    if (mode !== "stand" && !(st.rigid && (mode === "alert" || mode === "rear" || mode === "graze" || mode === "bow"))) b = poseHold(b, M, mode, a);
    if (!st.rigid && (mode === "stand" || mode === "sit" || mode === "lie" || mode === "sleep")) b = breathe(b, M, (st.breathT ?? t), mode === "lie" || mode === "sleep" ? 32 : 24);
  }
  if (Number.isFinite(st.scale) && Math.abs(st.scale - 1) > 0.01) b = opScale(b, M, st.scale, st.scale);   // grow / shrink about the foot
  // turning: the sprite narrows to edge-on, flips at the middle, widens again (the caller flips by the NEW facing after u >= .5)
  if (st.turnU != null && st.turnU >= 0 && st.turnU < 1) {
    const s = 1 - 0.55 * Math.sin(Math.PI * clamp(st.turnU, 0, 1));
    b = opScale(b, M, s, 1 + 0.04 * (1 - s));
  }
  if (Number.isFinite(st.vis) && st.vis < 1) b = opDither(b, Math.max(0, st.vis));
  if ((st.face ?? 1) < 0) b = flipBitmap(b);
  else if (b.padX == null || b.padTop == null) b = { w: b.w, h: b.h, data: b.data, padX: b.padX || 0, padTop: b.padTop || 0 };
  return { bmp: b, oy, shadowK };
}

// Head point of a posed bitmap (bitmap coordinates): the topmost opaque pixel in the front 40% of the columns (front = +x unless the
// bitmap was flipped for face < 0). Speech bubbles hang off it, so they follow the pose (a lying actor's bubble sits low).
export function headPoint(bmp, face = 1) {
  const { w, h, data } = bmp;
  let x0 = w, x1 = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (data[(y * w + x) * 4 + 3]) { if (x < x0) x0 = x; if (x > x1) x1 = x; }
  if (x1 < 0) return { x: w / 2, y: 0 };
  const cut = face >= 0 ? x0 + 0.6 * (x1 - x0) : x0 + 0.4 * (x1 - x0);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (!data[(y * w + x) * 4 + 3]) continue;
    if (face >= 0 ? x >= cut : x <= cut) return { x, y };
  }
  return { x: w / 2, y: 0 };
}

// exported for tests
export const _ops = { opScale, opColScale, opColShift, opRegion, opRowShift, poseHold, poseGait, airborne, breathe, opRotate, opDither, opLean, poseAction };
