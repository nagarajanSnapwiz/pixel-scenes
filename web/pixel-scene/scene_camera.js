// scene_camera.js -- world wider than the view, a 2-D camera and per-layer parallax for the pixel-scene renderer.
//
// ES module, zero dependencies (scene_anim.js only), no DOM. Pure functions: the camera is a function of (scene, tick).
//
// Model
//   The view is VIEW_W x VIEW_H (192 x 128) native pixels. A scene has a world width worldW >= VIEW_W; M = worldW - VIEW_W is the
//   camera travel and the camera x lives in [0, M] (camera y is kept in the API for later vertical scenes; the world is one view
//   tall, so it is always 0).
//   Every layer has a parallax factor f. A layer with factor f is VIEW_W + M*f pixels wide (layerWidth) and is drawn shifted left by
//   layerOffset(camX, f) = round(camX * f): all layers line up at both ends of the camera travel, slow layers simply have less
//   to show. Each layer snaps its OWN offset to whole pixels (no sub-pixel shimmer), and everything that belongs to a layer
//   (band rows, sprites standing on it, their reflections / shadows / sparks) uses that same rounded offset, so a sprite never
//   slides against the ground under its feet.
//   Factors:  sky gradient 0.03 (sky objects: sun, moon, birds 0.12) | far silhouette band and `on far` objects 0.3 |
//             wall (indoors) = the floor's horizon factor | lower region (water / ground / floor bands) = one continuous
//             ground plane: a per-scanline factor rising linearly from 0.45 at the horizon row to 1.15 at the bottom row
//             (2.5-D floor shear; a straight line on the floor stays straight, it only changes slope) | optional procedural
//             foreground strip 1.4 | weather particles 1.0.
//   Objects keep the compiler's 0..10 x units: x/10 is a fraction of their layer's width (layer = their foot scanline on the
//   ground plane, or the far / sky layer), so with worldW = VIEW_W everything reduces exactly to the old single-screen layout.
//
//   makeParallax(resolvedBands, worldW)   -> parallax model (cached per bands array + width)
//   layerOffset(camX, f), layerWidth(par, f)
//   cameraAt(scene, t, opts)              -> { x, y, mode }   modes: static | pan | follow
//   itemShift(item, camX)                 -> integer x shift of a solved sprite (its layer's offset)
import { TICKS, resolveAnim, patrolRange, patrolPos } from "./scene_anim.js";

export const VIEW_W = 192;
export const VIEW_H = 128;
export const PARALLAX = Object.freeze({ sky: 0.03, skyObj: 0.12, far: 0.3, horizon: 0.45, near: 1.15, fg: 1.4, weather: 1.0 });
export const DEFAULT_WORLD_MULT = 2;           // default world width = 2 x the view (simple.html; ?world=<mult> overrides)
export const CAMERA_MODES = ["static", "pan", "follow"];
const LOWER_PRIMS = new Set(["ripples", "speckle", "perspective_grid"]);

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export function layerOffset(camX, f) { return Math.round(camX * f); }

// ------------------------------------------------------------------------------------------------ parallax model
const parCache = new WeakMap();
export function makeParallax(resolvedBands, worldW = VIEW_W, P = PARALLAX) {
  const W = Math.max(VIEW_W, Math.round(Number(worldW) || VIEW_W));
  const key = resolvedBands && typeof resolvedBands === "object" ? resolvedBands : null;
  if (key && P === PARALLAX) {
    const m = parCache.get(key);
    if (m && m.has(W)) return m.get(W);
  }
  const bands = Array.isArray(resolvedBands) ? resolvedBands : [];
  const M = W - VIEW_W;
  // horizon row: top of the first ground-plane band (water / ground / floor); without one, the bottom of the top region
  let hz = Infinity;
  for (const b of bands) if (!b.isOverlay && LOWER_PRIMS.has(b.prim)) hz = Math.min(hz, b.yTopPx);
  if (!Number.isFinite(hz)) {
    const top = bands.find((b) => !b.isOverlay);
    hz = top ? top.yEndPx : Math.round(VIEW_H * 0.44);
  }
  hz = clamp(Math.round(hz), 0, VIEW_H - 2);
  const rowF = new Float64Array(VIEW_H);
  for (let y = 0; y < VIEW_H; y++) {
    const t = y <= hz ? 0 : (y - hz) / Math.max(1, VIEW_H - 1 - hz);
    rowF[y] = P.horizon + (P.near - P.horizon) * t;
  }
  const isLower = (b) => !!b && !b.isOverlay && b.prim !== "silhouette" && b.yTopPx >= hz;
  const isWall = (b) => !!b && (b.id === "wall" || b.role === "wall");
  const par = {
    worldW: W, M, hz, rowF, P,
    isLower,
    // factor of a band: a number, or "rows" for the ground plane (per-scanline factor rowF[y])
    bandFactor(b) {
      if (isLower(b)) return "rows";
      if (b && b.prim === "silhouette") return P.far;
      if (isWall(b)) return P.horizon;
      return P.sky;
    },
    rowFactor(y) { return rowF[clamp(Math.round(y), 0, VIEW_H - 1)]; },
    // factor of a root object standing in band b with its foot on row yFoot
    objFactor(b, yFoot) {
      if (isLower(b)) return rowF[clamp(Math.round(yFoot), hz, VIEW_H - 1)];
      if (b && b.prim === "silhouette") return P.far;
      if (isWall(b)) return P.horizon;
      return P.skyObj;
    },
    layerW(f) { return VIEW_W + M * f; },
    genW(f) { return VIEW_W + Math.ceil(M * f - 1e-9); },   // integer width a procedural layer must be generated at
  };
  if (key && P === PARALLAX) {
    let m = parCache.get(key);
    if (!m) parCache.set(key, (m = new Map()));
    m.set(W, par);
  }
  return par;
}
export function layerWidth(par, f) { return par.layerW(f); }

// Integer x shift of a solved sprite (children carry their root's factor). 0 for items solved without a world (index.html).
export function itemShift(item, camX) {
  const f = item && Number.isFinite(item.parallax) ? item.parallax : 0;
  return camX ? layerOffset(camX, f) : 0;
}

// Per-frame view: camera clamped to the travel + the integer offset of every ground-plane row (rowOff) and of the fixed layers.
// rowOff is reused between frames (no per-frame allocation).
export function makeView(par, camera) {
  const camX = clamp(Number(camera && camera.x) || 0, 0, par.M);
  if (!par._rowOff) par._rowOff = new Int32Array(VIEW_H);
  const rowOff = par._rowOff;
  for (let y = 0; y < VIEW_H; y++) rowOff[y] = layerOffset(camX, par.rowF[y]);
  return { par, camX, camY: 0, rowOff };
}

// Hash of every integer layer offset for camera x camX: the picture only changes when this changes (pages redraw on a camera move
// only when some layer actually steps by a pixel).
export function viewKey(par, camX) {
  const P = par.P;
  let h = 17;
  for (const f of [P.sky, P.skyObj, P.far, P.fg, P.weather]) h = (Math.imul(h, 31) + layerOffset(camX, f)) | 0;
  for (let y = 0; y < VIEW_H; y++) h = (Math.imul(h, 31) + layerOffset(camX, par.rowF[y])) | 0;
  return h;
}

// ------------------------------------------------------------------------------------------------ camera controller
// scene: { worldW, items (solved sortedObjects), resolvedBands }   t: tick (may be fractional: the pan is evaluated continuously)
// opts:  { mode: 'static'|'pan'|'follow', x (static position, default centre), target (object id for follow),
//          legSeconds (pan: one sweep), deadzone (follow, screen px each side of centre), omega (follow spring, rad/tick) }
export function cameraAt(scene, t, opts = {}) {
  const par = scene.par || makeParallax(scene.resolvedBands || [], scene.worldW || VIEW_W);
  const M = par.M;
  const mode = CAMERA_MODES.includes(opts.mode) ? opts.mode : (M > 0 ? "pan" : "static");
  if (M <= 0) return { x: 0, y: 0, mode };
  if (mode === "static") return { x: clamp(Number.isFinite(opts.x) ? opts.x : M / 2, 0, M), y: 0, mode };
  if (mode === "pan") {
    // slow ping-pong across the world, cosine ease in / out at both ends (zero velocity at the turn-around)
    const legTicks = Math.max(1, (opts.legSeconds || clamp(M / 9, 10, 45)) * (opts.fps || 8));
    const u = ((t / legTicks) % 2 + 2) % 2;
    const p = u < 1 ? u : 2 - u;
    return { x: M * (1 - Math.cos(Math.PI * p)) / 2, y: 0, mode };
  }
  // follow: deadzone + critically damped spring. Pure in t: the spring is integrated over a fixed window of WARM ticks that starts
  // at rest on the then-desired position; the spring forgets its start state well inside the window (e^-(omega*WARM)).
  const items = scene.items || [];
  const target = items.find((o) => o.id === opts.target) || items.find((o) => !o.isChild && resolveAnim(o) === "patrol") || items.find((o) => !o.isChild);
  if (!target) return { x: M / 2, y: 0, mode };
  const f = Math.max(0.05, Number.isFinite(target.parallax) ? target.parallax : 1);
  const dz = Number.isFinite(opts.deadzone) ? opts.deadzone : 20;
  const w = opts.omega || 0.3;
  const WARM = 96;
  const k1 = Math.floor(t), frac = t - k1;
  const centreAt = (k) => (targetCentreAt(target, items, k) - VIEW_W / 2) / f;   // camera x that centres the target
  const k0 = Math.max(0, k1 - WARM);
  let goal = clamp(centreAt(k0), 0, M), x = goal, v = 0;
  const step = (k) => {
    const c = centreAt(k);
    goal = clamp(goal, c - dz / f, c + dz / f);              // the deadzone drags the goal only when the target leaves it
    goal = clamp(goal, 0, M);
    v += w * w * (goal - x) - 2 * w * v;                       // critically damped (zeta = 1), semi-implicit Euler, dt = 1 tick
    x += v;
  };
  for (let k = k0 + 1; k <= k1; k++) step(k);
  let xOut = x;
  if (frac > 0) { const x0 = x; step(k1 + 1); xOut = x0 + (x - x0) * frac; }
  return { x: clamp(xOut, 0, M), y: 0, mode, target: target.id };
}

// Default follow target: the first walking (patrol) root in listing order (= the planner's importance order), else the first root
// standing on the ground plane, else the first root. specObjects: the compiled spec's objects; items: the solved sprites.
export function resolveCameraTarget(specObjects, items) {
  const byId = new Map((items || []).map((i) => [i.id, i]));
  const roots = (specObjects || []).map((o) => byId.get(String(o.id))).filter((i) => i && !i.isChild);
  const pick = roots.find((i) => resolveAnim(i) === "patrol") || roots.find((i) => i.parallax >= PARALLAX.horizon) || roots[0];
  return pick ? pick.id : null;
}

// Layer-space x of an object's centre at tick k, including its patrol walk (the 1-2 px shear / bob of the operators is ignored).
export function targetCentreAt(item, items, k) {
  let x = item.xBox + item.trimW / 2;
  let it = item;
  while (it) {
    if (resolveAnim(it) === "patrol" && !(it.raw && Array.isArray(it.raw.faces) && it.raw.faces.length)) {
      const { lo, hi, seed } = patrolRange(it, items);
      x += patrolPos(k, seed, lo, hi).dx;
    }
    it = it.isChild ? it.parent : null;
  }
  return x;
}

export { TICKS };
