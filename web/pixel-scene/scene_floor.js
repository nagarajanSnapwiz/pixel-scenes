// scene_floor.js -- sprite-textured ground / floor / wall bands: the layer's own 16x16 material sprite ("stone floor", "crystal rock",
// "cobblestone road") is packed into a seamless tile and drawn on the band, in perspective on the ground plane.
//
// ES module, no DOM, pure functions of (scene, camX). Called by scene_render.renderAllBands when the scene carries a plan
// (scene.floorTex, built by the page with buildFloorTex once the layer sprites are in); without a plan the bands are drawn exactly
// as before (byte-identical).
//
// Tile (once per band + colours, cached on the plan entry)
//   Sprites are single objects on transparency, not seamless textures. The trimmed sprite is packed in a running-bond (brick)
//   arrangement: copies on a stride of (trimW - 1, trimH - 1) so neighbouring outlines share one joint pixel, odd courses shifted
//   by half a stride, each copy jittered by up to 1 px and flipped at random; everything wraps, so the tile is seamless. What the
//   copies leave uncovered (the sprite's rounded corners) is mortar. The sprite's outline pixels become joint colour, so the floor
//   reads as slabs / cobbles / packed crystal with dark joints, not as a wallpaper of outlined icons.
//   Colours: OKLab transfer onto the band. The sprite's mean body colour maps exactly onto the band's main colour c0 (which is the
//   sprite-graded, time / weather tinted, figure-ground separated layer colour) and every texel keeps its offset from it, with the
//   lightness spread normalised (busy sprites calmed; the floor stays calmer than the sprites standing on it, the wall calmer
//   still). Joints / mortar are darker versions of c0. So night, dusk, fog and the figure / ground shift apply to the texture
//   exactly as to the flat band, and the average colour of the band hardly changes when the texture comes in.
//
// Mapping
//   Floor / ground (ground-plane bands, per-scanline parallax f(y) = par.rowF[y]): texel scale s(y) = K f(y) (perspective size
//   proportional to the parallax factor), u = (wx - VX) / s(y) with wx = x + rowOff[y] the row's LAYER column and VX the view's
//   centre (screen-fixed vanishing column), v accumulates 1 / (s(y) * ASPECT) down the rows (ASPECT < 1: the oblique view squashes
//   slabs in depth). u is computed in integer fixed point from wx alone, so a camera step is a pure per-row shift (the same rowOff
//   that moves the props standing on that row): nothing slides, nothing shimmers. Nearest sampling. Rows where a texel is smaller
//   than a pixel (near the horizon) sample a half-res level of the tile (2x2 averages) instead of dropping texels, so the distance
//   does not alias into noise; the top of the plane blends toward the flat band colour (distance haze / falloff).
//   Wall (fixed parallax PARALLAX.horizon, flat): 1 px a texel (about the floor's far-edge scale), darker toward the top.
//
// Gating (materialOK / spriteOK): declared layers only (an invented layer's sprite is of filler words); not liquids (water, lava,
// ...); not soft surfaces whose sprite is a clump on transparency that packs into cobbles (grass -> dark foliage, sand -> dried-mud
// cobbles, snow -> ice floes, carpet; they keep the speckle / grid look) nor wood (the sprite is a crate: chunks, not planks);
// a hard word wins ("snowy rock"); the sprite must have enough opaque pixels and fill enough of its box.
import { makeParallax, layerOffset, VIEW_W, VIEW_H } from "./scene_camera.js";
import { rgbToOklab, oklabToRgb } from "./scene_aesthetics.js";
import { hashString, mulberry32 } from "./scene_horizon.js";

export const TEX_ROLES = Object.freeze(["floor", "ground", "wall"]);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const WORD_RE = /[a-z]+/g;

// ------------------------------------------------------------------------------------------------ gating
// liquids never get a solid tile; soft / fibrous surfaces come out of the sprite model as a clump (a tuft of grass, a sand pile,
// a snowball, a rug) and pack into cobbles, which reads as the wrong material
const LIQUID = new Set(["water", "lava", "magma", "river", "lake", "sea", "ocean", "pond", "puddle", "swamp", "bog", "marsh", "acid", "slime", "oil", "tar"]);
const SOFT = new Set(["wood", "wooden", "plank", "planks", "parquet", "timber", "grass", "grassy", "lawn", "meadow", "sand", "sandy", "dune", "dunes", "beach", "snow", "snowy", "carpet", "rug", "moss", "mossy",
  "mud", "muddy", "dirt", "soil", "earth", "hay", "straw", "leaves", "field", "farmland", "desert"]);
// hard materials win over a soft word ("snowy rock", "sandy cobblestone", "mossy stone floor")
const HARD = new Set(["stone", "stones", "rock", "rocks", "rocky", "cobblestone", "cobblestones", "cobble", "brick", "bricks", "tile", "tiles", "tiled",
  "slab", "slabs", "marble", "granite", "crystal", "crystals", "gem", "gems", "metal", "iron", "steel", "boulder",
  "boulders", "pebble", "pebbles", "gravel", "concrete", "paving", "pavement", "cobbled", "ice", "obsidian", "basalt", "slate", "flagstone"]);
export function materialOK(words, role) {
  if (!TEX_ROLES.includes(role)) return { ok: false, reason: "role" };
  const ws = String(words || "").toLowerCase().match(WORD_RE) || [];
  if (ws.some((w) => LIQUID.has(w))) return { ok: false, reason: "liquid" };
  if (ws.some((w) => HARD.has(w))) return { ok: true, reason: "hard" };
  if (ws.some((w) => SOFT.has(w))) return { ok: false, reason: "soft" };
  return { ok: true, reason: "default" };
}
// enough sprite to pack: opaque pixels and fill of the trim box (a thin stick or a sparse sparkle packs into mostly mortar)
export function spriteOK(sprite) {
  if (!sprite || !sprite.rgba || !(sprite.trimW >= 5) || !(sprite.trimH >= 5)) return { ok: false, reason: "no sprite" };
  let n = 0;
  for (let y = 0; y < sprite.trimH; y++) for (let x = 0; x < sprite.trimW; x++) if (sprite.rgba[((sprite.trimY + y) * 16 + sprite.trimX + x) * 4 + 3] >= 128) n++;
  const fill = n / (sprite.trimW * sprite.trimH);
  if (n < 40) return { ok: false, reason: `only ${n} opaque px`, n, fill };
  if (fill < 0.42) return { ok: false, reason: `fill ${fill.toFixed(2)}`, n, fill };
  return { ok: true, reason: "", n, fill };
}

// ------------------------------------------------------------------------------------------------ plan
// bands: resolved (renderer) bands; getSprite(words) -> analysed sprite | null. -> { entries: Map(band id -> entry), missing, keys }
// (null when no band qualifies: the renderer then has nothing to do). A band whose sprite is not in yet counts as missing: the page
// rebuilds the plan when it arrives (the scene redraws), until then the band keeps its procedural look.
export function buildFloorTex(bands, { getSprite = () => null, wall = true } = {}) {
  const plan = { entries: new Map(), missing: 0, keys: [], skipped: [] };
  for (const b of bands || []) {
    if (!b || b.isOverlay || !TEX_ROLES.includes(b.id) || (b.id === "wall" && !wall)) continue;
    if (!b.declared || !b.words) { plan.skipped.push({ id: b.id, reason: "not declared" }); continue; }
    const m = materialOK(b.words, b.id);
    if (!m.ok) { plan.skipped.push({ id: b.id, words: b.words, reason: m.reason }); continue; }
    const key = String(b.words).trim().toLowerCase();
    plan.keys.push(key);
    const sprite = getSprite(key);
    if (!sprite) { plan.missing++; continue; }
    const s = spriteOK(sprite);
    if (!s.ok) { plan.skipped.push({ id: b.id, words: b.words, reason: s.reason }); continue; }
    plan.entries.set(b.id, { id: b.id, words: key, sprite, seed: hashString(`tex|${key}`), tile: null, tileKey: "", rows: null });
  }
  return plan.entries.size || plan.missing ? plan : null;
}
export function floorTexFor(plan, band) {
  if (!plan || !band || band.isOverlay) return null;
  const e = plan.entries.get(band.id);
  return e && e.words === String(band.words || "").trim().toLowerCase() ? e : null;
}

// ------------------------------------------------------------------------------------------------ tile
const labOf = (c) => rgbToOklab(c);
const rgbOf = (lab) => oklabToRgb(lab);
const CONTRAST = 0.85, CHROMA = 0.8, CHROMA_MAX = 0.045;   // max lightness contrast kept; share / cap of the chroma offsets from the mean colour
const SPREAD = 0.085, WALL_SPREAD = 0.05;   // target OKLab L standard deviation of the body texels (floor / wall: the wall is backdrop)
// joint (outline pixels) / mortar (what the copies leave uncovered): OKLab lightness below the band colour (absolute, so a white tile
// wall gets grey grout, not black lines); the wall's are shallower (backdrop)
const JOINT_DL = { floor: 0.13, wall: 0.08 }, MORTAR_DL = { floor: 0.19, wall: 0.12 };
// -> { w, h, rgb: Uint8Array w*h*3, w2, h2, rgb2: the half-res level }   (w, h even)
export function buildTile(sprite, c0, seed = 1, { spread = SPREAD, wall = false } = {}) {
  const { rgba, trimX, trimY, trimW: sw, trimH: sh } = sprite;
  const at = (x, y) => ((trimY + y) * 16 + trimX + x) * 4;
  const opq = (x, y) => x >= 0 && y >= 0 && x < sw && y < sh && rgba[at(x, y) + 3] >= 128;
  // per sprite pixel: 0 transparent, 1 outline (opaque, touches transparency / the box edge), 2 body
  const kind = new Uint8Array(sw * sh);
  for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
    if (!opq(x, y)) continue;
    kind[y * sw + x] = opq(x - 1, y) && opq(x + 1, y) && opq(x, y - 1) && opq(x, y + 1) ? 2 : 1;
  }
  // colour transfer: the mean body colour (OKLab) -> c0, every texel keeps its offset from it (lightness offsets x contrast, chroma
  // offsets x CHROMA)
  const tgt = labOf(c0), ref = [0, 0, 0];
  let sLL = 0, nb = 0;
  for (let i = 0; i < sw * sh; i++) if (kind[i] === 2) {
    const p = at(i % sw, (i / sw) | 0), l = labOf([rgba[p], rgba[p + 1], rgba[p + 2]]);
    ref[0] += l[0]; ref[1] += l[1]; ref[2] += l[2]; sLL += l[0] * l[0]; nb++;
  }
  if (nb) { ref[0] /= nb; ref[1] /= nb; ref[2] /= nb; } else ref.splice(0, 3, ...tgt);
  // lightness contrast normalised to a target spread (busy sprites are calmed, flat ones keep their own shading), capped at CONTRAST
  const sd = nb ? Math.sqrt(Math.max(0, sLL / nb - ref[0] ** 2)) : 0.1;
  const contrast = clamp(spread / Math.max(1e-3, sd), 0.3, CONTRAST);
  // chroma offsets are capped (CHROMA_MAX): a few saturated accent pixels of the sprite (red cracks in a cobblestone) would otherwise
  // read as a different material (lava) once repeated over the whole plane
  const xfer = (r, g, b) => {
    const l = labOf([r, g, b]);
    let da = (l[1] - ref[1]) * CHROMA, db = (l[2] - ref[2]) * CHROMA;
    const m = Math.hypot(da, db);
    if (m > CHROMA_MAX) { da *= CHROMA_MAX / m; db *= CHROMA_MAX / m; }
    return rgbOf([clamp(tgt[0] + (l[0] - ref[0]) * contrast, 0.03, 0.97), tgt[1] + da, tgt[2] + db]);
  };
  const jd = JOINT_DL[wall ? "wall" : "floor"], md = MORTAR_DL[wall ? "wall" : "floor"];
  const joint = rgbOf([Math.max(0.04, tgt[0] - jd), tgt[1] * 0.85, tgt[2] * 0.85]), mortar = rgbOf([Math.max(0.03, tgt[0] - md), tgt[1] * 0.75, tgt[2] * 0.75]);
  const body = new Array(sw * sh);
  for (let i = 0; i < sw * sh; i++) if (kind[i] === 2) body[i] = xfer(rgba[at(i % sw, (i / sw) | 0)], rgba[at(i % sw, (i / sw) | 0) + 1], rgba[at(i % sw, (i / sw) | 0) + 2]);
  // running bond: C copies a course, R courses (even, so the half-stride offset of odd courses wraps)
  const sx = Math.max(4, sw - 1), sy = Math.max(4, sh - 1);
  const C = 2 * clamp(Math.round(20 / sx), 1, 2), R = 2 * clamp(Math.round(16 / sy), 1, 2);   // even: the half-res level tiles too
  const w = C * sx, h = R * sy;
  const rnd = mulberry32(seed);
  const rgb = new Uint8Array(w * h * 3);
  for (let i = 0; i < w * h; i++) rgb.set(mortar, i * 3);
  for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
    const fx = rnd() < 0.5, fy = rnd() < 0.3;
    const jx = Math.floor(rnd() * 3) - 1, jy = Math.floor(rnd() * 3) - 1;
    const x0 = c * sx + (r & 1 ? sx >> 1 : 0) + jx, y0 = r * sy + jy;
    for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
      const sxp = fx ? sw - 1 - x : x, syp = fy ? sh - 1 - y : y;
      const k = kind[syp * sw + sxp];
      if (!k) continue;
      const tx = (((x0 + x) % w) + w) % w, ty = (((y0 + y) % h) + h) % h;
      rgb.set(k === 2 ? body[syp * sw + sxp] : joint, (ty * w + tx) * 3);
    }
  }
  // half-res level (2x2 box average, w and h are even) for rows where a texel is smaller than a pixel: no aliasing near the horizon
  const w2 = w >> 1, h2 = h >> 1, rgb2 = new Uint8Array(w2 * h2 * 3);
  for (let y = 0; y < h2; y++) for (let x = 0; x < w2; x++) for (let k = 0; k < 3; k++) {
    const a = ((2 * y) * w + 2 * x) * 3 + k, b = ((2 * y + 1) * w + 2 * x) * 3 + k;
    rgb2[(y * w2 + x) * 3 + k] = (rgb[a] + rgb[a + 3] + rgb[b] + rgb[b + 3] + 2) >> 2;
  }
  return { w, h, rgb, w2, h2, rgb2 };
}

function tileFor(entry, band) {
  const key = `${band.c0}|${band.c1}`;
  if (!entry.tile || entry.tileKey !== key) { entry.tile = buildTile(entry.sprite, band.c0, entry.seed, band.id === "wall" ? { spread: WALL_SPREAD, wall: true } : { spread: SPREAD }); entry.tileKey = key; entry.rows = null; }
  return entry.tile;
}

// ------------------------------------------------------------------------------------------------ per-row tables
const FIX = 65536;
export const TEX_K = 1.5;       // texel scale at parallax factor f is TEX_K * f: 1.7 px a texel at the bottom row, ~1.2 where the cast stands
const ASPECT = 0.66;            // depth squash of the ground plane (v advances 1 / (s * ASPECT) per row)
const HAZE_T = 0.45, HAZE_MAX = 0.6;   // the top HAZE_T of the ground plane blends toward the flat band colour (up to HAZE_MAX at the horizon)
// rows of a ground-plane band: per row the texel step (fixed point, in the level's texels), the texel row, the level (0 full, 1 half)
// and the haze weight (0..256)
function groundRows(entry, band, par, tile) {
  if (entry.rows && entry.rows.par === par && entry.rows.y0 === band.yTopPx && entry.rows.y1 === band.yEndPx) return entry.rows;
  const y0 = clamp(band.yTopPx, 0, VIEW_H), y1 = clamp(band.yEndPx, y0, VIEW_H);
  const n = y1 - y0;
  const invS = new Int32Array(n), tv = new Int32Array(n), lvl = new Uint8Array(n), haze = new Uint16Array(n);
  const rnd = mulberry32(entry.seed ^ 0x7e11);
  let v = rnd() * tile.h;
  const span = Math.max(1, VIEW_H - 1 - par.hz);
  for (let i = 0; i < n; i++) {
    const y = y0 + i, s = TEX_K * par.rowF[y];
    const half = s < 1 ? 1 : 0;   // texel smaller than a pixel: sample the half-res level (its texels are 2s >= 1 px)
    lvl[i] = half;
    invS[i] = Math.round(FIX / (half ? 2 * s : s));
    tv[i] = half ? Math.floor(v / 2) % tile.h2 : Math.floor(v) % tile.h;
    v += 1 / (s * ASPECT);
    const t = (y - par.hz) / span;   // 0 at the horizon .. 1 at the bottom
    haze[i] = t >= HAZE_T ? 0 : Math.round(256 * HAZE_MAX * Math.pow(1 - t / HAZE_T, 1.5));
  }
  // u origin: a whole number of tiles to the right, so U stays positive for every layer column (wx >= -VIEW_W). Both levels share
  // the full-res origin (the half level's origin is half of it, which is a whole number of half tiles)
  const u0 = (Math.floor(rnd() * tile.w) + tile.w * Math.ceil((VIEW_W * 2 + par.worldW) * 2 / tile.w + 4)) * 2;
  entry.rows = { par, y0, y1, invS, tv, lvl, haze, u0 };
  return entry.rows;
}

// ------------------------------------------------------------------------------------------------ draw
// One textured band into buf (Uint8ClampedArray RGBA, VIEW_W x VIEW_H). bands: the array the parallax model is built from (the
// same one renderAllBands draws), view: scene_camera.makeView result or null (camera 0, world = view). Returns true when drawn.
export function drawFloorBand(buf, band, entry, bands, view, worldW = VIEW_W) {
  const par = view ? view.par : makeParallax(bands, worldW);
  const tile = tileFor(entry, band);
  const flat = band.c0;
  const y0 = clamp(band.yTopPx, 0, VIEW_H), y1 = clamp(band.yEndPx, y0, VIEW_H);
  if (y1 <= y0) return true;
  if (par.isLower(band)) {
    const R = groundRows(entry, band, par, tile);
    const VX = VIEW_W >> 1;
    for (let y = y0; y < y1; y++) {
      const i = y - R.y0, o = view ? view.rowOff[y] : 0;
      const half = R.lvl[i], TW = half ? tile.w2 : tile.w, src = half ? tile.rgb2 : tile.rgb;
      const inv = R.invS[i], hz = R.haze[i], kz = 256 - hz;
      const hr = flat[0] * hz, hg = flat[1] * hz, hb = flat[2] * hz;
      const trow = R.tv[i] * TW;
      // U: texel column x FIX, an exact integer function of the layer column wx = x + o (u origin u0 is in full-res texels)
      let U = (o - VX) * inv + (half ? R.u0 >> 1 : R.u0) * FIX;
      let p = y * VIEW_W * 4;
      for (let x = 0; x < VIEW_W; x++, U += inv, p += 4) {
        const q = (trow + (Math.floor(U / FIX) % TW)) * 3;
        if (hz) { buf[p] = (src[q] * kz + hr) >> 8; buf[p + 1] = (src[q + 1] * kz + hg) >> 8; buf[p + 2] = (src[q + 2] * kz + hb) >> 8; }
        else { buf[p] = src[q]; buf[p + 1] = src[q + 1]; buf[p + 2] = src[q + 2]; }
        buf[p + 3] = 255;
      }
    }
    return true;
  }
  // wall: fixed factor, flat mapping at 1 px a texel (the scale of the floor's far edge, crisp), darker toward the top
  const f = par.bandFactor(band);
  const o = view && typeof f === "number" ? layerOffset(view.camX, f) : 0;
  const { w: TW, h: TH, rgb } = tile;
  const span = Math.max(1, y1 - y0);
  const ox = entry.seed % TW, oy = (entry.seed >>> 8) % TH;
  for (let y = y0; y < y1; y++) {
    const t = (y - y0) / span, k = Math.round(256 * (0.55 + 0.45 * Math.min(1, t / 0.7)));   // top 55% .. lower 30% full
    const trow = ((y - y0 + oy) % TH) * TW;
    let p = y * VIEW_W * 4;
    for (let x = 0; x < VIEW_W; x++, p += 4) {
      const q = (trow + (((x + o + ox) % TW) + TW) % TW) * 3;
      buf[p] = (rgb[q] * k) >> 8; buf[p + 1] = (rgb[q + 1] * k) >> 8; buf[p + 2] = (rgb[q + 2] * k) >> 8; buf[p + 3] = 255;
    }
  }
  return true;
}
