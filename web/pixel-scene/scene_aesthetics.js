// scene_aesthetics.js -- colour grading for the pixel-scene renderer (computational-aesthetics step 1). Pure functions, no DOM.
//
// 1. Perceptual space   every comparison / adjustment is done in OKLab / OKLCH (Ottosson 2020): equal steps look equally different.
// 2. Stable impression  a layer's sprite colours are a HINT applied to the word/time prior (fallbackLayerColors), never a replacement:
//                       hue may move at most ±HUE_MAX degrees, lightness ±L_MAX, chroma is capped. So the repaint after the layer
//                       sprite arrives is a small nudge, not a jump (the page additionally cross-fades it).
// 3. Plausibility       per-role lightness windows; a grey hint never desaturates a chromatic layer (a cloud icon for "sky").
// 4. Aerial perspective the far layer is pulled toward the sky's horizon colour (lighter, less contrast, bluer by day), water
//                       reflects the sky; adjacent layers keep a minimum lightness step so they read as separate planes.
// 5. Figure / ground    objects must separate from the band they stand on: if the median body lightness of the sprites on a band
//                       is too close to the band, the BAND (never the sprite) is shifted away, by at most FG_MAX, without merging
//                       it into the adjacent layers.
//
//   gradeLayerColors(prior[2], hint[2]|null, role)          -> [hexA, hexB]   (untinted; before time/weather tint)
//   gradePalette(palette[], prior[2])                        -> hex[]          (far-horizon detail colours)
//   harmonizeBands(bands, { time })                          -> bands (colours / shape palettes adjusted in place)
//   separateFigureGround(resolvedBands, items, isLive)       -> number of bands changed (renderer-resolved bands, c0 / c1 in place)
//   sceneColorStats(...)                                     -> metrics used by the before/after grid

export const HUE_MAX = 30, L_MAX = 0.12, HINT_W = 0.5;
export const SEP_MIN = 0.07;             // adjacent band mean-lightness step (OKLab L, 0..1)
export const FG_MIN = 0.09, FG_MAX = 0.08;   // sprites carry dark outlines, so the body/ground gap only needs a modest floor
const AERIAL_FAR = 0.35, AERIAL_FAR_PAL = 0.25, WATER_SKY = 0.25;
// plausible OKLab lightness of a layer BEFORE the time-of-day tint (night / dusk darken afterwards)
const L_RANGE = { sky: [0.55, 0.96], far: [0.32, 0.86], water: [0.38, 0.82], ground: [0.36, 0.88], wall: [0.32, 0.86], floor: [0.3, 0.78] };

// ------------------------------------------------------------------------------------------------ colour space
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const toLin = (c) => { c /= 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
const toSrgb = (c) => clamp(Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055)), 0, 255);
export function hexToRgb(hex) { const n = parseInt(String(hex).replace('#', '').slice(0, 6), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
export function rgbToHex([r, g, b]) { return '#' + [r, g, b].map((v) => clamp(Math.round(v), 0, 255).toString(16).padStart(2, '0')).join(''); }
export function rgbToOklab([r, g, b]) {
  const R = toLin(r), G = toLin(g), B = toLin(b);
  const l = Math.cbrt(0.4122214708 * R + 0.5363325363 * G + 0.0514459929 * B);
  const m = Math.cbrt(0.2119034982 * R + 0.6806995451 * G + 0.1073969566 * B);
  const s = Math.cbrt(0.0883024619 * R + 0.2817188376 * G + 0.6299787005 * B);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}
export function oklabToRgb([L, a, b]) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3, m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3, s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [toSrgb(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s), toSrgb(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s), toSrgb(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s)];
}
const toLch = ([L, a, b]) => [L, Math.hypot(a, b), (Math.atan2(b, a) * 180) / Math.PI];
const fromLch = ([L, C, h]) => [L, C * Math.cos((h * Math.PI) / 180), C * Math.sin((h * Math.PI) / 180)];
const hexLch = (hex) => toLch(rgbToOklab(hexToRgb(hex)));
const lchHex = (lch) => rgbToHex(oklabToRgb(fromLch(lch)));
const hueDiff = (a, b) => ((a - b + 540) % 360) - 180;
export const lightness = (hexOrRgb) => rgbToOklab(Array.isArray(hexOrRgb) ? hexOrRgb : hexToRgb(hexOrRgb))[0];
export function mixOklab(hexA, hexB, t) {
  const a = rgbToOklab(hexToRgb(hexA)), b = rgbToOklab(hexToRgb(hexB));
  return rgbToHex(oklabToRgb(a.map((v, i) => v + (b[i] - v) * t)));
}
export function deltaE(hexA, hexB) { const a = rgbToOklab(hexToRgb(hexA)), b = rgbToOklab(hexToRgb(hexB)); return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]); }
function shiftL(hex, dL) { const [L, a, b] = rgbToOklab(hexToRgb(hex)); return rgbToHex(oklabToRgb([clamp(L + dL, 0.02, 0.98), a, b])); }

// ------------------------------------------------------------------------------------------------ 2 + 3: hint applied to the prior
// How much the layer sprite may move the prior depends on how much evidence it carries: a layer the plan DECLARED ("wet sand",
// "sunset sky") gets a sprite of exactly those words, so its hue is trusted; a layer the compiler INVENTED ("city ground") gets a
// sprite of filler words, so it may only nudge the prior. Plausibility limits apply to both: lightness window per role, chroma cap
// per role (backgrounds stay calmer than the sprites in front of them), and a grey hint never desaturates a chromatic prior.
// A declared ground / floor / wall / far layer whose sprite is near-grey throughout (stone floor, concrete, asphalt, snow) is a grey
// MATERIAL: hue and chroma follow the sprite fully. Otherwise the role prior's hue survives as a tint the sprite never showed (every
// floor prior is brown wood: "stone floor" came out brown with a purple grid, its 2nd colour just over the grey cut moving hue halfway).
const TRUST = { declared: { w: 0.85, hue: 180 }, implicit: { w: 0.35, hue: HUE_MAX }, neutral: { w: 1, hue: 180 } };
const NEUTRAL_C = 0.04, NEUTRAL_ROLES = new Set(['ground', 'floor', 'wall', 'far']);
const C_MAX = { sky: 0.16, far: 0.11, water: 0.13, ground: 0.13, wall: 0.1, floor: 0.11 };
function constrain(P, H, role, trust = TRUST.implicit) {
  const [pL, pC, ph] = P, [hL, hC, hh] = H;
  const { w } = trust;
  // a grey hint (cloud icon for "sky") must not wash out a sky / water prior; grey ground, floor, wall (snow, asphalt, concrete) is fine
  const pChromatic = pC > 0.04, hGrey = hC < 0.025, greyGuard = hGrey && pChromatic && (role === 'sky' || role === 'water');
  const h = !hGrey || trust === TRUST.neutral ? ph + clamp(hueDiff(hh, ph), -trust.hue, trust.hue) * w : ph;
  const C = clamp(greyGuard ? pC * 0.85 : pC + (hC - pC) * w, 0, C_MAX[role] || 0.13);
  const [lo, hi] = L_RANGE[role] || [0.05, 0.95];
  const lMax = L_MAX * (trust === TRUST.implicit ? 1 : 2);
  const L = clamp(pL + clamp((hL - pL) * w, -lMax, lMax), lo, hi);
  return [L, C, h];
}

/** prior: [hexA, hexB] from fallbackLayerColors (words + role, untinted). hint: sprite-dominant [hexA, hexB] or null.
 *  o.declared: the layer was named by the plan (sprite hue trusted) rather than invented by the compiler (prior-led). */
export function gradeLayerColors(prior, hint, role, o = {}) {
  let trust = o.declared ? TRUST.declared : TRUST.implicit;
  if (!hint || hint.length < 2) return prior.map((c) => { const p = hexLch(c); return lchHex(constrain(p, p, role, trust)); });
  const P = prior.map(hexLch).sort((x, y) => x[0] - y[0]);
  // pair by lightness rank, but keep the HINT's order: colour 0 is the band's main fill (the sprite's most frequent colour)
  const H = hint.map(hexLch);
  if (o.declared && NEUTRAL_ROLES.has(role) && H.every((x) => x[1] < NEUTRAL_C)) trust = TRUST.neutral;
  const rank = H.map((h, i) => i).sort((a, b) => H[a][0] - H[b][0]);
  const out = new Array(H.length);
  rank.forEach((hi, r) => { out[hi] = lchHex(constrain(P[r], H[hi], role, trust)); });
  return out;
}
/** Horizon detail colours from the far layer's sprite, held near the far prior (nearest prior colour by lightness). */
export function gradePalette(palette, prior) {
  const P = prior.map(hexLch);
  return (palette || []).map((hex) => {
    const H = hexLch(hex);
    const p = P.reduce((best, q) => (Math.abs(q[0] - H[0]) < Math.abs(best[0] - H[0]) ? q : best), P[0]);
    return lchHex(constrain(p, H, 'far', TRUST.declared));
  });
}

// ------------------------------------------------------------------------------------------------ 4: aerial perspective + separation
const meanL = (cols) => cols.reduce((s, c) => s + lightness(c), 0) / cols.length;
/** bands: compiler bands in stack order ({ id, prim, colors:[hex,hex], shape?, isOverlay? }), already time/weather tinted. */
export function harmonizeBands(bands, { time = 'day' } = {}) {
  const sky = bands.find((b) => b.id === 'sky');
  if (sky) {
    const horizon = sky.colors.slice().sort((a, b) => lightness(b) - lightness(a))[0];   // lighter end of the sky gradient
    const far = bands.find((b) => b.id === 'far');
    if (far) {
      far.colors = far.colors.map((c) => mixOklab(c, horizon, AERIAL_FAR));
      if (far.shape && Array.isArray(far.shape.palette)) far.shape.palette = far.shape.palette.map((c) => mixOklab(c, horizon, AERIAL_FAR_PAL));
    }
    const water = bands.find((b) => b.id === 'water');
    if (water) water.colors = water.colors.map((c, i) => mixOklab(c, sky.colors[i] || horizon, WATER_SKY));
  }
  // adjacent solid bands keep a minimum mean-lightness step; the lower band moves (it carries less of the scene's mood)
  const solid = bands.filter((b) => !b.isOverlay);
  for (let i = 1; i < solid.length; i++) {
    const up = solid[i - 1], lo = solid[i];
    const d = meanL(lo.colors) - meanL(up.colors);
    if (Math.abs(d) >= SEP_MIN) continue;
    const dir = d !== 0 ? Math.sign(d) : time === 'night' ? 1 : -1;
    const need = dir * SEP_MIN - d;
    lo.colors = lo.colors.map((c) => shiftL(c, need));
    if (lo.shape && Array.isArray(lo.shape.palette)) lo.shape.palette = lo.shape.palette.map((c) => shiftL(c, need));
  }
  return bands;
}

// ------------------------------------------------------------------------------------------------ 5: figure / ground
/** Median OKLab lightness of a 16x16 sprite's body (opaque pixels, outline-dark pixels skipped when possible). */
export function spriteBodyL(rgba) {
  const Ls = [];
  for (let i = 0; i + 3 < rgba.length; i += 4) if (rgba[i + 3] >= 128) Ls.push(rgbToOklab([rgba[i], rgba[i + 1], rgba[i + 2]])[0]);
  if (!Ls.length) return null;
  const body = Ls.filter((L) => L > 0.25);
  const xs = (body.length >= 6 ? body : Ls).sort((a, b) => a - b);
  return xs[Math.floor(xs.length / 2)];
}
const rgbL = (c) => rgbToOklab(c)[0];
/** resolvedBands: renderer bands ({ c0, c1 } rgb arrays). items: solved sprites ({ band, isChild, sprite:{ rgba } }).
 *  isLive(item) -> true once the item's real sprite is in (placeholders are ignored). Shifts c0 / c1 / colors in place.
 *  The shift is the smallest one (either direction) that separates the band from its sprites by FG_MIN while keeping SEP_MIN to
 *  the adjacent layers; if nothing satisfies both, the one with the best worst-case gap is used. */
export function separateFigureGround(resolvedBands, items, isLive = () => true) {
  let changed = 0;
  const solid = resolvedBands.filter((b) => !b.isOverlay);
  const bandL = (b) => (rgbL(b.c0) + rgbL(b.c1)) / 2;
  for (const band of solid) {
    if (band.id === 'sky' || band.prim === 'gradient') continue;
    const Ls = [];
    for (const it of items) {
      if (it.isChild || !it.sprite || !it.sprite.rgba || !isLive(it)) continue;
      if (it.band !== band && it.bandIndex !== band.index) continue;
      const L = spriteBodyL(it.sprite.rgba); if (L != null) Ls.push(L);
    }
    if (!Ls.length) continue;
    Ls.sort((a, b) => a - b);
    const objL = Ls[Math.floor(Ls.length / 2)], L0 = bandL(band);
    if (Math.abs(L0 - objL) >= FG_MIN) continue;
    const i = solid.indexOf(band), nbL = [solid[i - 1], solid[i + 1]].filter(Boolean).map(bandL);
    const score = (sh) => { const L = L0 + sh; return Math.min(Math.abs(L - objL) / FG_MIN, ...nbL.map((n) => Math.abs(L - n) / SEP_MIN), L > 0.1 && L < 0.95 ? 9 : 0); };
    let best = 0, bestScore = score(0);
    for (let k = 1; k <= 28; k++) for (const sh of [k * 0.005, -k * 0.005]) {
      if (Math.abs(sh) > FG_MAX) continue;
      const sc = score(sh);
      if (sc >= 1 && bestScore < 1) { best = sh; bestScore = sc; }               // first (smallest) shift that satisfies everything
      else if (bestScore < 1 && sc > bestScore + 1e-9) { best = sh; bestScore = sc; }
    }
    if (!best) continue;
    const mv = (c) => oklabToRgb((([L, a, b]) => [clamp(L + best, 0.02, 0.98), a, b])(rgbToOklab(c)));
    band.c0 = mv(band.c0); band.c1 = mv(band.c1);
    if (Array.isArray(band.colors)) band.colors = [rgbToHex(band.c0), rgbToHex(band.c1)];
    band.fgShift = best;
    changed++;
  }
  return changed;
}

// ------------------------------------------------------------------------------------------------ metrics (before / after grid)
/** { minFG: smallest |band L - sprite body L| over root objects, minSep: smallest adjacent band step, jump: max ΔE (OKLab)
 *  between the first-paint band colours and the final ones }. */
export function sceneColorStats(resolvedBands, items, firstPaintBands = null) {
  let minFG = Infinity;
  for (const it of items) {
    if (it.isChild || !it.sprite || !it.sprite.rgba) continue;
    const band = resolvedBands.find((b) => b === it.band || b.index === it.bandIndex);
    if (!band) continue;
    const L = spriteBodyL(it.sprite.rgba); if (L == null) continue;
    minFG = Math.min(minFG, Math.abs((rgbL(band.c0) + rgbL(band.c1)) / 2 - L));
  }
  const solid = resolvedBands.filter((b) => !b.isOverlay);
  let minSep = Infinity;
  for (let i = 1; i < solid.length; i++) minSep = Math.min(minSep, Math.abs((rgbL(solid[i].c0) + rgbL(solid[i].c1)) / 2 - (rgbL(solid[i - 1].c0) + rgbL(solid[i - 1].c1)) / 2));
  let jump = 0;
  if (firstPaintBands) for (const b of resolvedBands) {
    const f = firstPaintBands.find((x) => x.id === b.id);
    if (f) jump = Math.max(jump, deltaE(rgbToHex(f.c0), rgbToHex(b.c0)), deltaE(rgbToHex(f.c1), rgbToHex(b.c1)));
  }
  return { minFG: Number.isFinite(minFG) ? minFG : null, minSep: Number.isFinite(minSep) ? minSep : null, jump };
}
