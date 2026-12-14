// Sprite-textured floor / ground / wall checks (scene_floor.js + scene_render.renderAllBands): gating, determinism, the camera
// invariants (a camera step is a pure per-row shift; the texel under a prop's foot keeps its offset from the prop), the half-res level
// near the horizon, the fallback without a sprite and the switch off (byte-identical legacy output).
// Runs in Node with a synthetic rock sprite and the fallback layer colours.
import { compileSceneText } from './scene_compiler.js';
import { computeFrame, seatFarObjects } from './scene_anim.js';
import * as R from './scene_render.js';
import { makeParallax, makeView, itemShift, layerOffset, PARALLAX, VIEW_W, VIEW_H } from './scene_camera.js';
import { buildFloorTex, materialOK, spriteOK, buildTile, floorTexFor } from './scene_floor.js';

let n = 0, fails = 0;
const ok = (c, msg) => { n++; if (!c) { fails++; console.log('FAIL', msg); } };
const W = VIEW_W, H = VIEW_H;
const LAYOUT = { sMin: 0.65, sMax: 1.25, maxClamp: 3, integerClamp: true, hierarchyScaleCoupling: true, smartAlphaContact: true, repulsion: true, animateShimmer: false };
const fnv = (buf, h = 2166136261) => { for (let i = 0; i < buf.length; i++) { h ^= buf[i]; h = Math.imul(h, 16777619); } return h >>> 0; };

// synthetic 16x16 "rock": a shaded ellipse with a dark outline
function rockSprite(rx = 6.6, ry = 6.1) {
  const rgba = new Uint8ClampedArray(16 * 16 * 4);
  for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) {
    const dx = (x - 7.5) / rx, dy = (y - 7.5) / ry, d = dx * dx + dy * dy;
    if (d > 1) continue;
    const i = (y * 16 + x) * 4;
    const edge = d > 0.72;
    const lit = Math.max(0, Math.min(1, 0.6 - 0.4 * dx - 0.4 * dy + ((x * 7 + y * 13) % 5) * 0.04));
    const c = edge ? [28, 26, 30] : [Math.round(90 + 90 * lit), Math.round(86 + 86 * lit), Math.round(92 + 84 * lit)];
    rgba[i] = c[0]; rgba[i + 1] = c[1]; rgba[i + 2] = c[2]; rgba[i + 3] = 255;
  }
  return R.analyzeSpriteAffordances(rgba);
}
const rock = rockSprite();
const stick = (() => { const rgba = new Uint8ClampedArray(1024); for (let y = 2; y < 14; y++) { const i = (y * 16 + 7) * 4; rgba.set([120, 80, 40, 255], i); } return R.analyzeSpriteAffordances(rgba); })();

// ---------------------------------------------------------------- 1. gating
for (const [w, role, want] of [['stone floor', 'floor', true], ['crystal rock', 'ground', true], ['rocky ground', 'ground', true], ['cobblestone road', 'ground', true],
  ['stone wall', 'wall', true], ['white tile wall', 'wall', true], ['sand', 'ground', false], ['snow', 'ground', false], ['grass', 'ground', false], ['wooden floor', 'floor', false],
  ['lava', 'ground', false], ['water', 'ground', false], ['snowy rock', 'ground', true], ['blue sky', 'sky', false], ['mountain', 'far', false]]) {
  ok(materialOK(w, role).ok === want, `gate/material "${w}" (${role}) -> ${want} (${materialOK(w, role).reason})`);
}
ok(spriteOK(rock).ok, `gate/sprite: rock packs (${spriteOK(rock).reason})`);
ok(!spriteOK(stick).ok && !spriteOK(null).ok, 'gate/sprite: a thin stick / no sprite do not');

// ---------------------------------------------------------------- 2. tile: seamless by construction, palette from the band colour
{
  const c0 = [70, 74, 84];
  const t = buildTile(rock, c0, 7);
  ok(t.w % 2 === 0 && t.h % 2 === 0 && t.w2 === t.w / 2 && t.h2 === t.h / 2, `tile: even size ${t.w}x${t.h} + half level`);
  const t2 = buildTile(rock, c0, 7);
  ok(fnv(t.rgb) === fnv(t2.rgb) && fnv(t.rgb2) === fnv(t2.rgb2), 'tile: deterministic');
  ok(fnv(buildTile(rock, c0, 8).rgb) !== fnv(t.rgb), 'tile: the seed changes the packing');
  // the band colour is the tile's anchor: mean lightness near c0's, darker joints present, and a brighter band -> a brighter tile
  const meanOf = (tt) => { let s = 0; for (let i = 0; i < tt.rgb.length; i += 3) s += tt.rgb[i] + tt.rgb[i + 1] + tt.rgb[i + 2]; return s / (tt.rgb.length); };
  const m = meanOf(t), mBright = meanOf(buildTile(rock, [180, 184, 190], 7));
  ok(Math.abs(m - (c0[0] + c0[1] + c0[2]) / 3) < 30, `tile: mean ${m.toFixed(0)} near the band colour`);
  ok(mBright > m + 60, 'tile: follows the band colour (night / dusk / figure-ground shifts apply)');
}

// ---------------------------------------------------------------- scenes
const TEXTS = [
  'setting: tunnel | time: day | weather: clear\nlayer wall: stone wall\nlayer floor: stone floor\nobj man: man [small] ~none\nobj box: wooden crate [small] ~none',
  'setting: crystal mine | time: night | weather: clear\nlayer sky: night sky\nlayer far: mountain ~jagged\nlayer ground: crystal rock\nobj a: astronaut [small] ~none\nobj b: red car [medium] ~none',
];
const sceneOf = async (t, worldW) => {
  const r = await compileSceneText(t, { seed: 1, spec: 'v4' });
  const bands = R.resolveBandGeometry(r.spec.bands);
  const items = seatFarObjects(R.solveSceneLayout(r.spec, bands, { ...LAYOUT, worldW }, 'm-p1'));
  return { r, bands, items };
};
const render = (s, worldW, camX, extra = {}, settings = LAYOUT, items = s.items) => {
  const buf = new Uint8ClampedArray(W * H * 4);
  R.drawSceneBuffer(buf, { resolvedBands: s.bands, sortedObjects: items, frame: computeFrame(items, 0, { W }), weather: 'clear', seed: 1, worldW, camera: { x: camX, y: 0 }, ...extra }, 0, settings);
  return buf;
};
const getSprite = (k) => (/stone|crystal/.test(k) ? rock : null);

for (const [si, text] of TEXTS.entries()) {
  const worldW = 384;
  const s = await sceneOf(text, worldW);
  const lower = s.bands.find((b) => (b.id === 'floor' || b.id === 'ground') && !b.isOverlay);
  ok(lower && lower.declared && lower.words, `scene ${si}: compiled bands carry their layer words (${lower && lower.words})`);
  const plan = buildFloorTex(s.bands, { getSprite });
  ok(plan && floorTexFor(plan, lower), `scene ${si}: the ${lower.id} band is textured`);

  // 3. the switch off and no plan: byte-identical to the legacy renderer
  for (const c of [0, 61.7, 192]) {
    const legacy = fnv(render(s, worldW, c));
    ok(fnv(render(s, worldW, c, { floorTex: plan }, { ...LAYOUT, floorTex: false })) === legacy, `scene ${si}: settings.floorTex = false is the legacy picture (cam ${c})`);
    ok(fnv(render(s, worldW, c, { floorTex: null })) === legacy, `scene ${si}: no plan is the legacy picture (cam ${c})`);
  }
  // 4. fallback: the sprite not in yet -> the plan only counts it as missing and the picture is the legacy one
  const pending = buildFloorTex(s.bands, { getSprite: () => null });
  ok(pending && pending.missing >= 1 && pending.entries.size === 0, `scene ${si}: a pending sprite is counted as missing (${pending && pending.missing})`);
  ok(fnv(render(s, worldW, 40, { floorTex: pending })) === fnv(render(s, worldW, 40)), `scene ${si}: pending plan draws the procedural band`);

  // 5. textured differs from legacy only on the textured bands, and is deterministic
  const a = render(s, worldW, 50, { floorTex: plan }), b = render(s, worldW, 50, { floorTex: buildFloorTex(s.bands, { getSprite }) }), leg = render(s, worldW, 50, {}, LAYOUT, []);
  ok(fnv(a) === fnv(b), `scene ${si}: deterministic (fresh plan, same picture)`);
  const bandsOnly = render(s, worldW, 50, { floorTex: plan }, LAYOUT, []);
  let changed = 0, outside = 0;
  const texRows = new Set();
  for (const bd of s.bands) if (floorTexFor(plan, bd)) for (let y = bd.yTopPx; y < bd.yEndPx; y++) texRows.add(y);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = (y * W + x) * 4; if (bandsOnly[i] !== leg[i] || bandsOnly[i + 1] !== leg[i + 1] || bandsOnly[i + 2] !== leg[i + 2]) { if (texRows.has(y)) changed++; else outside++; } }
  ok(changed > 3000 && outside === 0, `scene ${si}: texture replaces the textured bands only (${changed} px changed, ${outside} outside)`);

  // 6. camera: a camera step is a pure per-row shift of the textured backdrop (props removed), on every textured row
  const par = makeParallax(s.bands, worldW);
  for (const [c1, c2] of [[0, 7.4], [33.3, 34.1], [100, 180], [150, 192]]) {
    const A = render(s, worldW, c1, { floorTex: plan }, LAYOUT, []), B = render(s, worldW, c2, { floorTex: plan }, LAYOUT, []);
    const va = makeView(par, { x: c1 }).rowOff.slice(), vb = makeView(par, { x: c2 }).rowOff.slice();
    let bad = 0, checked = 0;
    for (const bd of s.bands) {
      if (!floorTexFor(plan, bd)) continue;
      const bf = par.bandFactor(bd);
      for (let y = bd.yTopPx; y < bd.yEndPx; y++) {
        const d = bf === 'rows' ? vb[y] - va[y] : layerOffset(c2, bf) - layerOffset(c1, bf);
        for (let x = Math.max(0, -d); x + d < W && x < W; x++) { checked++; const i = (y * W + x + d) * 4, j = (y * W + x) * 4; if (A[i] !== B[j] || A[i + 1] !== B[j + 1] || A[i + 2] !== B[j + 2]) bad++; }
      }
    }
    ok(checked > 3000 && bad === 0, `scene ${si}: cam ${c1} -> ${c2}: textured rows are a pure shift (${bad} of ${checked} differ)`);
  }
  // 7. no sliding: the texels under a prop's foot (its foot row, across its width) keep their offset from the prop for every camera x
  const roots = s.items.filter((it) => !it.isChild && par.isLower(it.band));
  ok(roots.length >= 1, `scene ${si}: has props on the ground plane`);
  for (const it of roots) {
    const yF = Math.min(H - 1, it.yFoot);
    const ref = new Map();   // offset from the prop's left edge -> colour first seen there
    let slid = 0, seen = 0, frames = 0;
    for (const c of [0, 13.2, 47.9, 96, 121.5, 160.4, 192]) {
      const buf = render(s, worldW, c, { floorTex: plan }, LAYOUT, []);   // backdrop only: the pixels the prop stands on
      const x0 = it.xBox - itemShift(it, c);
      if (x0 + it.trimW + 4 < 0 || x0 - 4 >= W) continue;
      frames++;
      for (let dx = -4; dx < it.trimW + 4; dx++) {
        const x = x0 + dx;
        if (x < 0 || x >= W) continue;
        const col = buf[(yF * W + x) * 4] * 65536 + buf[(yF * W + x) * 4 + 1] * 256 + buf[(yF * W + x) * 4 + 2];
        if (!ref.has(dx)) { ref.set(dx, col); continue; }
        seen++; if (ref.get(dx) !== col) slid++;
      }
    }
    ok(frames >= 2 && seen > 20 && slid === 0, `scene ${si}: ${it.id}: the floor under its foot does not slide (${slid} of ${seen} texels moved)`);
  }
  // 8. the horizon rows use the half-res level (no aliasing): their colours come from the averaged tile blended toward c0
  const e = floorTexFor(plan, lower);
  ok(e.rows && e.rows.lvl[0] === 1 && e.rows.lvl[e.rows.lvl.length - 1] === 0 && e.rows.haze[0] > 0 && e.rows.haze[e.rows.haze.length - 1] === 0,
    `scene ${si}: half level + haze at the horizon, full level and no haze at the bottom`);
}

// ---------------------------------------------------------------- 9. cost: one textured frame (bands only) on this machine
{
  const s = await sceneOf(TEXTS[0], 384);
  const plan = buildFloorTex(s.bands, { getSprite });
  const buf = new Uint8ClampedArray(W * H * 4);
  const par = makeParallax(s.bands, 384);
  const view = makeView(par, { x: 70 });
  const N = 300;
  R.renderAllBands(buf, s.bands, 0, false, view, plan);
  let t0 = performance.now();
  for (let k = 0; k < N; k++) R.renderAllBands(buf, s.bands, 0, false, makeView(par, { x: k % 192 }), plan);
  const tex = (performance.now() - t0) / N;
  t0 = performance.now();
  for (let k = 0; k < N; k++) R.renderAllBands(buf, s.bands, 0, false, makeView(par, { x: k % 192 }));
  const legacy = (performance.now() - t0) / N;
  console.log(`  bands pass (wall + floor): textured ${tex.toFixed(3)} ms, procedural ${legacy.toFixed(3)} ms a frame`);
  ok(tex < 4, `cost: textured bands ${tex.toFixed(2)} ms a frame`);
}

console.log(`${n} checks, ${fails} failures`);
if (fails) process.exit(1);
