// Camera + parallax checks (scene_camera.js and the world-aware renderer): legacy byte-identity, integer / depth-monotonic layer offsets,
// sprite-ground lockstep, seamless world-space sampling, the camera controller (static / pan / follow) and drag under a camera offset.
// Runs in Node against the built-in fallback sprites and fallback layer colours.
import { compileSceneText } from './scene_compiler.js';
import { computeFrame, seatFarObjects } from './scene_anim.js';
import * as R from './scene_render.js';
import { makeParallax, makeView, layerOffset, itemShift, cameraAt, resolveCameraTarget, viewKey, PARALLAX, VIEW_W, VIEW_H } from './scene_camera.js';

let n = 0, fails = 0;
const ok = (c, msg) => { n++; if (!c) { fails++; console.log('FAIL', msg); } };
const LAYOUT = { sMin: 0.65, sMax: 1.25, maxClamp: 3, integerClamp: true, hierarchyScaleCoupling: true, smartAlphaContact: true, repulsion: true, animateShimmer: true };
const W = VIEW_W, H = VIEW_H;
const fnv = (buf, h = 2166136261) => { for (let i = 0; i < buf.length; i++) { h ^= buf[i]; h = Math.imul(h, 16777619); } return h >>> 0; };

const TEXTS = [
  'setting: meadow | time: night | weather: snow\nlayer sky: night sky\nlayer far: snowy mountain ~jagged\nlayer ground: snowy meadow\nobj fox: orange cat [small] ~patrol\nobj tree: pine tree [medium] ~sway\nobj fire: campfire [small] ~flicker\nrel fox near tree',
  'setting: lake | time: day | weather: clear\nlayer sky: blue sky\nlayer far: mountain ~rolling\nlayer water: lake\nobj boat: white sailboat [medium] ~bob\nobj ship: side-view wooden ship [large] ~bob\nobj cat: orange cat [tiny] ~breathe\nrel boat on water\nrel ship on water\nrel cat on ship',
  'setting: desert | time: dusk | weather: rain\nlayer sky: sky\nlayer far: city building ~blocky\nlayer ground: sand\nobj camel: camel x2 [medium] ~patrol\nobj castle: castle [huge] ~none\nrel castle on far',
  'setting: room | time: day\nlayer wall: wall\nlayer floor: wooden floor\nobj sofa: red sofa [medium] ~none\nobj cat: orange cat [tiny] ~breathe\nobj lamp: floor lamp [small] ~flicker\nrel cat on sofa',
  'layer sky: sky\nlayer far: hills\nlayer ground: grass\nobj k: side-view knight with sword [small]\nobj d: red dragon [large]\nrel k faces d',
];
// hashes of 14 frames (ticks 0..13) per scene, recorded with the renderer BEFORE the camera existed (git f985ef8). Scene 0 was
// re-recorded when native sprite facing became per sprite (scene_anim spriteFacing): its patrolling built-in orange cat faces -x,
// so it now walks head first (was 723b0e3c; identical to it with the cat's facing forced to +x).
const LEGACY = ['f45e107c', '30ed02ca', 'abeeac8b', 'dfd89c78', '55169ae9', '890c901d', 'e5e5b4bd'];

async function scenes() {
  const out = [];
  for (const [i, t] of TEXTS.entries()) out.push(await compileSceneText(t, { seed: 1 + i, spec: 'v4' }));
  const sh = { mode: 'sprite', profile: [0.2, 0.5, 0.9, 0.7, 0.3, 0.6, 0.8, 0.4], rows: 16, palette: ['#335577', '#8899aa', '#223344'], seed: 9 };
  for (const [j, far] of [{ id: 'far', prim: 'silhouette', y_end: 4.4, colors: ['#334455', '#667788'], shape: sh }, { id: 'far', prim: 'silhouette', y_end: 4.4, colors: ['#443355', '#776688'] }].entries()) {
    out.push({ meta: { time: 'day', weather: 'clear' }, spec: { bands: [{ id: 'sky', prim: 'gradient', y_end: 4.4, colors: ['#204060', '#a0c0e0'] }, far, { id: 'ground', prim: 'speckle', y_end: 10, colors: ['#3a6a2a', '#5a8a3a'], sink: 1 }],
      objects: [{ id: 'a', prompt: 'pine tree', band: 'ground', x: 2 + j, d: 6, size: 3, anim: 'sway' }, { id: 'b', prompt: 'red car', band: 'ground', x: 7, d: 8, size: 3, anim: 'none' }, { id: 'c', prompt: 'castle', band: 'far', x: 5, d: 0.6, size: 4, yFoot: 57 }] } });
  }
  return out;
}
function solve(r, worldW) {
  const bands = R.resolveBandGeometry(r.spec.bands);
  const items = seatFarObjects(R.solveSceneLayout(r.spec, bands, { ...LAYOUT, worldW }, 'm-p1'));
  return { bands, items };
}
function render(r, s, k, extra = {}, settings = LAYOUT) {
  const buf = new Uint8ClampedArray(W * H * 4);
  R.drawSceneBuffer(buf, { resolvedBands: s.bands, sortedObjects: s.items, frame: computeFrame(s.items, k, { time: r.meta.time || 'day', W }), weather: r.meta.weather || 'clear', seed: 1, ...extra }, k, settings);
  return buf;
}

const all = await scenes();

// ---------------------------------------------------------------- 1. worldW = view, camera 0: byte-identical to the legacy renderer
all.forEach((r, i) => {
  for (const [label, worldW, extra] of [['default call', undefined, {}], ['worldW 192 + camera 0', 192, { worldW: 192, camera: { x: 0, y: 0 } }], ['camera beyond a zero travel', 192, { worldW: 192, camera: { x: 37.6, y: 0 } }]]) {
    const s = solve(r, worldW);
    let h = 2166136261;
    for (let k = 0; k < 14; k++) h = fnv(render(r, s, k, extra), h);
    ok(h.toString(16) === LEGACY[i], `legacy/${i}: ${label} reproduces the legacy buffers (${h.toString(16)} vs ${LEGACY[i]})`);
  }
});

// ---------------------------------------------------------------- 2. layer offsets: integers, monotonic in depth (far -> near)
for (const r of all) {
  const bands = R.resolveBandGeometry(r.spec.bands);
  for (const worldW of [288, 384, 576]) {
    const par = makeParallax(bands, worldW);
    ok(par.M === worldW - W, `parallax/travel ${worldW}`);
    for (let c = 0; c <= par.M; c += 0.37) {
      const v = makeView(par, { x: c });
      const seq = [layerOffset(c, PARALLAX.sky), layerOffset(c, PARALLAX.far), ...Array.from(v.rowOff.slice(par.hz)), layerOffset(c, PARALLAX.fg)];
      let mono = true, ints = true;
      for (let i = 0; i < seq.length; i++) { if (!Number.isInteger(seq[i])) ints = false; if (i && seq[i] < seq[i - 1]) mono = false; }
      if (!ints || !mono) { ok(false, `offsets integer (${ints}) and monotonic (${mono}) at cam ${c.toFixed(2)}, world ${worldW}: ${seq.join(',')}`); break; }
    }
    ok(par.rowF[par.hz] > PARALLAX.far && par.rowF[H - 1] >= 1 && PARALLAX.fg > par.rowF[H - 1], `factors ordered sky < far < horizon row < bottom row (${par.rowF[H - 1].toFixed(2)}) >= 1 < fg`);
    ok(makeView(par, { x: -50 }).camX === 0 && makeView(par, { x: 1e6 }).camX === par.M, 'camera clamped to the travel');
  }
}

// ---------------------------------------------------------------- 3. world layout + sprite / ground lockstep
for (const r of all) {
  for (const worldW of [384, 480]) {
    const s = solve(r, worldW);
    const par = makeParallax(s.bands, worldW);
    for (const it of s.items) {
      ok(Number.isFinite(it.parallax) && it.layerW >= W, `world/${it.id}: has a layer factor and width`);
      if (!it.isChild) ok(it.xBox >= 0 && it.xBox + it.trimW <= Math.ceil(it.layerW), `world/${it.id}: inside its layer (${it.xBox}+${it.trimW} <= ${it.layerW.toFixed(0)})`);
      if (it.isChild) { let p = it; while (p.isChild) p = p.parent; ok(it.parallax === p.parallax, `world/${it.id}: child moves with its root`); }
      if (!it.isChild && par.isLower(it.band)) ok(it.parallax === par.rowFactor(it.yFoot), `world/${it.id}: factor of its foot scanline`);
      if (!it.isChild && it.band.prim === 'silhouette') ok(it.parallax === PARALLAX.far, `world/${it.id}: far object uses the far factor`);
    }
    for (let c = 0; c <= par.M; c += 5.3) {
      const v = makeView(par, { x: c });
      for (const it of s.items) {
        if (it.isChild || !par.isLower(it.band)) continue;
        const row = Math.max(par.hz, Math.min(H - 1, it.yFoot));
        if (itemShift(it, v.camX) !== v.rowOff[row]) { ok(false, `lockstep/${it.id}: sprite shift ${itemShift(it, v.camX)} != ground row ${row} offset ${v.rowOff[row]} at cam ${c}`); break; }
      }
    }
    // patrol stays inside its layer
    for (let k = 0; k < 120; k += 3) {
      const fr = computeFrame(s.items, k, { W });
      for (const it of s.items) if (!it.isChild) { const e = fr.get(it.id); if (it.xBox + e.ox < 0 || it.xBox + e.ox + it.trimW > Math.ceil(it.layerW)) { ok(false, `patrol/${it.id} leaves its layer at k=${k}`); break; } }
    }
  }
}

// ---------------------------------------------------------------- 4. seamless: every band samples in layer space (a camera step = a pure shift per row)
{
  const quiet = { ...LAYOUT, animateShimmer: false };
  for (const r of all) {
    // backdrop without the far overlay (it is painted over the sky rows; it is checked on its own below) and without objects
    const noObj = { ...r, meta: { ...r.meta, weather: 'clear' }, spec: { ...r.spec, bands: r.spec.bands.filter((x) => x.prim !== 'silhouette'), objects: [] } };
    const s = solve(noObj, 480);
    const par = makeParallax(s.bands, 480);
    const sFull = solve(r, 480);
    for (const [c1, c2] of [[0, 7.4], [33.3, 34.1], [100, 180], [250, 288]]) {
      const a = render(noObj, s, 3, { worldW: 480, camera: { x: c1 } }, quiet), b = render(noObj, s, 3, { worldW: 480, camera: { x: c2 } }, quiet);
      const va = Int32Array.from(makeView(par, { x: c1 }).rowOff), vb = Int32Array.from(makeView(par, { x: c2 }).rowOff);
      let bad = 0, checked = 0;
      for (const band of s.bands) {
        const bf = par.bandFactor(band);
        for (let y = Math.max(0, band.yTopPx); y < Math.min(H, band.yEndPx); y++) {
          if (band.isOverlay) continue;   // the far overlay shares rows with the sky: checked below
          const d = bf === 'rows' ? vb[y] - va[y] : layerOffset(c2, bf) - layerOffset(c1, bf);
          for (let x = 0; x + d < W; x++) { if (x + d < 0) continue; checked++; const i = (y * W + x + d) * 4, j = (y * W + x) * 4; if (a[i] !== b[j] || a[i + 1] !== b[j + 1] || a[i + 2] !== b[j + 2]) bad++; }
        }
      }
      ok(checked > 1000 && bad === 0, `seamless: cam ${c1} -> ${c2}: ${bad} of ${checked} ground/sky pixels differ from the shifted picture`);
    }
    // the far silhouette band alone (no sky drawn over it)
    const far = sFull.bands.filter((b) => b.prim === 'silhouette');
    if (far.length) {
      const one = (c) => { const buf = new Uint8ClampedArray(W * H * 4); R.renderAllBands(buf, far, 0, false, makeView(par, { x: c })); return buf; };
      const a = one(10), b = one(200), d = layerOffset(200, PARALLAX.far) - layerOffset(10, PARALLAX.far);
      let bad = 0;
      for (let y = 0; y < H; y++) for (let x = 0; x + d < W; x++) { const i = (y * W + x + d) * 4, j = (y * W + x) * 4; if (a[i] !== b[j] || a[i + 3] !== b[j + 3]) bad++; }
      ok(bad === 0, `seamless/far (${far[0].shape ? far[0].shape.mode + ':' + (far[0].shape.kind || '') : 'noise'}): ${bad} pixels differ`);
      const right = one(par.M);   // the far layer is generated wide enough for the whole travel: no blank columns at the far end
      let blankCols = 0;
      for (let x = 0; x < W; x++) { let any = false; for (let y = 0; y < H; y++) if (right[(y * W + x) * 4 + 3]) { any = true; break; } if (!any) blankCols++; }
      ok(blankCols === 0, `far layer covers the view at the end of the travel (${blankCols} blank columns)`);
    }
  }
}

// ---------------------------------------------------------------- 5. camera controller
{
  const r = await compileSceneText('layer sky: sky\nlayer far: hills ~rolling\nlayer ground: grass\nobj fox: orange cat [small] ~patrol\nobj tree: pine tree [medium] ~sway\nobj rock: castle [large] ~none\nrel rock on far', { seed: 3, spec: 'v4' });
  for (const worldW of [384, 576]) {
    const s = solve(r, worldW);
    const scene = { worldW, resolvedBands: s.bands, items: s.items };
    const M = worldW - W;
    // static
    ok(cameraAt(scene, 5, { mode: 'static' }).x === M / 2 && cameraAt(scene, 5, { mode: 'static', x: 1e9 }).x === M, 'static: centre by default, clamped');
    ok(cameraAt({ ...scene, worldW: 192 }, 50, { mode: 'pan' }).x === 0, 'no travel: camera stays at 0');
    // pan: eased ping-pong over [0, M], continuous, slow at the turn-arounds
    let maxStep = 0, lo = Infinity, hi = -Infinity, prev = cameraAt(scene, 0, { mode: 'pan' }).x;
    ok(prev === 0, 'pan starts at the left end');
    for (let t = 0.25; t < 1200; t += 0.25) {
      const x = cameraAt(scene, t, { mode: 'pan' }).x;
      maxStep = Math.max(maxStep, Math.abs(x - prev)); lo = Math.min(lo, x); hi = Math.max(hi, x); prev = x;
    }
    ok(lo >= 0 && Math.abs(hi - M) < 1e-6, `pan covers [0, ${M}] (${lo.toFixed(2)}..${hi.toFixed(2)})`);
    ok(maxStep * 4 <= 2.5, `pan is slow: <= 2.5 px per tick (${(maxStep * 4).toFixed(2)})`);
    const nearEnd = Math.abs(cameraAt(scene, 0.25, { mode: 'pan' }).x - cameraAt(scene, 0, { mode: 'pan' }).x);
    ok(nearEnd < maxStep / 20, 'pan eases in at the end (no jump in velocity)');
    // follow: the target never leaves the view; pure function of t
    const id = resolveCameraTarget(r.spec.objects, s.items);
    ok(id === 'fox', `follow target = the walking object (${id})`);
    const fox = s.items.find((i) => i.id === 'fox');
    let inside = true, worst = Infinity;
    for (let k = 0; k < 400; k++) {
      const c = cameraAt(scene, k, { mode: 'follow', target: id }).x;
      const e = computeFrame(s.items, k, { W }).get('fox');
      const x0 = fox.xBox + e.ox - itemShift(fox, c);
      worst = Math.min(worst, x0, W - (x0 + fox.trimW));
      if (x0 < 0 || x0 + fox.trimW > W) { inside = false; ok(false, `follow: fox at ${x0} leaves the view at k=${k} (cam ${c.toFixed(1)})`); break; }
    }
    ok(inside, `follow keeps the target inside the view (closest edge margin ${worst}px)`);
    ok(cameraAt(scene, 237, { mode: 'follow', target: id }).x === cameraAt(scene, 237, { mode: 'follow', target: id }).x, 'follow is deterministic');
    const a = cameraAt(scene, 300, { mode: 'follow', target: id }).x, b = cameraAt(scene, 300.5, { mode: 'follow', target: id }).x, c2 = cameraAt(scene, 301, { mode: 'follow', target: id }).x;
    ok(Math.min(a, c2) - 1e-9 <= b && b <= Math.max(a, c2) + 1e-9, 'follow interpolates between ticks');
    // a target placed at the far right of the world pulls the camera there
    const far = { ...s.items.find((i) => i.id === 'tree') };
    const target = { ...far, id: 'probe', xBox: Math.round(far.layerW - far.trimW - 4), raw: { anim: 'none' } };
    const cx = cameraAt({ ...scene, items: [...s.items, target] }, 200, { mode: 'follow', target: 'probe' }).x;
    ok(Math.abs(cx - M) < 1, `follow reaches the world edge (${cx.toFixed(1)} vs ${M})`);
    // viewKey changes exactly when some layer steps
    const par = makeParallax(s.bands, worldW);
    ok(viewKey(par, 10) === viewKey(par, 10) && viewKey(par, 10) !== viewKey(par, 12), 'viewKey');
  }
}

// ---------------------------------------------------------------- 6. drag editing under a camera offset: drop where the pointer is
{
  const r = all[0];
  const worldW = 384;
  const s = solve(r, worldW);
  for (const camX of [0, 57.3, 150, 192]) {
    for (const it of s.items.filter((i) => !i.isChild)) {
      const sx = it.xBox - itemShift(it, camX) + it.trimW / 2;   // where it is drawn
      const spec = JSON.parse(JSON.stringify(r.spec));
      const raw = spec.objects.find((o) => o.id === it.id);
      const hit = R.hitTestSprite(s.items, sx, it.yFoot - 1, camX);
      ok(hit && (hit.id === it.id || hit.yFoot >= it.yFoot), `drag/hit ${it.id} at cam ${camX}`);
      const target = Math.max(20, Math.min(W - 20, sx + 15));
      R.dragObjectTo(it, raw, target, it.yFoot, { x: 0, y: 0 }, { worldW, camX, resolvedBands: s.bands });
      const s2 = solve({ ...r, spec }, worldW);
      const it2 = s2.items.find((i) => i.id === it.id);
      const drawn = it2.xBox - itemShift(it2, camX) + it2.trimW / 2;
      ok(Math.abs(drawn - target) <= it2.layerW / 100 + 3, `drag/${it.id} at cam ${camX}: dropped at ${target.toFixed(1)}, drawn at ${drawn.toFixed(1)}`);
    }
  }
}

console.log(`${n} checks, ${fails} failures`);
if (fails) process.exit(1);
