// v4 checks (called from test_compiler.mjs): parsing / canonicalisation / repair / priors / far shapes / `on far` / faces / animation
// operators / v4 constrained grammar / layers-only scenes. Uses the real solver from index.html (layout_harness) with its built-in sprites.
import {
  parseSceneGraph, compileScene, compileSceneText, repairSceneGraph, resolveBands, estimateRootBoxes,
  fallbackAnim, fallbackShape, validPriors, loadVocabPriors, setVocabPriors, ANIMS, SHAPES,
} from './scene_compiler.js';
import { horizonTopRows, horizonHeights, drawHorizon } from './scene_horizon.js';
import { buildBitmap, applyField, planMotion, flickerFrame, computeFacing, computeFrame, drawWeather, seatFarObjects } from './scene_anim.js';
import { Tables } from './scene_constraint.js';

export async function run({ ok, fail, L }) {
  const W = 192, H = 128;
  const PRI = validPriors({ version: 1,
    anim: { knight: 'breathe', sword: 'none', cat: 'breathe', camel: 'breathe', chest: 'none', boat: 'bob', ship: 'bob', pier: 'none', tree: 'sway', lantern: 'flicker', campfire: 'flicker', lamp: 'flicker', branch: 'none' },
    shape: { dune: 'rolling', mountain: 'jagged', building: 'blocky', pine: 'spiky', shore: 'flat' } });

  // ------------------------------------------------------------------ parsing: v4 tokens, v3 back-compat, canonicalisation
  {
    const g = parseSceneGraph('setting: desert | time: dusk | weather: clear\nlayer far: sand dune ~rolling\nlayer sky: sky ~flat\nlayer ground: sand ~bogus\nobj camel: camel x2 [medium] ~patrol\nobj fire: campfire [small] ~flicker\nobj c: chest [small] ~wiggle\nobj d: dog ~breathe [small]\nobj e: crab\nrel camel near fire');
    ok(g.layers.find((l) => l.role === 'far').shape === 'rolling', 'v4/parse', 'far shape parsed');
    ok(g.layers.every((l) => l.role === 'far' || l.shape === null), 'v4/parse', '~shape ignored on non-far layers');
    ok(g.errors.some((e) => /only valid on the far layer/.test(e.reason)), 'v4/parse', 'shape on sky reported');
    ok(g.layers.find((l) => l.role === 'far').words === 'sand dune', 'v4/parse', 'layer words stay clean');
    const o = Object.fromEntries(g.objs.map((x) => [x.id, x]));
    ok(o.camel.anim === 'patrol' && o.camel.count === 2 && o.camel.size === 3 && o.camel.caption === 'camel', 'v4/parse', 'anim + xN + size');
    ok(o.c.anim === null && g.errors.some((e) => /unknown anim "wiggle"/.test(e.reason)), 'v4/parse', 'invalid anim -> null + error');
    ok(o.d.anim === 'breathe' && o.d.size === 2 && o.d.caption === 'dog', 'v4/parse', 'anim before size');
    ok(o.e.anim === null && !g.errors.some((e) => /"e"|crab/.test(e.text)), 'v4/parse', 'missing anim is not an error (v3 lines)');
    const v3 = parseSceneGraph('layer far: mountains\nobj a: cat [tiny]\nobj b: dog [small]\nrel a right_of b\nrel a in_front_of b\nrel a faces b\nrel a in_front_of sky');
    ok(v3.errors.length === 1 && /not allowed with a layer target/.test(v3.errors[0].reason), 'v3/compat', 'v3 text parses; in_front_of layer target rejected: ' + JSON.stringify(v3.errors));
    ok(v3.rels.map((r) => `${r.subj} ${r.rel} ${r.target}`).join('|') === 'b left_of a|b behind a|a faces b', 'v3/compat', 'right_of / in_front_of canonicalised by swapping: ' + v3.rels.map((r) => `${r.subj} ${r.rel} ${r.target}`));
    ok(v3.layers[0].shape === null && v3.objs.every((x) => x.anim === null), 'v3/compat', 'no shape / anim in v3 text');
    const faceLayer = parseSceneGraph('layer ground: grass\nobj a: cat\nrel a faces ground');
    ok(faceLayer.rels.length === 0 && faceLayer.errors.length === 1, 'v4/parse', 'faces needs an object target');
    const r1 = await compileSceneText('obj a: cat [tiny]\nobj b: dog [small]\nrel a right_of b', { seed: 1 });
    const xs = Object.fromEntries(r1.spec.objects.map((x) => [x.id, x.x]));
    ok(xs.a > xs.b && r1.relations[0].status === 'satisfied', 'v3/compat', 'a right_of b still ends up right of b');
  }

  // ------------------------------------------------------------------ fallback priors
  {
    ok(fallbackAnim('side-view knight with sword', { priors: PRI }) === 'breathe', 'priors/head', 'head noun, modifiers after `with` ignored');
    ok(fallbackAnim('rusty sword in stone', { priors: PRI }) === 'none', 'priors/head', 'rigid head noun -> none');
    ok(fallbackAnim('orange cat', { priors: PRI, hang: true }) === 'breathe', 'priors/hang', 'living thing keeps its anim when hanging');
    ok(fallbackAnim('wooden branch', { priors: PRI, hang: true }) === 'sway', 'priors/hang', 'rigid + rel hang -> pendulum sway');
    ok(fallbackAnim('zzz', { priors: PRI, hang: true }) === 'sway' && fallbackAnim('zzz', { priors: PRI }) === 'none', 'priors/hang', 'unknown noun: hang -> sway else none');
    ok(fallbackAnim('red lantern', { priors: PRI, hang: true }) === 'flicker', 'priors/hang', 'luminous hanging thing keeps flicker');
    ok(fallbackAnim('white boat', { priors: PRI, onWater: true }) === 'bob' && fallbackAnim('white boat', { priors: PRI, onWater: false }) === 'none', 'priors/water', 'bob only on a liquid band');
    ok(fallbackAnim('stone pier', { priors: PRI, onWater: true }) === 'none', 'priors/water', 'rigid thing on water does not bob');
    ok(fallbackAnim('camel', { priors: null }) === 'none' && fallbackAnim('camel', { priors: null, hang: true }) === 'sway', 'priors/absent', 'no table: context rules only');
    ok(fallbackShape('sand dune', PRI) === 'rolling' && fallbackShape('snowy mountain', PRI) === 'jagged' && fallbackShape('city building', PRI) === 'blocky', 'priors/shape', 'shape lookup over layer words');
    ok(fallbackShape('mystery', PRI) === 'rolling' && fallbackShape('x', null) === 'rolling', 'priors/shape', 'default rolling');
    ok(validPriors({ version: 2, anim: {} }) === null && validPriors(null) === null && validPriors({ version: 1, anim: { a: 'dance' }, shape: { b: 'wavy' } }).anim.a === undefined, 'priors/schema', 'version + enum validation');
    ok((await loadVocabPriors('file:///definitely/not/here/vocab_priors.json')) === null, 'priors/absent', 'missing file -> null, no throw');
    // end to end: a compile without ~anim uses priors + context
    const r = await compileSceneText('layer water: sea\nlayer sky: sky\nobj boat: white boat [medium]\nobj cat: orange cat [tiny]\nobj tree: palm tree [medium]\nobj lamp: red lantern [tiny]\nobj br: tree branch [medium]\nrel boat on water\nrel cat on boat\nrel lamp hang br', { priors: PRI });
    const an = Object.fromEntries(r.spec.objects.map((o) => [o.id, o.anim]));
    ok(an.boat === 'bob' && an.cat === 'breathe' && an.tree === 'sway' && an.lamp === 'flicker' && an.br === 'none', 'priors/compile', 'anim filled from priors + water/hang context: ' + JSON.stringify(an));
    ok(r.notes.some((n) => /no ~anim on 5 object/.test(n.text)), 'priors/compile', 'one note for the fallback');
    const r2 = await compileSceneText('layer ground: grass\nobj boat: white boat [medium] ~bob\nobj t: tree [medium] ~sway', { priors: PRI });
    ok(r2.spec.objects.find((o) => o.id === 'boat').anim === 'none' && r2.notes.some((n) => /needs a water band/.test(n.text)), 'priors/compile', '~bob on land degrades to none');
    ok(r2.spec.objects.find((o) => o.id === 't').anim === 'sway', 'priors/compile', 'explicit anim wins');
  }

  // ------------------------------------------------------------------ repair (v4 mode)
  {
    const vocab = new Set(['sky', 'hill', 'sand', 'dune', 'cat', 'dog', 'boat', 'city', 'building', 'grass', 'knight', 'dragon', 'castle', 'tree', 'branch']);
    const rp = (t, o = {}) => repairSceneGraph(t, { vocab, priors: PRI, spec: 'v4', ...o });
    let r = rp('setting: x | time: day | weather: clear\nlayer far: sand dune\nlayer sky: sky ~flat\nlayer ground: grass ~rolling\nobj cat: cat [small]\nobj boat: boat [small] ~wiggle\nobj br: branch [small]\nobj t: tree [small] ~sway\nrel cat right_of boat\nrel t hang br\nrel boat in_front_of cat');
    const lines = r.text.split('\n');
    ok(lines.includes('layer far: sand dune ~rolling'), 'v4/repair', 'missing far shape filled from priors: ' + r.text);
    ok(lines.includes('layer sky: sky') && lines.includes('layer ground: grass'), 'v4/repair', '~shape stripped from non-far layers');
    ok(lines.includes('obj cat: cat [small] ~breathe') && lines.includes('obj boat: boat [small] ~none') && lines.includes('obj t: tree [small] ~sway'), 'v4/repair', 'anim filled / invalid replaced / valid kept: ' + r.text);
    ok(lines.includes('rel boat left_of cat'), 'v4/repair', 'right_of canonicalised');
    ok(lines.filter((l) => l.startsWith('rel ')).length === 3 && !/right_of|in_front_of/.test(r.text), 'v4/repair', 'no old relation names left');
    ok(['shape_default', 'shape_strip', 'anim_default', 'rel_canon'].every((c) => r.repairs.some((x) => x.code === c)), 'v4/repair', 'repairs reported: ' + r.repairs.map((x) => x.code));
    const again = rp(r.text);
    ok(again.text === r.text && again.repairs.length === 0, 'v4/repair', 'idempotent');
    ok(parseSceneGraph(r.text).errors.length === 0, 'v4/repair', 'repaired text parses clean');
    // v3 mode (explicit) keeps the v3 line format
    const v3 = repairSceneGraph('setting: x\nlayer far: hill\nobj cat: cat [small]', { vocab, spec: 'v3' });
    ok(!/~/.test(v3.text), 'v4/repair', 'v3 mode: no v4 tokens added');
    ok(!/~/.test(repairSceneGraph('setting: x\nlayer far: hill\nobj cat: cat [small]', { vocab }).text), 'v4/repair', 'auto mode: v3 text stays v3');
    ok(/~/.test(repairSceneGraph('setting: x\nobj cat: cat [small] ~breathe', { vocab }).text), 'v4/repair', 'auto mode: a ~ token switches to v4');
    // rel X on far without a far layer -> far layer added
    r = rp('setting: x\nlayer ground: grass\nobj castle: castle [huge] ~none\nrel castle on far');
    ok(/layer far: hill ~rolling/.test(r.text) && /rel castle on far/.test(r.text), 'v4/repair', 'far layer added for `on far`: ' + r.text);
    // faces obj->obj only
    r = rp('setting: x\nlayer ground: grass\nobj a: knight [small] ~breathe\nobj b: dragon [large] ~breathe\nrel a faces b\nrel a faces ground');
    ok(/rel a faces b/.test(r.text) && !/faces ground/.test(r.text), 'v4/repair', 'faces keeps obj targets, drops layer targets');
    // layers only (landscape) survives in v4, becomes `none` in v3
    r = rp('setting: desert | time: dusk | weather: clear\nlayer sky: sky\nlayer far: sand dune ~rolling\nlayer ground: sand');
    ok(r.text.includes('layer far: sand dune ~rolling') && !/^none$/.test(r.text) && !r.repairs.some((x) => x.code === 'to_none'), 'v4/layers-only', 'repair keeps a layers-only scene');
    ok(repairSceneGraph('setting: d\nlayer sky: sky\nlayer ground: sand', { vocab, spec: 'v3' }).text === 'none', 'v4/layers-only', 'v3 mode unchanged (none)');
    ok(rp('setting: x\n').text === 'none', 'v4/layers-only', 'no layers + no objs still none');
  }

  // ------------------------------------------------------------------ layers-only scenes compile cleanly
  {
    const g = parseSceneGraph('setting: desert | time: dusk | weather: clear\nlayer sky: orange sky\nlayer far: sand dune ~rolling\nlayer ground: sand');
    ok(g.objs.length === 0 && g.errors.length === 0, 'v4/layers-only', 'parser accepts 0 obj lines with layers');
    const res = await compileScene(g, { seed: 1, spec: 'v4' });
    ok(res.spec.objects.length === 0 && res.spec.bands.map((b) => b.id).join() === 'sky,far,ground', 'v4/layers-only', 'three bands, no objects');
    ok(!res.notes.some((n) => n.level === 'warn'), 'v4/layers-only', 'no warnings: ' + JSON.stringify(res.notes));
    const city = await compileSceneText('setting: city | time: night | weather: clear\nlayer sky: dark sky\nlayer far: city building ~blocky\nlayer ground: grey road', { seed: 2 });
    const far = city.spec.bands.find((b) => b.id === 'far');
    ok(far.shape && far.shape.mode === 'shape' && far.shape.kind === 'blocky' && far.shape.time === 'night' && city.spec.objects.length === 0, 'v4/layers-only', 'city skyline layers-only compiles to a blocky night horizon');
    const buf = new Uint8ClampedArray(W * H * 4);
    const rb = resolveBands(city.spec.bands).find((b) => b.id === 'far');
    drawHorizon(buf, W, H, { y0: Math.round(rb.yTop / 10 * H), y1: Math.round(rb.yEnd / 10 * H), c0: [30, 30, 50], c1: [200, 200, 220], kind: 'blocky', seed: far.shape.seed, time: 'night' });
    ok(buf.some((v, i) => i % 4 === 3 && v === 255), 'v4/layers-only', 'horizon renders');
    const items = L.layout(res.spec);
    ok(items.length === 0, 'v4/layers-only', 'solver handles zero objects');
  }

  // ------------------------------------------------------------------ shapes: in band, crisp, deterministic, distinct
  {
    const y0 = 0, y1 = 56;
    const col = (b, x, y) => [...b.slice((y * W + x) * 4, (y * W + x) * 4 + 4)];
    const stats = {};
    for (const kind of SHAPES) for (const time of ['day', 'night']) for (const seed of [1, 77, 4242]) {
      const mk = () => { const b = new Uint8ClampedArray(W * H * 4); drawHorizon(b, W, H, { y0, y1, c0: [60, 70, 100], c1: [240, 244, 250], palette: [[250, 250, 255], [90, 100, 120]], kind, seed, time, tick: 3 }); return b; };
      const a = mk(), b2 = mk();
      ok(a.every((v, i) => v === b2[i]), `shape/${kind}`, 'deterministic');
      let outside = 0, partial = 0; const colours = new Set(); let topMin = 999, topMax = 0;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const c = col(a, x, y);
        if (c[3] !== 0) { if (y < y0 || y >= y1) outside++; if (c[3] !== 255) partial++; colours.add(c.join(',')); }
      }
      const top = horizonTopRows(kind, W, seed, y0, y1);
      for (let x = 0; x < W; x++) {
        ok(top[x] >= y0 && top[x] < y1, `shape/${kind}`, `outline within band at x=${x}: ${top[x]}`);
        ok(col(a, x, top[x])[3] === 255 && col(a, x, y1 - 1)[3] === 255 && (top[x] === 0 || col(a, x, top[x] - 1)[3] === 0), `shape/${kind}`, `column ${x} filled from the outline to the band bottom`);
        topMin = Math.min(topMin, top[x]); topMax = Math.max(topMax, top[x]);
      }
      ok(outside === 0 && partial === 0, `shape/${kind}`, `no pixel outside the band (${outside}) / no anti-aliasing (${partial})`);
      ok(colours.size <= 12, `shape/${kind}`, `crisp palette (${colours.size} colours)`);
      const c2 = new Uint8ClampedArray(W * H * 4); drawHorizon(c2, W, H, { y0, y1, c0: [60, 70, 100], c1: [240, 244, 250], kind, seed: seed + 1, time });
      ok(a.some((v, i) => v !== c2[i]), `shape/${kind}`, 'different seed differs');
      if (seed === 1 && time === 'day') stats[kind] = { range: topMax - topMin, h: horizonHeights(kind, W, seed, 40).h };
    }
    const jump = (h) => { let m = 0; for (let x = 1; x < W; x++) m = Math.max(m, Math.abs(h[x] - h[x - 1])); return m; };
    ok(stats.flat.range <= 3, 'shape/flat', `near-flat (range ${stats.flat.range})`);
    ok(stats.rolling.range >= 6 && jump(stats.rolling.h) <= 2, 'shape/rolling', `smooth sines (range ${stats.rolling.range}, max step ${jump(stats.rolling.h)})`);
    ok(stats.jagged.range >= 20, 'shape/jagged', `tall peaks (range ${stats.jagged.range})`);
    let flatRuns = 0; for (let x = 1; x < W; x++) if (stats.blocky.h[x] === stats.blocky.h[x - 1]) flatRuns++;
    ok(flatRuns > W * 0.7 && jump(stats.blocky.h) >= 3, 'shape/blocky', `rectangular tops (flat neighbours ${flatRuns}, max step ${jump(stats.blocky.h)})`);
    ok(stats.spiky.range >= 8, 'shape/spiky', `conifer tops vary (range ${stats.spiky.range})`);
    // blocky: lit windows only at night
    const lit = (time) => { const b = new Uint8ClampedArray(W * H * 4); drawHorizon(b, W, H, { y0, y1, c0: [20, 24, 50], c1: [250, 230, 150], kind: 'blocky', seed: 9, time }); let n = 0; for (let i = 0; i < W * H; i++) if (b[i * 4 + 3] && b[i * 4] === 250 && b[i * 4 + 1] === 230) n++; return n; };
    ok(lit('night') >= 5 && lit('day') === 0, 'shape/blocky', `1px lit windows at night (${lit('night')}) not by day (${lit('day')})`);
    // jagged: snow highlights only when a light colour is available
    const snowy = (palette, c1) => { const b = new Uint8ClampedArray(W * H * 4); drawHorizon(b, W, H, { y0, y1, c0: [60, 70, 100], c1, palette, kind: 'jagged', seed: 5, time: 'day' }); let n = 0; for (let i = 0; i < W * H; i++) if (b[i * 4 + 3] && b[i * 4] > 235 && b[i * 4 + 1] > 235) n++; return n; };
    ok(snowy([], [250, 250, 255]) > 10 && snowy([], [100, 110, 140]) === 0, 'shape/jagged', 'snow caps only if the layer colours contain a light colour');
  }

  // ------------------------------------------------------------------ compile: far shape from ~shape, sprite path kept for v3
  {
    const t = 'time: dusk\nlayer sky: sky\nlayer far: sand dune ~rolling\nlayer ground: sand\nobj a: cat [small] ~breathe\nrel a on ground';
    const peak = new Uint8ClampedArray(16 * 16 * 4); for (let x = 2; x < 14; x++) for (let y = 15 - Math.round(2 + 9 * Math.sin((Math.PI * (x - 1)) / 13)); y < 16; y++) peak.set([120, 160, 90, 255], (y * 16 + x) * 4);
    const hook = async (w, role) => (role === 'far' ? { colors: ['#334455', '#aabbcc'], sprite: peak } : ['#223344', '#ccddee']);
    const r = await compileSceneText(t, { seed: 3, getLayerColors: hook });
    const far = r.spec.bands.find((b) => b.id === 'far');
    ok(far.shape.mode === 'shape' && far.shape.kind === 'rolling' && far.shape.palette.length >= 1, 'v4/horizon', '~shape wins over the sprite profile; sprite palette kept for colours');
    ok(r.notes.some((n) => /far horizon: rolling outline/.test(n.text)), 'v4/horizon', 'note');
    const rs = await compileSceneText(t, { seed: 3, getLayerColors: hook, horizon: 'sprite' });
    ok(rs.spec.bands.find((b) => b.id === 'far').shape.mode === 'sprite', 'v4/horizon', 'horizon:"sprite" keeps the sprite-profile path');
    const v3 = await compileSceneText(t.replace(' ~rolling', '').replace(' ~breathe', ''), { seed: 3, getLayerColors: hook });
    ok(v3.spec.bands.find((b) => b.id === 'far').shape.mode === 'sprite', 'v3/compat', 'no ~shape (v3) -> sprite profile as before');
    const fb = await compileSceneText(t.replace(' ~rolling', ''), { seed: 3, spec: 'v4', priors: PRI });
    ok(fb.spec.bands.find((b) => b.id === 'far').shape.kind === 'rolling' && fb.notes.some((n) => /fallback shape/.test(n.text)), 'v4/horizon', 'v4 + missing ~shape -> priors -> shape path');
    const mt = await compileSceneText('layer far: snowy mountain\nlayer ground: grass\nobj a: cat [small]', { spec: 'v4', priors: PRI });
    ok(mt.spec.bands.find((b) => b.id === 'far').shape.kind === 'jagged', 'v4/horizon', 'priors pick the shape from the layer words');
    const r2 = await compileSceneText(t, { seed: 3, getLayerColors: hook });
    ok(JSON.stringify(r2.spec) === JSON.stringify(r.spec), 'v4/horizon', 'deterministic');
  }

  // ------------------------------------------------------------------ `rel X on far`
  {
    const base = 'layer sky: sky\nlayer far: hill ~rolling\nlayer ground: grass\nobj knight: side-view knight with sword [small] ~breathe\nobj castle: castle [huge] ~none\nobj house: wooden house [huge] ~none\nrel house on ground\n';
    const far = await compileSceneText(base + 'rel castle on far', { seed: 1 });
    const near = await compileSceneText(base + 'rel castle on ground', { seed: 1 });
    const c = far.spec.objects.find((o) => o.id === 'castle');
    ok(c.band === 'far' && Number.isFinite(c.yFoot) && c.d < 1, 'on-far', 'castle on far: far band, explicit foot row, deepest d: ' + JSON.stringify(c));
    ok(far.relations.every((r) => r.status === 'satisfied'), 'on-far', 'relation satisfied');
    const rb = resolveBands(far.spec.bands).find((b) => b.id === 'far');
    const y0 = Math.round(rb.yTop / 10 * H), y1 = Math.round(rb.yEnd / 10 * H);
    const sh = far.spec.bands.find((b) => b.id === 'far').shape;
    const top = horizonTopRows(sh.kind, W, sh.seed, y0, y1);
    const items = L.layout(far.spec), itN = L.layout(near.spec);
    const it = items.find((i) => i.id === 'castle'), itNear = itN.find((i) => i.id === 'castle');
    ok(it.yFoot === y1 + 1 && c.yFoot === y1 + 1, 'on-far', `castle stands on the horizon ground line (far band bottom ${y1}, planted 1px: foot ${it.yFoot})`);
    ok(it.trimW < itNear.trimW && it.scale < itNear.scale, 'on-far', `perspective rule scales the distant castle down (${it.scale}x vs ${itNear.scale}x)`);
    const boxes = estimateRootBoxes(far.spec);
    ok(boxes.find((b) => b.id === 'castle').y1 === c.yFoot, 'on-far', 'estimateRootBoxes honours the foot row');
    const inn = await compileSceneText(base + 'rel castle in far', { seed: 1 });
    ok(inn.spec.objects.find((o) => o.id === 'castle').band === 'far', 'on-far', '`in far` also places on the horizon band');
    const noLayer = await compileSceneText('layer ground: grass\nobj castle: castle [huge] ~none\nrel castle on far', { seed: 1, spec: 'v4' });
    ok(noLayer.spec.bands.some((b) => b.id === 'far' && b.shape && b.shape.mode === 'shape') && noLayer.spec.objects[0].band === 'far', 'on-far', 'far layer inferred when missing (with the fallback shape)');
    const water = await compileSceneText('layer sky: sky\nlayer far: low island ~flat\nlayer water: sea\nobj boat: white sailboat [medium] ~bob\nobj ship: wooden ship [large] ~bob\nrel boat on water\nrel ship on far', { seed: 2 });
    ok(water.spec.objects.find((o) => o.id === 'ship').band === 'far' && water.spec.objects.find((o) => o.id === 'boat').band === 'water', 'on-far', 'far and water objects coexist');
    // seated on the horizon line for every shape (sprites are drawn in front of the outline, so nothing shows under the object)
    for (const kind of ['jagged', 'blocky', 'rolling', 'spiky', 'flat']) for (const seed of [1, 2, 3]) {
      const rr = await compileSceneText(`layer sky: sky\nlayer far: x ~${kind}\nlayer ground: grass\nobj castle: castle [huge] ~none\nobj flag: wooden window [tiny] ~none\nrel castle on far\nrel flag on castle`, { seed });
      const its = seatFarObjects(L.layout(rr.spec));
      const cs = its.find((i) => i.id === 'castle'), fl = its.find((i) => i.id === 'flag');
      const line = cs.band.yEndPx;
      ok(cs.yFoot === Math.max(cs.trimH + 1, line + 1) && cs.yBox + cs.trimH === cs.yFoot, `on-far/seat/${kind}`, `foot ${cs.yFoot} = horizon line ${line} + 1`);
      ok(cs.yFoot >= line + 1 || cs.trimH + 1 > line + 1, `on-far/seat/${kind}`, 'never above the line (unless clamped to the canvas top)');
      ok(fl.yBox >= cs.yBox && fl.yBox < cs.yFoot, `on-far/seat/${kind}`, 'children move with the seated host');
      ok(rr.spec.objects.find((o) => o.id === 'castle').d < 1, `on-far/seat/${kind}`, 'deepest depth value: the perspective rule keeps it small');
    }
    // drawn: the far band is below the sprite pass but the sprite base overlaps the outline
    ok(items.every((i) => i.yBox >= 0), 'on-far', 'inside canvas');
  }

  // ------------------------------------------------------------------ faces
  {
    for (const seed of [1, 2, 3, 4, 5, 6]) {
      const r = await compileSceneText('layer sky: sky\nlayer ground: grass\nobj knight: side-view knight with sword [small] ~breathe\nobj dragon: red dragon [large] ~breathe\nobj tree: pine tree [medium] ~sway\nrel knight faces dragon\nrel dragon faces knight\nrel tree on ground', { seed });
      const kn = r.spec.objects.find((o) => o.id === 'knight');
      ok(JSON.stringify(kn.faces) === '["dragon"]' && r.relations.every((x) => x.status === 'satisfied'), 'faces/compile', 'faces carried on the spec object');
      const items = L.layout(r.spec);
      const f = computeFacing(items);
      const K = items.find((i) => i.id === 'knight'), D = items.find((i) => i.id === 'dragon');
      const kLeft = K.xBox + K.trimW / 2 < D.xBox + D.trimW / 2;
      ok(f.get('knight') === !kLeft && f.get('dragon') === kLeft, 'faces/flip', `seed ${seed}: mutual faces, knight ${kLeft ? 'left' : 'right'} of dragon -> flips ${f.get('knight')}/${f.get('dragon')}`);
      ok(!f.has('tree'), 'faces/flip', 'objects without faces keep their native orientation');
      const fr = computeFrame(items, 0, {});
      ok(fr.get('knight').flipX === f.get('knight') && fr.get('dragon').flipX === f.get('dragon') && fr.get('tree').flipX === false, 'faces/frame', 'frame honours the flip');
      // the flipped bitmap is an exact mirror of the unflipped one
      const base = buildBitmap(K.sprite, K.trimW, K.trimH, !!K.useHalfSprite, false), mir = buildBitmap(K.sprite, K.trimW, K.trimH, !!K.useHalfSprite, true);
      let same = true;
      for (let y = 0; y < base.h && same; y++) for (let x = 0; x < base.w; x++) for (let c = 0; c < 4; c++) if (base.data[(y * base.w + x) * 4 + c] !== mir.data[(y * base.w + (base.w - 1 - x)) * 4 + c]) same = false;
      ok(same, 'faces/mirror', 'flip is an exact horizontal mirror');
    }
    // one-sided faces, child as subject, and facing a group
    const r = await compileSceneText('layer ground: grass\nobj knight: knight [small] ~none\nobj dragons: dragon x2 [large] ~none\nrel dragons faces knight\nrel knight faces dragons', { seed: 3 });
    ok(r.spec.objects.find((o) => o.id === 'knight').faces.length === 2, 'faces/group', 'faces a whole group: both instance ids');
    const items = L.layout(r.spec);
    const f = computeFacing(items), K = items.find((i) => i.id === 'knight');
    const ds = items.filter((i) => i.id.startsWith('dragons'));
    const nearest = ds.slice().sort((a, b) => Math.abs(a.xBox + a.trimW / 2 - K.xBox - K.trimW / 2) - Math.abs(b.xBox + b.trimW / 2 - K.xBox - K.trimW / 2))[0];
    ok(f.get('knight') === (nearest.xBox + nearest.trimW / 2 < K.xBox + K.trimW / 2), 'faces/group', 'faces the nearest instance');
  }

  // ------------------------------------------------------------------ animation operators (on rendered bitmaps)
  {
    const spriteOf = (prompt) => L.getActiveSprite({ prompt, seed: 1 }, 'm-p1');
    const comps = (bmp) => {      // 8-connected components of opaque pixels
      const { w, h, data } = bmp; const seen = new Uint8Array(w * h); let n = 0;
      for (let i = 0; i < w * h; i++) {
        if (!data[i * 4 + 3] || seen[i]) continue;
        n++; const st = [i]; seen[i] = 1;
        while (st.length) { const p = st.pop(), px = p % w, py = (p / w) | 0; for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const x = px + dx, y = py + dy; if (x < 0 || y < 0 || x >= w || y >= h) continue; const q = y * w + x; if (data[q * 4 + 3] && !seen[q]) { seen[q] = 1; st.push(q); } } }
      }
      return n;
    };
    const colRuns = (bmp) => { let n = 0; for (let x = 0; x < bmp.w; x++) { let prev = false; for (let y = 0; y < bmp.h; y++) { const o = bmp.data[(y * bmp.w + x) * 4 + 3] > 0; if (o && !prev) n++; prev = o; } } return n; };
    const rowRuns = (bmp) => { const out = []; for (let y = 0; y < bmp.h; y++) { let n = 0, prev = false; for (let x = 0; x < bmp.w; x++) { const o = bmp.data[(y * bmp.w + x) * 4 + 3] > 0; if (o && !prev) n++; prev = o; } out.push(n); } return out; };
    const row = (b, y) => Array.from(b.data.slice((y * b.w + (b.padX || 0)) * 4, (y * b.w + b.w - (b.padX || 0)) * 4)).join(',');   // the sprite's own columns (padding cropped)
    const count = (b) => { let n = 0; for (let i = 0; i < b.w * b.h; i++) if (b.data[i * 4 + 3]) n++; return n; };
    const same = (a, b) => a.w === b.w && a.h === b.h && a.data.every((v, i) => v === b.data[i]);
    const mk = (prompt, sc = 2) => { const sp = spriteOf(prompt); return { sp, bmp: buildBitmap(sp, Math.round(sp.trimW * sc), Math.round(sp.trimH * sc)) }; };

    // breathe: pinned bottom, no holes, upper part moves 1px, deterministic
    for (const prompt of ['side-view knight with sword', 'orange cat', 'front-view mage', 'red crab']) {
      const { bmp } = mk(prompt);
      if (bmp.h < 8) continue;
      let moved = 0; const c0 = comps(bmp), r0 = colRuns(bmp);
      for (let k = 0; k < 24; k++) {
        const out = applyField(bmp, planMotion('breathe', bmp, k, { seed: 5, pivot: 'bottom' }).disp);
        ok(row(out, bmp.h - 1) === row(bmp, bmp.h - 1), `breathe/${prompt}`, `pinned contact row stays (k=${k})`);
        ok(colRuns(out) <= r0 && comps(out) <= c0, `breathe/${prompt}`, `no transparent holes / tearing (k=${k}) runs ${colRuns(out)}>${r0} or comps ${comps(out)}>${c0}`);
        if (!same(out, bmp)) moved++;
        const again = applyField(bmp, planMotion('breathe', bmp, k, { seed: 5, pivot: 'bottom' }).disp);
        ok(same(out, again), `breathe/${prompt}`, 'frame deterministic for seed+tick');
        ok(same(out, applyField(bmp, planMotion('breathe', bmp, k + 12, { seed: 5, pivot: 'bottom' }).disp)), `breathe/${prompt}`, '12-tick cycle');
      }
      ok(moved >= 8 && moved <= 16, `breathe/${prompt}`, `exhale on about half the ticks (${moved}/24)`);
      // hanging: the TOP row is pinned
      for (let k = 0; k < 12; k++) { const out = applyField(bmp, planMotion('breathe', bmp, k, { seed: 5, pivot: 'top' }).disp); ok(row(out, 0) === row(bmp, 0), `breathe/hang/${prompt}`, 'top row pinned for rel hang'); }
    }
    // sway: pinned pivot row, rigid 30% zone, no row split, monotone growth, exponent law
    for (const [prompt, sc] of [['pine tree', 2], ['potted plant', 2], ['tree branch', 3]]) {
      const { bmp } = mk(prompt, sc);
      const base = rowRuns(bmp), c0 = comps(bmp);
      let maxDx = 0;
      for (const pivot of ['bottom', 'top']) for (let k = 0; k < 12; k++) {
        const plan = planMotion('sway', bmp, k, { seed: 9, pivot });
        const out = applyField(bmp, plan.disp, plan.padX);
        ok(!out.data.some((v, i) => i % 4 === 3 && v && ((i / 4) % out.w < (out.padX - plan.padX) || false)), `sway/${prompt}/${pivot}`, 'padding sufficient');
        const pinned = pivot === 'bottom' ? bmp.h - 1 : 0;
        ok(row(out, pinned) === row(bmp, pinned), `sway/${prompt}/${pivot}`, `pivot row pinned (k=${k})`);
        ok(rowRuns(out).every((n, y) => n === base[y]) && count(out) === count(bmp) && comps(out) <= c0, `sway/${prompt}/${pivot}`, `rows stay whole, nothing lost, no tearing (k=${k})`);
        // rigid zone: rows within 30% of the pivot do not move
        for (let y = 0; y < bmp.h; y++) { const v = y / (bmp.h - 1), vp = pivot === 'bottom' ? 1 : 0; if (Math.abs(v - vp) <= 0.3) ok(plan.disp(0, y)[0] === 0, `sway/${prompt}/${pivot}`, `rigid zone y=${y}`); }
        // |dx| non-decreasing away from the pivot, adjacent rows differ by <= 1
        const dxs = Array.from({ length: bmp.h }, (_, y) => plan.disp(0, y)[0]);
        const order = pivot === 'bottom' ? dxs.slice().reverse() : dxs;
        ok(order.every((v, i) => i === 0 || (Math.abs(v) >= Math.abs(order[i - 1]) && Math.abs(v - order[i - 1]) <= 1)), `sway/${prompt}/${pivot}`, `cantilever profile ${order}`);
        maxDx = Math.max(maxDx, ...dxs.map(Math.abs));
      }
      ok(maxDx >= 1, `sway/${prompt}`, 'moves');
    }
    { // the cantilever formula itself: dx = round(A sin(2 pi k/12) * ((|v - vp| - .3)/.7)^1.35), A = round(0.09 h) clamped 1..3
      const bmp = { w: 4, h: 40, data: new Uint8ClampedArray(4 * 40 * 4).fill(255) };
      const A = 3, sround = (v) => (v < 0 ? -Math.floor(-v + 0.5) : Math.floor(v + 0.5));
      let checked = 0;
      for (let k = 0; k < 12; k++) {
        const p = planMotion('sway', bmp, k, { seed: 0, pivot: 'bottom' });
        // recover the phase offset from the quarter-cycle peak row
        for (let y = 0; y < 40; y++) {
          const v = y / 39, wgt = Math.pow(Math.max(0, (Math.abs(v - 1) - 0.3) / 0.7), 1.35);
          const dx = p.disp(0, y)[0];
          let match = false;
          for (let ph = 0; ph < 12 && !match; ph++) match = dx === sround(A * Math.sin((2 * Math.PI * ((k + ph) % 12)) / 12) * wgt) && ph === ph;
          if (match) checked++;
        }
      }
      ok(checked === 12 * 40, 'sway/formula', 'every displacement is the guide formula for some integer phase');
      ok(p0max(bmp) === A, 'sway/formula', 'full-weight amplitude A at the free end');
      function p0max(b) { let m = 0; for (let k = 0; k < 12; k++) m = Math.max(m, Math.abs(planMotion('sway', b, k, { seed: 0, pivot: 'bottom' }).disp(0, 0)[0])); return m; }
    }
    // bob: rigid heave of at most 1px, pitch only on the end columns, waterline fixed (renderer), contact carried
    for (const prompt of ['side-view wooden ship', 'white sailboat']) {
      const { bmp } = mk(prompt, 2); const c0 = comps(bmp);
      let heave = new Set();
      for (let k = 0; k < 24; k++) {
        const p = planMotion('bob', bmp, k, { seed: 3 });
        heave.add(p.ty);
        const out = applyField(bmp, p.disp);
        ok(Math.abs(p.ty) <= 1 && comps(out) <= c0 && count(out) >= count(bmp) - bmp.w, `bob/${prompt}`, `heave within 1px, hull stays one piece (k=${k})`);
        if (p.disp) for (let x = 0; x < bmp.w; x++) { const dy = p.disp(x, 0)[1]; ok(Math.abs(p.ty + dy) <= 1, `bob/${prompt}`, 'heave + pitch stays within 1px'); }
      }
      ok(heave.has(-1) && heave.has(0) && heave.has(1), `bob/${prompt}`, 'heave visits -1, 0, +1');
    }
    // patrol: bottom row occupied every frame, feet alternate, translation bounded, flip on return, components intact
    for (const prompt of ['side-view knight with sword', 'red crab', 'orange cat']) {
      const { bmp } = mk(prompt, 2); const c0 = comps(bmp);
      const L2 = 14; let minTx = 999, maxTx = -999, sawL = false, sawR = false, rightHead = false, leftHead = false;
      for (let k = 0; k < 120; k++) {
        const p = planMotion('patrol', bmp, k, { seed: 4, pivot: 'bottom', lo: -L2, hi: L2 });
        const out = applyField(bmp, p.disp);
        ok(row(out, bmp.h - 1).includes('255'), `patrol/${prompt}`, `a planted foot stays on the contact row (k=${k})`);
        ok(comps(out) <= c0 && count(out) <= count(bmp), `patrol/${prompt}`, 'no tearing');
        ok(p.tx >= -L2 && p.tx <= L2, `patrol/${prompt}`, `translation bounded to the support span (${p.tx})`);
        minTx = Math.min(minTx, p.tx); maxTx = Math.max(maxTx, p.tx);
        if (p.heading > 0) rightHead = true; else leftHead = true;
        const half = bmp.w / 2; let bl = 0, br = 0;
        for (let x = 0; x < bmp.w; x++) if (out.data[((bmp.h - 1) * bmp.w + x) * 4 + 3]) (x < half ? bl++ : br++);
        let ol = 0, orr = 0; for (let x = 0; x < bmp.w; x++) if (bmp.data[((bmp.h - 1) * bmp.w + x) * 4 + 3]) (x < half ? ol++ : orr++);
        if (bl < ol) sawL = true; if (br < orr) sawR = true;
      }
      ok(sawL && sawR, `patrol/${prompt}`, 'left and right foot columns are lifted alternately');
      ok(maxTx - minTx >= L2, `patrol/${prompt}`, `walks (range ${maxTx - minTx})`);
      ok(rightHead && leftHead, `patrol/${prompt}`, 'both directions');
      const tiny = planMotion('patrol', bmp, 5, { seed: 4, lo: 0, hi: 1 });
      ok(tiny.tx === 1 || tiny.tx === 0, `patrol/${prompt}`, 'span too small -> no travel');
    }
    // flicker: emitters only; static elsewhere; sparks only into air; capped lamp = no sparks
    {
      const { bmp: fire } = mk('campfire', 2), { bmp: lamp } = mk('street lamp', 2);
      let sparksFire = 0, sparksLamp = 0, pulses = new Set();
      for (let k = 0; k < 60; k++) {
        const fr = flickerFrame(fire, k, 7, { night: true });
        ok(row(fr.bmp, fire.h - 1) === row(fire, fire.h - 1), 'flicker/campfire', 'bottom (logs) untouched');
        let Lmax = 0; for (let i = 0; i < fire.w * fire.h; i++) if (fire.data[i * 4 + 3]) Lmax = Math.max(Lmax, 0.299 * fire.data[i * 4] + 0.587 * fire.data[i * 4 + 1] + 0.114 * fire.data[i * 4 + 2]);
        let bad = 0;
        for (let i = 0; i < fire.w * fire.h; i++) {
          if (!fire.data[i * 4 + 3]) { if (fr.bmp.data[i * 4 + 3]) bad++; continue; }
          const Lp = 0.299 * fire.data[i * 4] + 0.587 * fire.data[i * 4 + 1] + 0.114 * fire.data[i * 4 + 2];
          const changed = fr.bmp.data[i * 4] !== fire.data[i * 4] || fr.bmp.data[i * 4 + 1] !== fire.data[i * 4 + 1] || fr.bmp.data[i * 4 + 2] !== fire.data[i * 4 + 2];
          if (changed && Lp < 0.78 * Lmax) bad++;
        }
        ok(bad === 0, 'flicker/campfire', `only emitter pixels (L >= .78 Lmax) change, no pixel appears/disappears (k=${k})`);
        pulses.add(fr.bmp.data.join(','));
        for (const e of fr.extras) {
          const inside = e.x >= 0 && e.x < fire.w && e.y >= 0 && e.y < fire.h;
          ok(!inside || fire.data[(e.y * fire.w + e.x) * 4 + 3] === 0, 'flicker/campfire', 'extras only in transparent pixels');
          if (e.spark) sparksFire++;
        }
        const fl = flickerFrame(lamp, k, 7, { night: true });
        sparksLamp += fl.extras.filter((e) => e.spark).length;
      }
      ok(sparksFire > 0, 'flicker/campfire', `open flame spawns sparks (${sparksFire})`);
      ok(sparksLamp === 0, 'flicker/lamp', 'hooded lamp: pulse + halo only, no sparks');
      ok(flickerFrame(lamp, 3, 7, { night: true }).extras.some((e) => e.halo), 'flicker/lamp', 'halo present');
      ok(pulses.size >= 2, 'flicker/campfire', 'luminance pulses');
      const dark = { w: 8, h: 8, data: new Uint8ClampedArray(8 * 8 * 4) }; for (let i = 0; i < 64; i++) dark.data.set([90, 60, 30, 255], i * 4);
      ok(flickerFrame(dark, 1, 1).emitters === 0, 'flicker/dark', 'no emitter below L 180 -> nothing glows');
      const a = flickerFrame(fire, 9, 7, {}), b = flickerFrame(fire, 9, 7, {});
      ok(JSON.stringify(a.extras) === JSON.stringify(b.extras) && same(a.bmp, b.bmp), 'flicker/campfire', 'deterministic');
    }
    // micro-sprite protection
    {
      const sp = spriteOf('orange cat');
      const micro = buildBitmap(sp, 7, 6);
      for (const a of ['breathe', 'sway']) for (let k = 0; k < 12; k++) ok(planMotion(a, micro, k, { seed: 2 }).disp === null, `micro/${a}`, 'no internal shear/squash below trimH 8');
      ok(planMotion('patrol', micro, 3, { seed: 2, lo: -8, hi: 8 }).disp === null, 'micro/patrol', 'no foot lift on a micro-sprite');
      let ty = 0; for (let k = 0; k < 12; k++) ty += Math.abs(planMotion('bob', micro, k, { seed: 2 }).ty);
      ok(ty > 0, 'micro/bob', 'rigid heave still applies');
      const tall = buildBitmap(sp, 26, 26);
      ok(Array.from({ length: 12 }, (_, k) => planMotion('breathe', tall, k, { seed: 2 }).disp).some(Boolean), 'micro/breathe', 'full-size sprite still breathes');
    }
  }

  // ------------------------------------------------------------------ kinematic inheritance through the real solver
  {
    const mkScene = async (txt) => { const r = await compileSceneText(txt, { seed: 1 }); return { r, items: L.layout(r.spec) }; };
    // 1. rigid chest on a bobbing ship; living cat on the same ship; 3-level nesting
    const { r, items } = await mkScene('layer sky: sky\nlayer water: ocean\nobj ship: side-view wooden ship [large] ~bob\nobj chest: wooden treasure chest [tiny] ~none\nobj cat: orange cat [tiny] ~breathe\nrel ship on water\nrel chest on ship\nrel cat on ship');
    const byId = new Map(items.map((i) => [i.id, i]));
    const ship = byId.get('ship');
    ok(r.spec.objects.find((o) => o.id === 'ship').anim === 'bob' && r.spec.objects.find((o) => o.id === 'chest').anim === 'none', 'kinematics/compile', 'anims in the spec');
    const baseOf = (it) => buildBitmap(it.sprite, it.trimW, it.trimH, !!it.useHalfSprite, false);
    let moves = 0;
    const sig = [];
    for (let k = 0; k < 36; k++) {
      const fr = computeFrame(items, k, {});
      const fs = fr.get('ship'), fc = fr.get('chest'), fk = fr.get('cat');
      if (fs.oy !== 0) moves++;
      for (const [id, f] of [['chest', fc], ['cat', fk]]) {
        const it = byId.get(id);
        // the host's displacement at the child's contact point, measured on the host's actual drawn bitmap (independent of the plan)
        const px = typeof it.px === 'number' ? it.px : 5;
        const lx = Math.max(0, Math.min(ship.trimW - 1, it.xBox + Math.max(0, Math.min(it.trimW - 1, Math.round((px / 10) * it.trimW))) - ship.xBox));
        const ly = Math.max(0, Math.min(ship.trimH - 1, it.yBox + it.trimH - ship.yBox));
        const hb = baseOf(ship);
        const topOf = (bm, x) => { for (let y = 0; y < bm.h; y++) if (bm.data[(y * bm.w + x) * 4 + 3]) return y; return -1; };
        const hostDy = topOf(fs.bmp, lx) - topOf(hb, lx);       // displacement of the host's surface at the contact column, from its drawn pixels
        ok(f.carrier.y === fs.oy + hostDy && f.carrier.x === fs.ox, 'kinematics/lockstep', `${id} carried by the displacement measured on the host's drawn pixels (k=${k}): carrier ${f.carrier.y}, host oy ${fs.oy} + column dy ${hostDy}`);
        ok(f.carrier.y === fs.oy + (fs.plan.disp ? fs.plan.disp(lx, ly)[1] : 0) && f.carrier.x === fs.ox, 'kinematics/lockstep', `${id}: x/y carrier = host total + field at contact`);
        // drawn child base row relative to the host's drawn surface at the contact column is constant over time
        sig.push([id, k, (it.yBox + f.oy + it.trimH) - (ship.yBox + fs.oy + (fs.plan.disp ? fs.plan.disp(lx, ly)[1] : 0) + ly)]);
      }
      // rigid cargo: its bitmap is NOT deformed; zero own motion
      ok(same2(fc.bmp, baseOf(byId.get('chest'))) && fc.own.tx === 0 && fc.own.ty === 0 && fc.oy === fc.carrier.y, 'kinematics/rigid', 'none child: no intrinsic deformation, own motion (0,0), pure carrier');
      // living passenger: carrier + own breathing on top
      ok(fk.oy === fk.carrier.y + fk.own.ty && fk.own.ty === 0, 'kinematics/living', 'breathing child adds only deformation on top of the carrier');
      // determinism
      const again = computeFrame(items, k, {});
      ok(['ship', 'chest', 'cat'].every((id) => again.get(id).ox === fr.get(id).ox && again.get(id).oy === fr.get(id).oy && same2(again.get(id).bmp, fr.get(id).bmp)), 'kinematics/determinism', `frame ${k} reproducible`);
      ok(same2(computeFrame(items, k + 12, {}).get('ship').bmp, fs.bmp) && computeFrame(items, k + 12, {}).get('ship').oy === fs.oy, 'kinematics/cycle', '12-tick cycle');
    }
    ok(moves >= 12, 'kinematics/ship', `ship heaves (${moves}/36 frames displaced)`);
    for (const id of ['chest', 'cat']) { const ds = new Set(sig.filter((s) => s[0] === id).map((s) => s[2])); ok(ds.size === 1, 'kinematics/lockstep', `${id}: base row keeps a constant offset from the host surface (${[...ds]})`); }
    function same2(a, b) { return a.w === b.w && a.h === b.h && a.data.every((v, i) => v === b.data[i]); }
    // 2. hanging lantern under a swaying tree: swings with the canopy displacement at its contact row (manual anchor ry=3 on the canopy)
    const spec2 = { bands: [{ id: 'ground', y_end: 10, prim: 'speckle', colors: ['#7bb661', '#5a9443'], sink: 1, reflect: 0 }], objects: [
      { id: 'tree', prompt: 'pine tree', band: 'ground', x: 5, d: 6, size: 4, seed: 3, anim: 'sway' },
      { id: 'lamp', prompt: 'street lamp', parent: 'tree', rel: 'hang', rx: 5, ry: 3.2, px: 5, py: 0.6, size: 1, seed: 4, anim: 'flicker' }] };
    const it2 = L.layout(spec2);
    const br = it2.find((i) => i.id === 'tree'), lp = it2.find((i) => i.id === 'lamp');
    const seen = new Set();
    for (let k = 0; k < 24; k++) {
      const fr = computeFrame(it2, k, {});
      const fb = fr.get('tree'), fl = fr.get('lamp');
      const lx = Math.max(0, Math.min(br.trimW - 1, lp.xBox + Math.round((lp.px / 10) * lp.trimW) - br.xBox)), ly = Math.max(0, Math.min(br.trimH - 1, lp.yBox - 1 - br.yBox));
      ok(fl.carrier.x === fb.ox + fb.plan.disp(lx, ly)[0], 'kinematics/hang', 'hanging child follows the tree displacement at its contact row');
      seen.add(fl.carrier.x);
      ok(fl.anim === 'flicker' && fl.own.tx === 0 && fl.own.ty === 0, 'kinematics/hang', 'flicker is colour only: no own translation');
    }
    ok(seen.size >= 2, 'kinematics/hang', `lantern actually swings (carrier x values ${[...seen]})`);
    // 3. patrol child bounded to its host span; faces pins the heading
    const r3 = await mkScene('layer sky: sky\nlayer water: ocean\nobj ship: side-view wooden ship [large] ~none\nobj cat: orange cat [tiny] ~patrol\nrel ship on water\nrel cat on ship');
    const sh3 = r3.items.find((i) => i.id === 'ship'), ct = r3.items.find((i) => i.id === 'cat');
    for (let k = 0; k < 160; k++) { const f = computeFrame(r3.items, k, {}).get('cat'); const x = ct.xBox + f.ox; ok(x >= sh3.xBox - 0 && x + ct.trimW <= sh3.xBox + sh3.trimW + 0, 'kinematics/patrol-bounds', `child stays on the host span (k=${k}, x=${x}, host ${sh3.xBox}..${sh3.xBox + sh3.trimW})`); }
    const r4 = await mkScene('layer ground: grass\nobj knight: side-view knight with sword [small] ~patrol\nobj dragon: red dragon [large] ~none\nrel knight faces dragon');
    const kn = r4.items.find((i) => i.id === 'knight');
    const flips = new Set(), xs = new Set();
    for (let k = 0; k < 80; k++) { const f = computeFrame(r4.items, k, {}).get('knight'); flips.add(f.flipX); xs.add(f.ox); }
    ok(flips.size === 1 && xs.size === 1, 'faces/patrol', 'a facing constraint pins the heading: marches in place instead of turning away');
    const r5 = await mkScene('layer ground: grass\nobj knight: side-view knight with sword [small] ~patrol');
    const flips5 = new Set(); for (let k = 0; k < 160; k++) flips5.add(computeFrame(r5.items, k, {}).get('knight').flipX);
    ok(flips5.size === 2, 'patrol/flip', 'free patrol flips on the return leg');
    // bob on a non-water band degrades to a still sprite
    const spec = { bands: [{ id: 'ground', y_end: 10, prim: 'speckle', colors: ['#888888', '#999999'], sink: 1, reflect: 0 }], objects: [{ id: 'b', prompt: 'white sailboat', band: 'ground', x: 5, d: 5, size: 3, seed: 1, anim: 'bob' }] };
    const it6 = L.layout(spec);
    ok([...Array(12).keys()].every((k) => computeFrame(it6, k, {}).get('b').oy === 0), 'bob/land', 'bob on land does not move');
    // whole-pilot style sweep: every frame of every animated scene keeps every pinned pivot and never throws
    let frames = 0;
    for (const txt of [
      'layer sky: sky\nlayer ground: sand\nobj camel: camel [medium] ~patrol\nobj fire: campfire [small] ~flicker\nobj cactus: green cactus [small] ~sway\nobj chest: wooden treasure chest [small] ~none\nrel fire next_to chest',
      'layer sky: sky\nlayer water: lake\nobj boat: white sailboat [medium] ~bob\nobj cat: orange cat [tiny] ~breathe\nrel boat on water\nrel cat on boat',
    ]) {
      const s = await mkScene(txt);
      for (let k = 0; k < 24; k++) { const fr = computeFrame(s.items, k, { time: 'night' }); frames++; for (const it of s.items) { const f = fr.get(it.id); ok(f && f.bmp.w - 2 * (f.bmp.padX || 0) === it.trimW && f.bmp.h === it.trimH && Number.isFinite(f.ox) && Number.isFinite(f.oy), 'sweep', `${it.id} frame ${k} sane`); } }
    }
    ok(frames === 48, 'sweep', 'frames rendered');
    // weather particles are deterministic and stay inside the canvas
    for (const wx of ['rain', 'snow', 'storm']) {
      const a = new Uint8ClampedArray(W * H * 4).fill(10), b = new Uint8ClampedArray(W * H * 4).fill(10), c = new Uint8ClampedArray(W * H * 4).fill(10);
      drawWeather(a, W, H, wx, 5, 3); drawWeather(b, W, H, wx, 5, 3); drawWeather(c, W, H, wx, 6, 3);
      ok(a.every((v, i) => v === b[i]) && a.some((v, i) => v !== c[i]) && a.some((v) => v !== 10), `weather/${wx}`, 'deterministic per seed+tick, animates');
    }
    const clr = new Uint8ClampedArray(W * H * 4).fill(10); drawWeather(clr, W, H, 'clear', 5, 3); ok(clr.every((v) => v === 10), 'weather/clear', 'clear draws nothing');
  }

  // ------------------------------------------------------------------ v4 constrained grammar (character machine with a toy tokenizer)
  {
    const toks = [...Array(95)].map((_, i) => String.fromCharCode(32 + i)).concat(['\n', '<eos>']);
    const vocab = ['sky', 'hill', 'sand', 'dune', 'knight', 'side-view', 'sword', 'with', 'castle', 'grass', 'cat', 'boat', 'city', 'building'];
    const v4 = new Tables(toks, vocab, toks.length - 1, 'v4'), v3 = new Tables(toks, vocab, toks.length - 1);
    const walk = (t, text) => { let st = t.INIT; for (let i = 0; i < text.length; i++) { st = t.step(st, text[i]); if (st === null) return { ok: false, at: i, ctx: text.slice(Math.max(0, i - 24), i + 1) }; } return { ok: true, eos: t.eosOk(st) }; };
    const HDR = 'setting: desert | time: day | weather: clear\n';
    const good = HDR + 'layer sky: sky\nlayer far: sand dune ~rolling\nlayer ground: grass\nobj knight: side-view knight with sword [small] ~breathe\nobj castle: castle [huge] ~none\nrel knight faces castle\nrel castle on far\nrel knight left_of castle\n';
    ok(walk(v4, good).ok && walk(v4, good).eos, 'v4/grammar', 'full v4 sample accepted, EOS legal at the end');
    ok(walk(v4, HDR + 'obj c: cat [tiny] ~none').eos, 'v4/grammar', 'EOS right after the last anim word');
    ok(!walk(v4, HDR + 'obj c: cat [tiny]\n').ok, 'v4/grammar', '~anim is required on obj lines');
    ok(!walk(v4, HDR + 'obj c: cat [tiny] ~wiggle').ok, 'v4/grammar', 'anim is a closed set');
    ok(!walk(v4, HDR + 'layer far: hill\n').ok, 'v4/grammar', '~shape required on far');
    ok(!walk(v4, HDR + 'layer far: hill ~wavy').ok, 'v4/grammar', 'shape is a closed set');
    ok(!walk(v4, HDR + 'layer sky: sky ~flat\n').ok, 'v4/grammar', '~shape forbidden on other layers');
    ok(walk(v4, HDR + 'layer far: city building hill ~blocky\n').ok, 'v4/grammar', '3 layer words + shape');
    ok(walk(v4, HDR + 'layer far: city building ~blocky\n').ok, 'v4/grammar', 'far layer: words then ~shape then newline');
    ok(!walk(v4, HDR + 'obj a: cat [tiny] ~none\nobj b: cat [tiny] ~none\nrel a right_of b\n').ok && !walk(v4, HDR + 'obj a: cat [tiny] ~none\nobj b: cat [tiny] ~none\nrel a in_front_of b\n').ok, 'v4/grammar', 'right_of / in_front_of are not in the v4 relation set');
    ok(walk(v4, HDR + 'obj a: cat [tiny] ~none\nobj b: cat [tiny] ~none\nrel a faces b\n').ok, 'v4/grammar', 'faces obj -> obj');
    ok(!walk(v4, HDR + 'layer ground: grass\nobj a: cat [tiny] ~none\nrel a faces ground\n').ok, 'v4/grammar', 'faces never takes a layer target');
    ok(walk(v4, HDR + 'layer far: hill ~flat\nobj a: cat [tiny] ~none\nrel a on far\n').ok, 'v4/grammar', 'rel X on far via the declared far role');
    ok(!walk(v4, HDR + 'obj a: cat [tiny] ~none\nrel a on far\n').ok, 'v4/grammar', 'on far needs `layer far` declared');
    ok(walk(v4, HDR + 'layer sky: sky\nlayer far: hill ~flat\nlayer ground: sand\n').eos, 'v4/grammar', 'layers-only scene: EOS legal after a layer line (>= 1 layer, 0 objs)');
    ok(walk(v4, HDR + 'layer far: hill ~flat').eos, 'v4/grammar', 'EOS right after the shape word');
    ok(!walk(v4, HDR).eos, 'v4/grammar', 'EOS not legal with neither layer nor obj');
    ok(!walk(v3, HDR + 'layer sky: sky\n').eos, 'v3/grammar', 'v3 unchanged: layers-only is not a legal ending');
    ok(!walk(v3, good).ok && !walk(v3, HDR + 'obj c: cat [tiny] ~none\n').ok, 'v3/grammar', 'v3 grammar rejects ~tokens');
    ok(walk(v3, HDR + 'layer sky: sky\nobj knight: side-view knight [small]\nobj b: cat [tiny]\nrel b right_of knight\nrel b in_front_of knight\n').ok, 'v3/grammar', 'v3 grammar still takes right_of / in_front_of');
    ok(!walk(v3, HDR + 'obj a: cat [tiny]\nobj b: cat [tiny]\nrel a faces b\n').ok, 'v3/grammar', 'v3 grammar has no faces');
    // masks: after "layer far: hill " the only legal continuations are another word start or "~"
    let st = v4.INIT; for (const ch of HDR + 'layer far: hill ') st = v4.step(st, ch);
    const tilde = toks.indexOf('~'), z = toks.indexOf('z'), s = toks.indexOf('s');
    const al = new Set(v4.allowed(st));
    ok(al.has(tilde) && al.has(s) && !al.has(z) && !al.has(toks.length - 1), 'v4/mask', 'mask offers "~" and vocab word starts only');
    st = v4.step(st, '~');
    const al2 = [...v4.allowed(st)].map((i) => toks[i]).sort().join('');
    ok(al2 === 'bfjrs', 'v4/mask', 'after "~" only the first letters of the five shapes: ' + al2);
  }

  // ------------------------------------------------------------------ copies of one object never overlap (static + while patrolling)
  {
    for (const [n, anim] of [[2, 'patrol'], [3, 'patrol'], [2, 'breathe'], [4, 'patrol']]) {
      for (const seed of [1, 2, 3]) {
        const r = await compileSceneText(`layer sky: sky\nlayer ground: sand\nobj camels: camel x${n} [medium] ~${anim}\nobj fire: campfire [small] ~flicker\nrel camels near fire`, { seed });
        const items = L.layout(r.spec);
        const cs = items.filter((i) => String(i.id).startsWith('camels'));
        const sep = (fr) => { let worst = 99; for (let a = 0; a < cs.length; a++) for (let b = a + 1; b < cs.length; b++) {
          const A = cs[a], B = cs[b], ax = A.xBox + (fr ? fr.get(A.id).ox : 0), bx = B.xBox + (fr ? fr.get(B.id).ox : 0);
          const ov = Math.min(ax + A.trimW, bx + B.trimW) - Math.max(ax, bx); worst = Math.min(worst, -ov); } return worst; };
        ok(cs.length === n && sep(null) >= 1, 'copies/static', `camel x${n} seed ${seed}: copies laid out without overlap (gap ${sep(null)})`);
        let w = 99; for (let k = 0; k < 48; k++) w = Math.min(w, sep(computeFrame(items, k, {})));
        ok(w >= 1, 'copies/patrol', `camel x${n} ~${anim} seed ${seed}: copies never overlap over 48 ticks (min gap ${w})`);
      }
    }
  }
}
