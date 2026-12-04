// Run: node webapp/pixel-scene/test_compiler.mjs
// Compiles every pilot output (data/scene_graph/pilot/labels.jsonl) plus edge cases and checks invariants.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadLayout } from './layout_harness.mjs';
import {
  parseSceneGraph, compileScene, estimateRootBoxes, boxOverlapFraction, resolveBands, ROLES, RELATIONS,
  fallbackLayerColors, dominantColorsFromRgba, makeSpriteLayerColors, repairSceneGraph, compileSceneText,
  extractTopProfile, buildHorizonHeightfield, sampleProfile, dominantPalette,
  RELATIONS_V4,
} from './scene_compiler.js';

const here = path.dirname(fileURLToPath(import.meta.url));
// sprite-model vocabulary (AnticPan/mini-pixel-art vocab.json): from the full project when available, else downloaded once from the
// same pinned Hugging Face revision the page uses and cached in node_modules/.cache
async function spriteVocabText() {
  const local = PROJ && path.join(PROJ, 'data/caption_corpora/raw/mini-pixel-art/vocab.json');
  if (local && fs.existsSync(local)) return fs.readFileSync(local, 'utf8');
  const cache = path.resolve(here, '../../node_modules/.cache/mini-pixel-art-vocab.json');
  if (fs.existsSync(cache)) return fs.readFileSync(cache, 'utf8');
  const r = await fetch('https://huggingface.co/AnticPan/mini-pixel-art/resolve/bd954d7888f863e37a6af8846bb523bf6aec214f/vocab.json');
  if (!r.ok) throw new Error(`vocab.json download failed: ${r.status}`);
  const t = await r.text();
  fs.mkdirSync(path.dirname(cache), { recursive: true }); fs.writeFileSync(cache, t);
  return t;
}
// dataset sweeps need the full project (labels are not in the repo): SCENE_PROJECT=/path/to/scene-project npm test
const PROJ = process.env.SCENE_PROJECT ? path.resolve(process.env.SCENE_PROJECT) : null;
const pilot = PROJ ? path.join(PROJ, 'data/scene_graph/pilot/labels.jsonl') : '';
let failures = 0, checks = 0;
const fail = (ctx, msg) => { failures++; if (failures <= 40) console.log(`FAIL [${ctx}] ${msg}`); };
const ok = (cond, ctx, msg) => { checks++; if (!cond) fail(ctx, msg); };

const PRIMS = new Set(['gradient', 'silhouette', 'ripples', 'speckle', 'perspective_grid']);
const HEX = /^#[0-9a-f]{6}$/;

function checkSpec(ctx, graph, res) {
  const { spec, notes, relations } = res;
  ok(!notes.some((n) => /internal error/.test(n.text)), ctx, 'internal error: ' + JSON.stringify(notes));
  // bands
  ok(spec.bands.length >= 2, ctx, 'at least 2 bands');
  let prev = 0;
  spec.bands.forEach((b, i) => {
    ok(PRIMS.has(b.prim), ctx, `prim ${b.prim}`);
    ok(b.colors.length === 2 && b.colors.every((c) => HEX.test(c)), ctx, `colors ${b.colors}`);
    ok(b.y_end > 0 && b.y_end <= 10, ctx, `y_end ${b.y_end}`);
    ok(b.y_end >= prev - 1e-9 || b.prim === 'silhouette', ctx, 'y_end monotone');
    if (b.prim !== 'silhouette') prev = b.y_end;
    ok(ROLES.includes(b.id), ctx, `band id ${b.id}`);
  });
  ok(spec.bands[spec.bands.length - 1].y_end === 10, ctx, 'last band reaches 10');
  ok(new Set(spec.bands.map((b) => b.id)).size === spec.bands.length, ctx, 'unique band ids');
  const bandIds = new Set(spec.bands.map((b) => b.id));
  // instances expected
  const expectIds = [];
  const groupInsts = new Map();
  for (const o of graph.objs) {
    const ids = o.count === 1 ? [o.id] : Array.from({ length: o.count }, (_, k) => `${o.id}_${k + 1}`);
    groupInsts.set(o.id, ids);
    expectIds.push(...ids);
  }
  const byId = new Map(spec.objects.map((o) => [o.id, o]));
  ok(byId.size === spec.objects.length, ctx, 'unique object ids');
  ok(expectIds.length === spec.objects.length && expectIds.every((i) => byId.has(i)), ctx, 'all instances emitted');
  // objects
  for (const o of spec.objects) {
    ok(typeof o.prompt === 'string' && o.prompt.length > 0, ctx, 'prompt');
    ok(o.size >= 1 && o.size <= 5, ctx, 'size');
    ok(Number.isInteger(o.seed), ctx, 'seed');
    if (o.parent) {
      ok(byId.has(o.parent), ctx, `parent ${o.parent} exists`);
      ok(o.rel === 'on' || o.rel === 'hang', ctx, `rel ${o.rel}`);
      ok(!('band' in o), ctx, 'child has no band');
    } else {
      ok(bandIds.has(o.band), ctx, `band ${o.band}`);
      ok(o.x >= 0.4 && o.x <= 9.6 && o.d >= 0 && o.d <= 10, ctx, `x/d range ${o.x},${o.d}`);
    }
  }
  // acyclic + parents before children
  const pos = new Map(spec.objects.map((o, i) => [o.id, i]));
  for (const o of spec.objects) if (o.parent) ok(pos.get(o.parent) < pos.get(o.id), ctx, 'parent before child');
  const rootOf = (id) => { let c = byId.get(id), n = 0; while (c && c.parent && n++ < 50) c = byId.get(c.parent); return c; };
  for (const o of spec.objects) ok(rootOf(o.id) && !rootOf(o.id).parent, ctx, 'parent chain reaches root');
  // inside canvas (estimated boxes)
  const boxes = estimateRootBoxes(spec);
  for (const b of boxes) ok(b.x0 >= 0 && b.x1 <= 192 && b.y0 >= 0 && b.y1 <= 128, ctx, `box ${b.id} out of canvas [${b.x0.toFixed(0)},${b.y0.toFixed(0)},${b.x1.toFixed(0)},${b.y1.toFixed(0)}]`);
  const boxOf = new Map(boxes.map((b) => [b.id, b]));
  // relations: each satisfied or reported
  ok(relations.length === graph.rels.length, ctx, 'relation report length');
  const warnTexts = notes.filter((n) => n.level === 'warn').map((n) => n.text);
  const bands = resolveBands(spec.bands);
  const bandIdx = (id) => bands.filter((b) => !b.isOverlay).findIndex((b) => b.id === id);
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  const rootsOfGroup = (gid) => [...new Set(groupInsts.get(gid).map((i) => rootOf(i).id))].map((i) => byId.get(i));
  graph.rels.forEach((r, i) => {
    const st = relations[i];
    ok(['satisfied', 'dropped', 'unsatisfied'].includes(st.status), ctx, `status ${st.status}`);
    if (st.status !== 'satisfied') {
      ok(warnTexts.some((t) => t.includes(`rel ${r.subj} ${r.rel} ${r.target}`)), ctx, `unreported ${st.status}: ${st.line}`);
      return;
    }
    // independent re-verification of what the compiler claims
    const A = groupInsts.get(r.subj);
    if (!groupInsts.has(r.target)) { // layer target
      const rr = rootsOfGroup(r.subj);
      const si = bandIdx(r.target);
      if (r.rel === 'on' || r.rel === 'in') ok(rr.every((x) => x.band === r.target), ctx, `${st.line}: band`);
      if (r.rel === 'above') ok(rr.every((x) => bandIdx(x.band) < si || (si <= 0 && x.band === r.target && x.d <= 4.5)), ctx, `${st.line}: above`);
      return;
    }
    const Bi = groupInsts.get(r.target);
    if (['on', 'hang', 'in'].includes(r.rel)) {
      if (st.why) return;
      ok(A.every((id) => { const p = byId.get(id).parent; return p && Bi.includes(p); }), ctx, `${st.line}: child not attached to parent`);
      if (r.rel === 'hang') ok(A.every((id) => byId.get(id).rel === 'hang' || !byId.get(id).parent), ctx, `${st.line}: hang rel`);
    } else if (r.rel === 'hold') {
      if (st.why) return;
      ok(Bi.every((id) => { const p = byId.get(id).parent; return p && A.includes(p); }), ctx, `${st.line}: held not attached`);
    } else if (r.rel === 'ride') {
      if (st.why) return;
      ok(A.every((id) => { const p = byId.get(id).parent; return p && Bi.includes(p); }), ctx, `${st.line}: rider not attached`);
    } else if (st.why) {
      return; // trivially satisfied (same root)
    } else {
      const ra = rootsOfGroup(r.subj), rb = rootsOfGroup(r.target);
      const mx = (rs) => mean(rs.map((x) => x.x));
      if (r.rel === 'left_of') ok(mx(ra) < mx(rb), ctx, `${st.line}: x order`);
      if (r.rel === 'right_of') ok(mx(ra) > mx(rb), ctx, `${st.line}: x order`);
      if (r.rel === 'behind') ok(ra.every((a) => rb.every((b) => (a.band === b.band ? a.d < b.d : bandIdx(a.band) < bandIdx(b.band)))), ctx, `${st.line}: depth`);
      if (r.rel === 'in_front_of') ok(ra.every((a) => rb.every((b) => (a.band === b.band ? a.d > b.d : bandIdx(a.band) > bandIdx(b.band)))), ctx, `${st.line}: depth`);
      if (r.rel === 'near' || r.rel === 'next_to') {
        const ba = ra.map((x) => boxOf.get(x.id)), bb = rb.map((x) => boxOf.get(x.id));
        const gapPx = Math.max(0, Math.abs(mean(ba.map((b) => (b.x0 + b.x1) / 2)) - mean(bb.map((b) => (b.x0 + b.x1) / 2))) - (ba[0].w + bb[0].w) / 2);
        ok(gapPx <= 40 + (Math.max(ra.length, rb.length) - 1) * 18, ctx, `${st.line}: not near (gap ${gapPx.toFixed(0)}px)`);
      }
    }
  });
  // unexplained overlap among roots
  const rootRel = new Set();
  for (const r of graph.rels) {
    if (!groupInsts.has(r.target) || !['behind', 'in_front_of', 'under', 'above', 'on', 'in', 'hang', 'hold', 'ride'].includes(r.rel)) continue;
    for (const a of rootsOfGroup(r.subj)) for (const b of rootsOfGroup(r.target)) rootRel.add(a.id < b.id ? `${a.id}|${b.id}` : `${b.id}|${a.id}`);
  }
  const instGroup = new Map();
  for (const [g, ids] of groupInsts) ids.forEach((i) => instGroup.set(i, g));
  for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
    const a = boxes[i], b = boxes[j];
    const key = a.id < b.id ? `${a.id}|${b.id}` : `${b.id}|${a.id}`;
    if (rootRel.has(key)) continue;
    const lim = instGroup.get(a.id) === instGroup.get(b.id) ? 0.3 : 0.15;
    const ov = boxOverlapFraction(a, b);
    const reported = warnTexts.some((t) => t.includes(`"${a.id}"`) && t.includes(`"${b.id}"`) && /crowded/.test(t));
    ok(ov <= lim + 1e-9 || reported, ctx, `unexplained overlap ${a.id}/${b.id} ${(ov * 100).toFixed(0)}%`);
  }
}

// ---------------------------------------------------------------- pilot
const rows = pilot && fs.existsSync(pilot) ? fs.readFileSync(pilot, 'utf8').trim().split('\n').map((l) => JSON.parse(l)) : (console.log('pilot sweep skipped (set SCENE_PROJECT to the full project to run it)'), []);
let parseErrs = 0, nObjs = 0, nRels = 0, statusCount = {};
const t0 = Date.now();
for (const row of rows) {
  const ctx = row.id;
  let graph, res;
  try {
    graph = parseSceneGraph(row.output);
    res = await compileScene(graph, { seed: 1 });
  } catch (e) { fail(ctx, 'threw ' + e.message); continue; }
  parseErrs += graph.errors.length;
  if (graph.errors.length) fail(ctx, 'parse errors on a valid pilot output: ' + JSON.stringify(graph.errors));
  nObjs += res.spec.objects.length; nRels += res.relations.length;
  res.relations.forEach((r) => { statusCount[r.status] = (statusCount[r.status] || 0) + 1; });
  checkSpec(ctx, graph, res);
  // determinism
  const again = await compileScene(parseSceneGraph(row.output), { seed: 1 });
  ok(JSON.stringify(again.spec) === JSON.stringify(res.spec), ctx, 'not deterministic');
  // different seed still valid
  const alt = await compileScene(parseSceneGraph(row.output), { seed: 99 });
  checkSpec(ctx + '@seed99', graph, alt);
}
console.log(`pilot: ${rows.length} scenes, ${nObjs} object instances, ${nRels} relations, status ${JSON.stringify(statusCount)}, ${Date.now() - t0} ms`);

// ---------------------------------------------------------------- edge cases
async function edge(name, text, fn, opts = {}) {
  try {
    const g = parseSceneGraph(text);
    const r = await compileScene(g, opts);
    ok(r && r.spec && Array.isArray(r.spec.bands) && Array.isArray(r.spec.objects), name, 'shape');
    fn && fn(g, r);
    return r;
  } catch (e) { fail(name, 'threw ' + e.message); }
}
await edge('empty', '', (g, r) => ok(r.spec.objects.length === 0, 'empty', 'no objects'));
await edge('none', 'none', (g, r) => ok(g.none && r.spec.objects.length === 0 && r.spec.bands.length === 2, 'none', 'backdrop only'));
await edge('garbage', '%%%\nlayer lava: red\nobj : x\nrel a b\nobj cat: cat\nrel cat flies dog\nrel cat on nothing\nfoo', (g, r) => {
  ok(g.errors.length >= 5 && g.objs.length === 1, 'garbage', `errors reported (${g.errors.length})`);
  ok(r.notes.some((n) => /unknown layer role/.test(n.text)), 'garbage', 'surfaced as warnings');
});
await edge('non-string', null, (g, r) => ok(r.spec.objects.length === 0, 'null', 'ok'));
await edge('cycle-left', 'obj a: cat\nobj b: dog\nobj c: bird\nrel a left_of b\nrel b left_of c\nrel c left_of a', (g, r) => {
  ok(r.relations.filter((x) => x.status === 'dropped').length === 1, 'cycle-left', 'one dropped');
  const x = Object.fromEntries(r.spec.objects.map((o) => [o.id, o.x]));
  ok(x.a < x.b && x.b < x.c, 'cycle-left', 'order kept');
});
await edge('contradict', 'obj a: cat\nobj b: dog\nrel a left_of b\nrel a right_of b', (g, r) => ok(r.relations[1].status === 'dropped' && r.notes.some((n) => /contradicts/.test(n.text)), 'contradict', 'dropped+note'));
await edge('behind-cycle', 'obj a: cat\nobj b: dog\nrel a behind b\nrel b behind a', (g, r) => ok(r.relations[1].status === 'dropped', 'behind-cycle', 'dropped'));
await edge('attach-cycle', 'obj a: box\nobj b: cat\nrel a on b\nrel b on a', (g, r) => {
  ok(r.relations[1].status === 'dropped', 'attach-cycle', 'dropped');
  ok(r.spec.objects.filter((o) => !o.parent).length === 1, 'attach-cycle', 'one root');
});
await edge('two-parents', 'obj a: cat\nobj b: sofa\nobj c: table\nrel a on b\nrel a on c', (g, r) => {
  ok(r.spec.objects.find((o) => o.id === 'a').parent === 'b', 'two-parents', 'first kept');
  ok(r.relations.every((x) => x.status === 'satisfied'), 'two-parents', 'second treated as proximity');
});
await edge('hold-ride', 'layer ground: grass\nobj m: man\nobj h: horse\nobj s: sword\nrel m ride h\nrel m hold s', (g, r) => {
  const o = Object.fromEntries(r.spec.objects.map((x) => [x.id, x]));
  ok(o.m.parent === 'h' && o.s.parent === 'm' && typeof o.s.rx === 'number', 'hold-ride', 'attached');
});
await edge('count-spread', 'obj t: tree [medium]\nobj b: bird x3 [tiny]\nrel b on t', (g, r) => {
  const kids = r.spec.objects.filter((o) => o.parent);
  ok(kids.length === 3 && kids.every((o) => o.parent === 't' && o.rel === 'on' && o.size === 1), 'count-spread', 'three tiny children on the tree');
});
await edge('layer-infer', 'obj boat: boat\nobj bird: bird\nrel boat on water\nrel bird above sky', (g, r) => {
  const ids = r.spec.bands.map((b) => b.id);
  ok(ids.includes('water') && ids.includes('sky'), 'layer-infer', 'inferred ' + ids);
  ok(r.spec.objects.find((o) => o.id === 'boat').band === 'water', 'layer-infer', 'boat in water');
});
await edge('indoor-infer', 'obj cat: cat\nrel cat on floor', (g, r) => {
  const ids = r.spec.bands.map((b) => b.id);
  ok(ids.join() === 'wall,floor', 'indoor-infer', 'wall+floor ' + ids);
});
await edge('outdoor-default', 'obj cat: cat', (g, r) => ok(r.spec.bands.map((b) => b.id).join() === 'sky,ground', 'outdoor-default', 'sky+ground'));
await edge('far-overlay', 'layer sky: blue sky\nlayer far: mountains\nlayer ground: grass\nobj h: house', (g, r) => {
  const rb = resolveBands(r.spec.bands);
  ok(rb.find((b) => b.id === 'far').isOverlay, 'far-overlay', 'silhouette overlays horizon');
});
await edge('crowd', 'layer ground: grass\nobj f: red flower x9\nobj p: person x5\nobj t: tree x3', (g, r) => {
  const boxes = estimateRootBoxes(r.spec);
  ok(boxes.every((b) => b.x0 >= 0 && b.x1 <= 192), 'crowd', 'inside canvas');
});
await edge('too-many-lines', Array.from({ length: 20 }, (_, i) => `obj o${i}: cat`).join('\n'), (g) => ok(g.objs.length === 12, 'too-many', 'capped'));
// tinting
{
  const day = await compileScene(parseSceneGraph('time: day\nlayer sky: blue sky\nobj a: cat'));
  const night = await compileScene(parseSceneGraph('time: night\nlayer sky: blue sky\nobj a: cat'));
  const fog = await compileScene(parseSceneGraph('weather: fog\nlayer sky: blue sky\nobj a: cat'));
  const L = (h) => { const n = parseInt(h.slice(1), 16); return ((n >> 16) * 0.2126 + ((n >> 8) & 255) * 0.7152 + (n & 255) * 0.0722); };
  const sat = (h) => { const n = parseInt(h.slice(1), 16), c = [n >> 16, (n >> 8) & 255, n & 255]; return Math.max(...c) - Math.min(...c); };
  ok(L(night.spec.bands[0].colors[1]) < L(day.spec.bands[0].colors[1]) * 0.6, 'tint', 'night darkens');
  ok(sat(fog.spec.bands[0].colors[0]) < sat(day.spec.bands[0].colors[0]) * 0.7, 'tint', 'fog desaturates');
}
// colour hook: custom, async, failing, tinted passthrough
{
  let called = [];
  const r1 = await compileScene(parseSceneGraph('time: dusk\nlayer sky: red sky\nobj a: cat'), { getLayerColors: async (w, role, t, wx) => { called.push([w, role, t, wx]); return ['#102030', '#a0b0c0']; } });
  ok(called.length === r1.spec.bands.length && called[0][0] === 'red sky' && called[0][2] === 'dusk', 'hook', 'hook called with words/role/time/weather');
  const r2 = await compileScene(parseSceneGraph('layer sky: red sky\nobj a: cat'), { getLayerColors: async () => { throw new Error('boom'); } });
  ok(r2.spec.bands.length === 2 && r2.notes.some((n) => /colour hook failed/.test(n.text)), 'hook', 'failure falls back');
  const r3 = await compileScene(parseSceneGraph('time: night\nlayer sky: sky\nobj a: cat'), { getLayerColors: async () => ({ colors: ['#010203', '#040506'], tinted: true }) });
  ok(r3.spec.bands[0].colors[0] === '#010203' || r3.spec.bands[0].colors[1] !== '#040506', 'hook', 'tinted flag honoured');
  // sprite hook with a fake engine
  const rgba = new Uint8ClampedArray(16 * 16 * 4);
  for (let i = 0; i < 256; i++) { const k = i * 4; const c = i % 3 === 0 ? [200, 30, 30] : [30, 200, 30]; rgba.set([...c, 255], k); }
  const dom = dominantColorsFromRgba(rgba);
  ok(dom && dom.length === 2 && dom[0] !== dom[1], 'sprite', 'dominant colours');
  const fake = { session: {}, generateSprite: async () => ({ rgba }) };
  const hooked = await makeSpriteLayerColors(fake)('red grass', 'ground', 'day', 'clear');
  ok(hooked.length === 2 && hooked[0] === dom[0], 'sprite', 'sprite hook returns dominant colours');
  const noModel = await makeSpriteLayerColors({ session: null })('green grass', 'ground', 'day', 'clear');
  ok(JSON.stringify(noModel) === JSON.stringify(fallbackLayerColors('green grass', 'ground')), 'sprite', 'no model -> fallback');
}

// ================================================================ v3 sizes
await edge('v3-parse', 'obj cats: orange cat x2 [tiny]\nobj a: castle [huge]\nobj b: cup [TINY]\nobj c: dog [small] x3\nobj d: sofa [3]\nobj e: hat [big]\nobj f: tree', (g, r) => {
  const o = Object.fromEntries(g.objs.map((x) => [x.id, x]));
  ok(o.cats.size === 1 && o.cats.count === 2 && o.cats.caption === 'orange cat', 'v3-parse', 'x2 [tiny]');
  ok(o.a.size === 5 && o.b.size === 1 && o.c.size === 2 && o.c.count === 3 && o.c.caption === 'dog', 'v3-parse', 'huge/upper-case/[size] xN');
  ok(o.d.size === 3, 'v3-parse', 'numeric size');
  ok(o.e.size === null && o.e.caption === 'hat' && g.errors.some((e) => /unknown size class/.test(e.reason)), 'v3-parse', 'unknown class reported, caption cleaned');
  ok(o.f.size === null && g.errors.length === 1, 'v3-parse', 'missing size is not a parse error');
  const sp = Object.fromEntries(r.spec.objects.map((x) => [x.id, x]));
  ok(sp.a.size === 5 && sp.cats_1.size === 1 && sp.cats_2.size === 1 && sp.d.size === 3 && sp.c_3.size === 2, 'v3-parse', 'sizes passed through to the spec');
  ok(r.notes.some((n) => /no size class on 2 object/.test(n.text)), 'v3-parse', 'one note for the fallback sizes');
});
await edge('v3-missing', 'obj a: cat\nobj b: sofa\nrel a on b', (g, r) => {
  ok(r.spec.objects.every((o) => o.size >= 1 && o.size <= 5), 'v3-missing', 'fallback sizes valid');
  ok(r.notes.some((n) => /generic fallback size rule/.test(n.text)), 'v3-missing', 'noted');
});
await edge('v3-mixed', 'obj a: cat [huge]\nobj b: sofa\nobj c: lamp [tiny]', (g, r) => {
  const sp = Object.fromEntries(r.spec.objects.map((x) => [x.id, x]));
  ok(sp.a.size === 5 && sp.c.size === 1 && sp.b.size >= 1, 'v3-mixed', 'given sizes win, missing falls back');
});
{ // the pilot set again with a v3 size on every obj line (deterministic per id)
  const CLS = ['tiny', 'small', 'medium', 'large', 'huge'];
  let n3 = 0;
  for (const row of rows) {
    const txt = row.output.split('\n').map((l) => (l.startsWith('obj ') ? `${l} [${CLS[(l.length * 7 + l.charCodeAt(5)) % 5]}]` : l)).join('\n');
    const graph = parseSceneGraph(txt);
    const res = await compileScene(graph, { seed: 3 });
    n3++;
    ok(graph.errors.length === 0 && graph.objs.every((o) => Number.isInteger(o.size)), row.id + '@v3', 'v3 parse clean');
    ok(!res.notes.some((x) => /no size class/.test(x.text)), row.id + '@v3', 'no fallback note when all sizes given');
    const expect = new Map(graph.objs.map((o) => [o.id, o.size]));
    ok(res.spec.objects.every((o) => expect.get(o.id.replace(/_\d+$/, '')) === o.size || expect.get(o.id) === o.size), row.id + '@v3', 'size passthrough');
    checkSpec(row.id + '@v3', graph, res);
  }
  console.log(`v3 pilot variants: ${n3}`);
}

// ================================================================ layout (real solver from index.html, fallback sprites)
const L = loadLayout();
const GAPPX = 1;
const rho = L.maxChildToParentWidthRatio;
function layoutCheck(name, spec, { allowOver = false, settings = {} } = {}) {
  const items = L.layout(spec, settings);
  const byId = new Map(items.map((i) => [i.id, i]));
  ok(items.length === spec.objects.length, name, `all ${spec.objects.length} objects solved (got ${items.length})`);
  const kidsOf = new Map();
  for (const it of items) if (it.isChild) { if (!kidsOf.has(it.parent.id)) kidsOf.set(it.parent.id, []); kidsOf.get(it.parent.id).push(it); }
  for (const [pid, kids] of kidsOf) {
    const parent = byId.get(pid);
    const span = parent.sprite.supportSpanPx * parent.scale;
    for (const kind of ['on', 'hang']) {
      const set = kids.filter((k) => k.rel === kind && k.contactMethod !== 'Manual Override');
      if (!set.length) continue;
      const over = set.some((k) => k.scaleRule === 'Over Capacity');
      if (!allowOver) ok(!over, name, `${pid}: capacity exceeded even at 0.5x`);
      const use = set.reduce((s, k, i) => s + (k.trimW + (i < set.length - 1 ? GAPPX : 0)) / rho(Math.max(0, parent.sizeClass - k.sizeClass)), 0);
      if (!over) ok(use <= span * 1.12 + 1e-6, name, `${pid}/${kind}: combined width use ${use.toFixed(1)} > span ${span.toFixed(1)}`);
      // siblings do not overlap horizontally and stay on the parent
      const sorted = [...set].sort((a, b) => a.xBox - b.xBox);
      for (let i = 1; i < sorted.length; i++) ok(sorted[i].xBox >= sorted[i - 1].xBox + sorted[i - 1].trimW, name, `${pid}: siblings ${sorted[i - 1].id}/${sorted[i].id} overlap`);
      if (set.length > 1 && !over) for (const k of set) ok(k.xBox >= parent.xBox - 1 && k.xBox + k.trimW <= parent.xBox + parent.trimW + 1, name, `${pid}: ${k.id} outside the parent box`);
    }
  }
  return { items, byId, kidsOf };
}
async function layoutCase(name, text, fn, opts) {
  const res = await compileScene(parseSceneGraph(text), { seed: 1 });
  const out = layoutCheck(name, res.spec, opts);
  fn && fn(out, res);
}
await layoutCase('layout/one-child', 'layer wall: wall\nlayer floor: floor\nobj sofa: red sofa [medium]\nobj cat: orange cat [tiny]\nrel cat on sofa', ({ byId }) => {
  ok(byId.get('cat').scale >= 1 && byId.get('cat').rel === 'on', 'layout/one-child', 'cat on sofa');
});
await layoutCase('layout/multi-child', 'layer wall: wall\nlayer floor: floor\nobj sofa: red sofa [medium]\nobj cat: orange cat [tiny]\nobj plant: potted plant [small]\nobj lamp: floor lamp [small]\nrel cat on sofa\nrel plant on sofa\nrel lamp on sofa', ({ byId }) => {
  const xs = ['cat', 'plant', 'lamp'].map((i) => byId.get(i).xBox);
  ok(new Set(xs).size === 3, 'layout/multi-child', 'children spread, not stacked: ' + xs);
});
await layoutCase('layout/xN-on-parent', 'layer wall: wall\nlayer floor: floor\nobj sofa: red sofa [medium]\nobj cats: orange cat x2 [tiny]\nrel cats on sofa', ({ byId, kidsOf }) => {
  const k = kidsOf.get('sofa');
  ok(k.length === 2 && k[0].xBox !== k[1].xBox, 'layout/xN-on-parent', 'two cats side by side');
  ok(byId.get('sofa').scaleRule.includes('Inflated'), 'layout/xN-on-parent', 'host inflated to hold both: ' + byId.get('sofa').scaleRule);
});
await layoutCase('layout/xN-three', 'layer wall: wall\nlayer floor: floor\nobj sofa: red sofa [medium]\nobj cats: orange cat x3 [tiny]\nrel cats on sofa', ({ kidsOf }) => {
  ok(kidsOf.get('sofa').length === 3, 'layout/xN-three', 'three children fit via 0.5x micro-sprites or inflation');
});
await layoutCase('layout/xN-overload', 'layer sky: sky\nlayer ground: grass\nobj house: wooden house [large]\nobj crabs: red crab x5 [tiny]\nrel crabs on house', ({ kidsOf }) => {
  const k = kidsOf.get('house');
  ok(k.length === 5 && k.every((c) => c.scaleRule === 'Over Capacity' && c.useHalfSprite), 'layout/xN-overload', 'impossible load is flagged and uses 0.5x');
  ok(new Set(k.map((c) => c.xBox)).size === 5, 'layout/xN-overload', 'still laid out in distinct slots');
}, { allowOver: true });
await layoutCase('layout/hang-siblings', 'layer wall: wall\nlayer floor: floor\nobj branch: tree branch [medium]\nobj cats: orange cat x2 [tiny]\nrel cats hang branch\nrel branch on wall', ({ kidsOf }) => {
  ok(kidsOf.get('branch').every((k) => k.rel === 'hang'), 'layout/hang-siblings', 'hang relation kept');
});
await layoutCase('layout/3-level', 'layer sky: sky\nlayer water: ocean\nobj ship: side-view wooden ship [large]\nobj table: wooden table [medium]\nobj cup: red cup [tiny]\nrel ship on water\nrel table on ship\nrel cup on table', ({ byId }) => {
  const ship = byId.get('ship'), table = byId.get('table'), cup = byId.get('cup');
  ok(table.hierarchyDepth === 1 && cup.hierarchyDepth === 2, 'layout/3-level', 'depths');
  ok(table.trimW <= rho(ship.sizeClass - table.sizeClass) * ship.sprite.supportSpanPx * ship.scale * 1.12 + 1, 'layout/3-level', 'mid-level fits its host');
  ok(cup.trimW <= rho(table.sizeClass - cup.sizeClass) * table.sprite.supportSpanPx * table.scale * 1.12 + 1, 'layout/3-level', 'leaf fits the mid-level host');
  ok(table.scale >= 2 || /Fit|Inflated/.test(table.scaleRule), 'layout/3-level', 'mid-level scale decided by capacity: ' + table.scaleRule + ' ' + table.scale);
});
await layoutCase('layout/far-capped', 'layer sky: sky\nlayer water: ocean\nlayer ground: sand\nobj boat: white sailboat [medium]\nobj house: wooden house [large]\nobj cat: orange cat [tiny]\nrel boat on water\nrel boat behind house\nrel house on ground\nrel cat on boat', ({ byId }) => {
  const boat = byId.get('boat'), house = byId.get('house'), cat = byId.get('cat');
  ok(house.yFoot > boat.yFoot + 10, 'layout/far-capped', 'house is the nearer object');
  ok(/Capped by FG/.test(boat.scaleRule), 'layout/far-capped', 'far boat capped by the foreground house: ' + boat.scaleRule);
  ok(cat.useHalfSprite && cat.scale === 0.5 && /0\.5/.test(cat.scaleRule), 'layout/far-capped', '0.5x fallback for the cat: ' + cat.scale + ' ' + cat.scaleRule);
  ok(cat.trimW < boat.trimW * 0.5, 'layout/far-capped', 'cat narrower than half the boat');
});
await layoutCase('layout/missing-size', 'layer wall: wall\nlayer floor: floor\nobj sofa: red sofa\nobj cat: orange cat\nrel cat on sofa', ({ items }) => ok(items.length === 2, 'layout/missing-size', 'fallback sizes lay out fine'));
{ // rel is inferred from the relation, never from the caption
  const spec = { bands: [{ id: 'floor', y_end: 10, prim: 'speckle', colors: ['#888888', '#999999'], sink: 0, reflect: 0 }], objects: [
    { id: 'a', prompt: 'red sofa', band: 'floor', x: 5, d: 5, size: 3 },
    { id: 'b', prompt: 'hanging orange cat', parent: 'a', size: 1 },
    { id: 'c', prompt: 'orange cat', parent: 'a', rel: 'hang', size: 1 },
  ] };
  const { byId } = layoutCheck('layout/rel', spec);
  ok(byId.get('b').rel === 'on', 'layout/rel', 'caption word "hang" does not change rel');
  ok(byId.get('c').rel === 'hang', 'layout/rel', 'explicit rel kept');
  const spec2 = JSON.parse(JSON.stringify(spec)); spec2.objects[1].rxo = 2;
  const o2 = L.layout(spec2); ok(typeof o2.find((i) => i.id === 'b').rx === 'number', 'layout/rel', 'rxo override accepted');
}
{ // coupling off = independent perspective scales (no inflation / micro-sprites)
  const res = await compileScene(parseSceneGraph('layer sky: sky\nlayer ground: grass\nobj house: wooden house [large]\nobj cat: orange cat [tiny]\nrel cat on house'));
  const items = L.layout(res.spec, { hierarchyScaleCoupling: false });
  ok(items.every((i) => /Perspective/.test(i.scaleRule)), 'layout/off', 'independent scaling when coupling is off');
}
{ // every pilot scene, v3 sizes, through the real solver
  const CLS = ['tiny', 'small', 'medium', 'large', 'huge'];
  let scenes = 0, kidsTotal = 0, micro = 0, inflated = 0, over = 0;
  for (const row of rows) {
    const txt = row.output.split('\n').map((l) => (l.startsWith('obj ') ? `${l} [${CLS[(l.length * 7 + l.charCodeAt(5)) % 5]}]` : l)).join('\n');
    const res = await compileScene(parseSceneGraph(txt), { seed: 1 });
    const { items } = layoutCheck(row.id + '/layout', res.spec, { allowOver: true });
    scenes++;
    for (const i of items) { if (i.isChild) kidsTotal++; if (i.useHalfSprite) micro++; if (/Inflated/.test(i.scaleRule)) inflated++; if (i.scaleRule === 'Over Capacity') over++; }
  }
  console.log(`layout: ${scenes} pilot scenes through the real solver; ${kidsTotal} children, ${inflated} inflated, ${micro} micro-sprites, ${over} over-capacity`);
}


// ---------------------------------------------------------------- repair pass (shared fixture with experiments/scene_graph/test_repair.py)
{
  const cases = JSON.parse(fs.readFileSync(path.resolve(here, '../../training/repair_cases.json'), 'utf8'));
  const vocab = new Set(Object.keys(JSON.parse(await spriteVocabText())));
  let bad = 0;
  for (const c of cases) {
    const r = repairSceneGraph(c.input, { vocab });
    ok(r.text === c.expected, 'repair/' + c.name, `text mismatch:\n--got--\n${r.text}\n--want--\n${c.expected}`);
    ok(JSON.stringify(r.repairs.map((x) => x.code)) === JSON.stringify(c.codes), 'repair/' + c.name, `codes ${r.repairs.map((x) => x.code)} != ${c.codes}`);
    const again = repairSceneGraph(r.text, { vocab });
    ok(again.text === r.text && again.repairs.length === 0, 'repair/' + c.name, 'not idempotent');
    const g = parseSceneGraph(r.text);
    ok(g.errors.length === 0, 'repair/' + c.name, 'repaired text has parse errors ' + JSON.stringify(g.errors));
  }
  const res = await compileSceneText('setting: park | time: Day | weather: clear\nobj dog: Dog [small]\nobj ball: zzqq ball x1 [tiny]\nrel dog near ball', { repair: true, vocab });
  ok(res.notes.some((n) => /repair/.test(n.text)), 'repair/compile', 'compile shows repair notes');
  ok(res.spec.objects.length === 2, 'repair/compile', 'repaired scene compiles to 2 objects');
  console.log(`repair: ${cases.length} shared cases`);
}


// ---------------------------------------------------------------- horizon profile / heightfield (synthetic 16x16 sprites)
{
  // colHeights[x] = number of opaque pixels stacked from the bottom row (0 = empty column), 16 columns
  const mk = (colHeights, extra = []) => {
    const a = new Uint8ClampedArray(16 * 16 * 4);
    const put = (x, y) => a.set([120, 160, 90, 255], (y * 16 + x) * 4);
    colHeights.forEach((h, x) => { for (let k = 0; k < h; k++) put(x, 15 - k); });
    extra.forEach(([x, y]) => put(x, y));
    return a;
  };
  const peak = mk([0, 0, 1, 2, 3, 5, 7, 9, 11, 9, 7, 5, 3, 2, 0, 0].map((h) => (h < 2 ? 0 : h)));
  const pp = extractTopProfile(peak);
  ok(pp.ok && pp.cols === 11, 'profile/peak', `trimmed to 11 columns (got ${pp.cols})`);
  ok(Math.max(...pp.profile) === 1 && pp.profile.indexOf(1) === 5, 'profile/peak', 'max at the apex column');
  ok(pp.profile.every((v, i) => i === 0 || i > 5 || v >= pp.profile[i - 1]) && pp.profile.every((v, i) => i <= 5 || v <= pp.profile[i - 1]), 'profile/peak', 'monotone up then down');
  // flat-topped blocks: city skyline
  const blocks = mk([6, 6, 6, 6, 11, 11, 11, 3, 3, 3, 9, 9, 9, 9, 5, 5]);
  const pb = extractTopProfile(blocks);
  ok(pb.ok && pb.cols === 16 && new Set(pb.profile).size === 5, 'profile/blocks', `5 distinct heights, got ${[...new Set(pb.profile)]}`);
  const hb = buildHorizonHeightfield(pb.profile, 192, 5, { rows: pb.rows });
  // step edges preserved: every hf value is (profile value * amp), and big jumps between neighbours exist; count hard steps
  let hard = 0, soft = 0;
  for (let x = 1; x < 192; x++) { const d = Math.abs(hb[x] - hb[x - 1]); if (d > 0.2) hard++; else if (d > 0 && d < 0.06) soft++; }
  ok(hard >= 6, 'heightfield/blocks', `hard steps survive (${hard})`);
  const flatRuns = hb.reduce((n, v, x) => n + (x > 0 && v === hb[x - 1] ? 1 : 0), 0);
  ok(flatRuns > 192 * 0.6, 'heightfield/blocks', `flat tops stay flat (${flatRuns} flat neighbours)`);
  // smooth hump: sine
  const hump = mk(Array.from({ length: 16 }, (_, x) => Math.round(2 + 9 * Math.sin((Math.PI * (x + 0.5)) / 16))));
  const ph = extractTopProfile(hump);
  ok(ph.ok && ph.cols === 16, 'profile/hump', 'hump profile ok');
  const hh = buildHorizonHeightfield(ph.profile, 192, 11, { rows: ph.rows });
  let maxJump = 0;
  for (let x = 1; x < 192; x++) maxJump = Math.max(maxJump, Math.abs(hh[x] - hh[x - 1]));
  ok(maxJump < 0.2, 'heightfield/hump', `smooth hump has no big steps (max jump ${maxJump.toFixed(3)})`);
  // noise pixels: stray specks and one-pixel columns do not change the profile
  const noisy = mk([0, 0, 1, 2, 3, 5, 7, 9, 11, 9, 7, 5, 3, 2, 0, 0].map((h) => (h < 2 ? 0 : h)), [[0, 3], [15, 1], [14, 8], [1, 12]]);
  const pn = extractTopProfile(noisy);
  ok(JSON.stringify(pn.profile) === JSON.stringify(pp.profile), 'profile/noise', `strays ignored: ${JSON.stringify(pn.profile)}`);
  // degenerate: 1-2 columns, flat, empty, only noise
  ok(!extractTopProfile(mk([0, 0, 0, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])).ok, 'profile/degenerate', 'two columns rejected');
  ok(!extractTopProfile(mk([0, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0])).ok, 'profile/degenerate', 'flat profile rejected');
  ok(!extractTopProfile(mk(new Array(16).fill(0))).ok, 'profile/degenerate', 'empty rejected');
  ok(!extractTopProfile(mk(new Array(16).fill(0), [[3, 3], [9, 9], [12, 2]])).ok, 'profile/degenerate', 'only noise rejected');
  // determinism and variation
  const a1 = buildHorizonHeightfield(pp.profile, 192, 42), a2 = buildHorizonHeightfield(pp.profile, 192, 42), a3 = buildHorizonHeightfield(pp.profile, 192, 43);
  ok(a1.every((v, i) => v === a2[i]), 'heightfield/seed', 'deterministic for a seed');
  ok(a1.some((v, i) => v !== a3[i]), 'heightfield/seed', 'different seed differs');
  ok(a1.every((v) => v >= 0 && v <= 1) && a1.every((v) => v > 0), 'heightfield/range', 'covers the width, within 0..1');
  const peaks = [...a1].filter((v, i) => i > 0 && i < 191 && v > a1[i - 1] && v >= a1[i + 1] && v > 0.5).length;
  ok(peaks >= 3, 'heightfield/tiles', `several peaks across the canvas (${peaks}), not one stamp`);
  ok(sampleProfile([0.2, 0.9], 0.99, 11) === 0.2 && Math.abs(sampleProfile([0.2, 0.25], 0.99, 11) - 0.225) < 0.03, 'profile/sample', 'step kept, smooth interpolated');
  ok(dominantPalette(peak).length >= 1, 'profile/palette', 'palette extracted');
  // compiler: sprite from the hook becomes band.shape on the far band; fallback otherwise
  const hookWith = async (w, role) => (role === 'far' ? { colors: ['#334455', '#aabbcc'], sprite: peak } : ['#223344', '#ccddee']);
  const g = 'time: dusk\nlayer sky: sky\nlayer far: sand dune\nlayer ground: sand\nobj a: cat [small]\nrel a on ground';
  const r1 = await compileSceneText(g, { seed: 3, getLayerColors: hookWith });
  const far1 = r1.spec.bands.find((b) => b.id === 'far');
  ok(far1 && far1.shape && far1.shape.mode === 'sprite' && far1.shape.profile.length === 11 && far1.shape.palette.every((c) => HEX.test(c)), 'horizon/compile', 'far band has a sprite shape');
  ok(r1.notes.some((n) => /far horizon: sprite profile/.test(n.text)), 'horizon/compile', 'note names the mode');
  ok(!r1.spec.bands.some((b) => b.id !== 'far' && b.shape), 'horizon/compile', 'only silhouette bands get a shape');
  const r1b = await compileSceneText(g, { seed: 3, getLayerColors: hookWith });
  ok(JSON.stringify(r1b.spec) === JSON.stringify(r1.spec), 'horizon/compile', 'deterministic');
  const r2 = await compileSceneText(g, { seed: 4, getLayerColors: hookWith });
  ok(r2.spec.bands.find((b) => b.id === 'far').shape.seed !== far1.shape.seed, 'horizon/compile', 'shape seed follows the compile seed');
  const flatHook = async (w, role) => (role === 'far' ? { colors: ['#334455', '#aabbcc'], sprite: mk([0, 0, 0, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]) } : ['#223344', '#ccddee']);
  const r3 = await compileSceneText(g, { getLayerColors: flatHook });
  ok(!r3.spec.bands.find((b) => b.id === 'far').shape && r3.notes.some((n) => /far horizon: noise ridge \(degenerate/.test(n.text)), 'horizon/compile', 'degenerate -> noise ridge + note');
  const r4 = await compileSceneText(g, {});
  ok(!r4.spec.bands.find((b) => b.id === 'far').shape && r4.notes.some((n) => /far horizon: noise ridge/.test(n.text)), 'horizon/compile', 'no hook sprite -> noise ridge');
  const rm = await makeSpriteLayerColors({ session: {}, generateSprite: async () => ({ rgba: peak }) })('sand dune', 'far', 'day', 'clear');
  ok(rm.colors && rm.sprite === peak, 'horizon/hook', 'sprite hook hands the sprite over for silhouette roles');
  console.log('horizon: profile + heightfield + compile checks done');
}

ok(RELATIONS.length === 14 && RELATIONS_V4.length === 12 && RELATIONS.includes('faces'), 'consts', '14 accepted relations (13 v3 + faces), 12 in the v4 canonical set');

await import('./test_v4.mjs').then((m) => m.run({ ok, fail, L, loadLayout }));

console.log(`${checks} checks, ${failures} failures`);
process.exit(failures ? 1 : 0);
