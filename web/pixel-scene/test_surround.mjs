// Sprite-based surroundings (scene_surround.js): surround lines (parse / repair / compile), the caption rules for ~20 settings, plan
// determinism, world-width coverage, the action lane, y-sorting with characters, pixel lock to the ground rows, and legacy identity
// (no plan = the old renderer). Runs in Node with the built-in / hashed fallback sprites standing in for diffused ones.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { compileSceneText, parseSceneGraph, repairSceneGraph } from './scene_compiler.js';
import { computeFrame, seatFarObjects } from './scene_anim.js';
import * as R from './scene_render.js';
import { makeParallax, makeView, layerOffset, VIEW_W, VIEW_H, PARALLAX } from './scene_camera.js';
import {
  parseSurroundLine, deriveSurround, resolveSurround, surroundKeys, buildSurroundPlan, mergeSurroundItems, laneFromItems, avoidFromItems,
  SURROUND_ROLES, CEIL_F,
} from './scene_surround.js';

const here = path.dirname(fileURLToPath(import.meta.url));
let n = 0, fails = 0;
const ok = (c, msg) => { n++; if (!c) { fails++; console.log('FAIL', msg); } };
const fnv = (buf, h = 2166136261) => { for (let i = 0; i < buf.length; i++) { h ^= buf[i]; h = Math.imul(h, 16777619); } return h >>> 0; };

// sprite vocab (same source as test_compiler.mjs); without it the vocab checks are skipped
let vocab = null;
for (const p of [process.env.SCENE_PROJECT && path.join(process.env.SCENE_PROJECT, 'data/caption_corpora/raw/mini-pixel-art/vocab.json'), path.resolve(here, '../../node_modules/.cache/mini-pixel-art-vocab.json')]) {
  if (p && fs.existsSync(p)) { vocab = new Set(Object.keys(JSON.parse(fs.readFileSync(p, 'utf8')))); break; }
}
if (!vocab) console.log('sprite vocab not found: vocab checks skipped (run test_compiler.mjs once to cache it)');

// ---------------------------------------------------------------- 1. surround lines
{
  ok(JSON.stringify(parseSurroundLine('surround ground: crystal rock, crystal cluster')) === JSON.stringify({ role: 'ground', captions: ['crystal rock', 'crystal cluster'] }), 'parse ground line');
  ok(parseSurroundLine('surround ceiling: crystal stalactite').role === 'ceiling', 'parse ceiling line');
  ok(parseSurroundLine('surround sky: cloud') === null, 'unknown role -> null');
  ok(parseSurroundLine('surround ground crystal rock') === null, 'no colon -> null');
  ok(parseSurroundLine('surround fore:  , ,') === null, 'no caption -> null');
  ok(parseSurroundLine('surround far: a, b, c, d, e').captions.length === 3, 'at most 3 captions');
  ok(parseSurroundLine('surround far: big tall dark green pine tree').captions[0] === 'dark green pine tree', 'at most 4 words (the last four)');
  if (vocab) ok(parseSurroundLine('surround ground: zzqx crystal rock', vocab).captions[0] === 'crystal rock', 'out-of-vocab words dropped');

  const g = parseSceneGraph('setting: cave\nlayer ground: rock\nsurround ground: rock, boulder\nsurround ground: cactus\nsurround moon: cheese\nsurround far\nobj a: cat [tiny] ~breathe');
  ok(g.errors.length === 0, `surround lines never produce parse errors (${JSON.stringify(g.errors)})`);
  ok(g.surround.length === 1 && g.surround[0].captions.join() === 'rock,boulder', 'first line of a role wins, bad lines dropped silently');

  const txt = 'setting: crystal mine | time: day | weather: clear\nlayer ground: rock\nobj a: astronaut [small] ~patrol\nsurround ceiling: crystal cluster\nsurround ground: Crystal Rock, crystal cluster, big blue crystal rock pile, x\nsurround moon: rock\nsurround far rock';
  const r = repairSceneGraph(txt, { vocab, spec: 'v4' });
  const lines = r.text.split('\n');
  ok(lines[lines.length - 2] === 'surround ceiling: crystal cluster' && lines[lines.length - 1].startsWith('surround ground: crystal rock, crystal cluster,'), `repair keeps surround lines in role order after the rels:\n${r.text}`);
  ok(!/moon|surround far/.test(r.text), 'repair drops unknown-role / malformed surround lines');
  ok(r.repairs.filter((x) => x.code === 'drop_line' && /surround/.test(x.msg)).length === 2, 'repair notes the two dropped surround lines');
  ok(repairSceneGraph(r.text, { vocab, spec: 'v4' }).text === r.text, 'repair is idempotent with surround lines');
  ok(lines.filter((l) => /^surround/.test(l)).every((l) => l.split(':')[1].split(',').every((c) => c.trim().split(' ').length <= 4)), 'repaired captions <= 4 words');
}

// ---------------------------------------------------------------- 2. explicit lines vs rules
{
  const only = resolveSurround(parseSceneGraph('setting: crystal cave\nlayer ground: rock\nsurround ground: crystal rock'), { vocab });
  ok(only.source === 'explicit' && Object.keys(only.roles).join() === 'ground', 'any surround line: no rule roles added (no ceiling for a cave with only a ground line)');
  const rules = resolveSurround(parseSceneGraph('setting: crystal cave\nlayer ground: rock'), { vocab });
  ok(rules.source === 'rules' && rules.roles.ceiling && rules.roles.ground, 'no surround line: rules give ground + ceiling for a crystal cave');
}

// ---------------------------------------------------------------- 3. caption rules for ~20 settings
const CASES = [
  // [setting, layers, expected biome, enclosed?, a caption that must appear in ground]
  ['crystal mine', [['ground', 'rock floor']], 'crystal', true, 'crystal rock'],
  ['mushroom cave', [['ground', 'dirt']], 'mushroom', true, 'giant mushroom'],
  ['dark forest', [['far', 'pine forest'], ['ground', 'grass']], 'forest', false, 'dark pine tree'],
  ['forest', [['ground', 'grass']], 'forest', false, 'pine tree'],
  ['snowy pine forest', [['ground', 'snow']], 'snow', false, 'snowy pine tree'],
  ['desert', [['far', 'sand dune'], ['ground', 'sand']], 'desert', false, 'cactus'],
  ['library', [['wall', 'wooden wall'], ['floor', 'wooden floor']], 'library', true, 'stack of books'],
  ['coral reef', [['water', 'ocean']], 'reef', false, 'coral'],
  ['ancient ruins', [['ground', 'grass']], 'ruins', false, 'stone rubble'],
  ['dungeon', [['wall', 'stone wall'], ['floor', 'stone floor']], 'dungeon', true, 'barrel'],
  ['beach', [['water', 'sea'], ['ground', 'sand']], 'beach', false, 'palm tree'],
  ['savanna', [['ground', 'dry grass']], 'savanna', false, 'acacia tree'],
  ['graveyard', [['ground', 'grass']], 'graveyard', false, 'tombstone'],
  ['volcano', [['ground', 'lava']], 'volcano', false, 'lava rock'],
  ['swamp', [['ground', 'mud']], 'swamp', false, 'dead tree'],
  ['ice cave', [['ground', 'ice']], 'ice', true, 'ice crystal'],
  ['bedroom', [['wall', 'wall'], ['floor', 'wooden floor']], 'room', true, 'wooden crate'],
  ['meadow', [['ground', 'green grass']], 'meadow', false, 'green bush'],
  ['', [['ground', 'grass']], 'meadow', false, 'green bush'],
  ['purple crystal cavern', [['ground', 'stone']], 'crystal', true, 'purple crystal rock'],
  ['autumn park', [['ground', 'grass']], 'autumn', false, 'autumn tree'],
  ['tunnel', [['wall', 'stone wall'], ['floor', 'stone floor']], 'cave', true, 'cave rock'],
  ['pine forest', [['far', 'pine tree'], ['ground', 'snow']], 'snow', false, 'snowy pine tree'],
];
for (const [setting, layers, biome, enclosed, must] of CASES) {
  const s = deriveSurround({ setting, layers: layers.map(([role, words]) => ({ role, words })) }, { vocab, indoor: layers.some(([r]) => r === 'wall') });
  const ctx = `rules "${setting}"`;
  ok(s.biome === biome, `${ctx}: biome ${s.biome} (want ${biome})`);
  ok(!!s.roles.ceiling === enclosed, `${ctx}: ceiling ${!!s.roles.ceiling} (want ${enclosed})`);
  ok((s.roles.ground || []).includes(must), `${ctx}: ground ${JSON.stringify(s.roles.ground)} includes "${must}"`);
  ok(s.roles.far && s.roles.fore, `${ctx}: far + fore roles`);
  for (const role of SURROUND_ROLES) for (const c of s.roles[role] || []) {
    ok(c.split(' ').length <= 4, `${ctx}: "${c}" <= 4 words`);
    if (vocab) ok(c.split(' ').every((w) => vocab.has(w)), `${ctx}: "${c}" in the sprite vocab`);
  }
  ok(Object.values(s.roles).every((l) => l.length >= 1 && l.length <= 3), `${ctx}: 1..3 captions per role`);
  ok(JSON.stringify(deriveSurround({ setting, layers: layers.map(([role, words]) => ({ role, words })) }, { vocab, indoor: layers.some(([r]) => r === 'wall') })) === JSON.stringify(s), `${ctx}: deterministic`);
}
{
  const keys = surroundKeys(deriveSurround({ setting: 'crystal mine', layers: [] }, { vocab }));
  ok(keys.length >= 4 && new Set(keys.map((k) => k.key)).size === keys.length, `variant keys unique (${keys.map((k) => k.key).join(' | ')})`);
  ok(keys.some((k) => k.key === 'crystal rock') && keys.some((k) => k.key === 'crystal rock #2' && k.caption === 'crystal rock'), 'variant 0 = plain caption, more seeds = "#2" keys of the same caption');
}

// ---------------------------------------------------------------- 4. compile: opt-in, legacy spec unchanged
const SCENES = [
  'setting: crystal mine | time: day | weather: clear\nlayer sky: dark sky\nlayer ground: rock\nobj a: side-view knight with sword [small] ~patrol\nobj b: orange cat [tiny] ~breathe',
  'setting: forest | time: dusk | weather: clear\nlayer sky: sky\nlayer far: pine forest ~spiky\nlayer ground: grass\nobj a: orange cat [small] ~patrol\nobj t: palm tree [medium] ~sway',
  'setting: room | time: day\nlayer wall: wall\nlayer floor: wooden floor\nobj sofa: red sofa [medium] ~none\nobj cat: orange cat [tiny] ~breathe',
];
{
  const a = await compileSceneText(SCENES[0], { seed: 1, spec: 'v4' });
  const b = await compileSceneText(SCENES[0], { seed: 1, spec: 'v4', surround: true, vocab });
  ok(!('surround' in a.spec), 'compile without opts.surround: no spec.surround (legacy spec)');
  ok(b.spec.surround && b.spec.surround.roles.ceiling, 'compile with opts.surround: crystal mine gets a ceiling');
  ok(JSON.stringify({ ...b.spec, surround: undefined }) === JSON.stringify(a.spec), 'spec otherwise identical');
  const c = await compileSceneText(SCENES[0] + '\nsurround ground: boulder', { seed: 1, spec: 'v4', surround: true, vocab, repair: true });
  ok(c.spec.surround.source === 'explicit' && !c.spec.surround.roles.ceiling, 'explicit line through the repair path wins over the rules');
}

// ---------------------------------------------------------------- 5. plans
const LAYOUT = { sMin: 0.65, sMax: 1.25, maxClamp: 3, integerClamp: true, hierarchyScaleCoupling: true, smartAlphaContact: true, repulsion: true, animateShimmer: true };
const spriteOf = (key) => R.getActiveSprite({ prompt: key.replace(/ #\d+$/, '') === 'pine tree' ? 'palm tree' : key, seed: 1 });
const bmpHash = (p) => fnv(new TextEncoder().encode(JSON.stringify(['far', 'ground', 'fore', 'ceilBack', 'ceilFront'].map((k) => p[k].map((i) => [i.key, i.x, i.y, i.yFoot, i.f, i.bmp.w, i.bmp.h, fnv(i.bmp.data)])))));
async function setup(text, worldW, seed = 1) {
  const r = await compileSceneText(text, { seed: 1, spec: 'v4', surround: true, vocab });
  const bands = R.resolveBandGeometry(r.spec.bands);
  const items = seatFarObjects(R.solveSceneLayout(r.spec, bands, { ...LAYOUT, worldW }, 'm-p1'));
  const par = makeParallax(bands, worldW);
  const lane = laneFromItems(items, par);
  const plan = buildSurroundPlan(r.spec.surround, { resolvedBands: bands, worldW, seed, time: r.meta.time, lane, avoid: avoidFromItems(items), getSprite: spriteOf });
  return { r, bands, items, par, lane, plan };
}
for (const [si, text] of SCENES.entries()) {
  const ctx = `plan ${si}`;
  for (const worldW of [192, 384, 576]) {
    const S = await setup(text, worldW);
    const again = buildSurroundPlan(S.r.spec.surround, { resolvedBands: S.bands, worldW, seed: 1, time: S.r.meta.time, lane: S.lane, avoid: avoidFromItems(S.items), getSprite: spriteOf });
    ok(bmpHash(again) === bmpHash(S.plan), `${ctx}/w${worldW}: deterministic`);
    const other = buildSurroundPlan(S.r.spec.surround, { resolvedBands: S.bands, worldW, seed: 2, time: S.r.meta.time, lane: S.lane, getSprite: spriteOf });
    ok(bmpHash(other) !== bmpHash(S.plan), `${ctx}/w${worldW}: another scene seed gives another layout`);
    ok(S.plan.missing === 0 && S.plan.ground.length > 0 && S.plan.far.length > 0, `${ctx}/w${worldW}: ground + far instances (${S.plan.ground.length} / ${S.plan.far.length})`);
    // coverage: every camera position shows ground scatter, the far row and (enclosed) the ceiling across the view
    const M = worldW - VIEW_W;
    let worstGround = 99, worstFarGap = 0, worstCeilGap = 0;
    for (let camX = 0; camX <= M; camX += 3) {
      const view = makeView(S.par, { x: camX });
      const g = S.plan.ground.filter((i) => { const x = i.x - view.rowOff[i.yFoot]; return x + i.bmp.w > 0 && x < VIEW_W; }).length;
      worstGround = Math.min(worstGround, g);
      const gap = (list) => {   // widest screen gap not covered by any instance of the list
        const cov = new Uint8Array(VIEW_W);
        for (const i of list) { const x = i.x - layerOffset(camX, i.f); for (let k = Math.max(0, x); k < Math.min(VIEW_W, x + i.bmp.w); k++) cov[k] = 1; }
        let w = 0, run = 0; for (let k = 0; k < VIEW_W; k++) { run = cov[k] ? 0 : run + 1; w = Math.max(w, run); } return w;
      };
      worstFarGap = Math.max(worstFarGap, gap(S.plan.far));
      if (S.plan.ceilBack.length) worstCeilGap = Math.max(worstCeilGap, gap(S.plan.ceilBack));
    }
    ok(worstGround >= 4, `${ctx}/w${worldW}: >= 4 ground instances in view at every camera x (worst ${worstGround})`);
    ok(worstFarGap <= 70, `${ctx}/w${worldW}: far row never leaves a gap wider than 70 px (worst ${worstFarGap})`);
    if (si === 0) ok(S.plan.ceilBack.length && worstCeilGap <= 24, `${ctx}/w${worldW}: ceiling covers the view (worst gap ${worstCeilGap})`);
    // layer extents: instances span the whole layer (first starts at its left edge, last reaches its right edge)
    for (const k of ['far', 'ceilBack']) {
      const L = S.plan[k].filter((i) => !i.cord);   // (sparse lamps on cords are not a row)
      if (!L.length) continue;
      const W = S.par.genW(L[0].f);
      ok(Math.min(...L.map((i) => i.x)) <= 2 && Math.max(...L.map((i) => i.x + i.bmp.w)) >= W - 40, `${ctx}/w${worldW}: ${k} spans its layer 0..${W}`);
    }
    // the lane stays sparse, and nothing in front of it is tall enough to hide an actor's body
    if (S.lane) {
      const inLane = S.plan.ground.filter((i) => i.yFoot >= S.lane.y0 && i.yFoot <= S.lane.y1).length;
      ok(inLane <= Math.max(2, S.plan.ground.length * 0.2), `${ctx}/w${worldW}: lane ${S.lane.y0}..${S.lane.y1} sparse (${inLane} of ${S.plan.ground.length})`);
      ok(S.plan.ground.filter((i) => i.yFoot > S.lane.y1).every((i) => i.y >= S.lane.y1 - 4), `${ctx}/w${worldW}: instances in front of the lane stay below the actors' bodies`);
    }
    ok(S.plan.ground.every((i) => i.yFoot > S.par.hz && i.yFoot < VIEW_H), `${ctx}/w${worldW}: ground instances stand on the ground plane`);
    ok(S.plan.far.every((i) => i.bmp.h <= 16) && S.plan.fore.every((i) => i.y >= VIEW_H - 30), `${ctx}/w${worldW}: far row small, foreground at the bottom edge`);
  }
}

// ---------------------------------------------------------------- 6. y-sorting with characters + pixel lock
{
  const S = await setup(SCENES[1], 384);
  const merged = mergeSurroundItems(S.items, S.plan.ground);
  ok(merged.length === S.items.length + S.plan.ground.length, 'merge keeps every item');
  ok(merged.filter((i) => !i.surround).every((it, k) => it === S.items[k]), 'merge keeps the characters in their own order');
  let bad = 0;
  merged.forEach((a, i) => merged.forEach((b, j) => {
    if (!a.surround || b.surround || a.bandIndex !== b.bandIndex) return;
    if (a.yFoot <= b.yFoot && i > j) bad++;     // instance behind (or level with) a character must come first
    if (a.yFoot > b.yFoot && i < j) bad++;      // instance in front of a character must come after
  }));
  ok(bad === 0, `y-sort: instances drawn before characters whose foot is lower and after those whose foot is higher (${bad} bad pairs)`);

  // pixels: one character, one instance just behind, one just in front, overlapping in x
  const sprite = R.getActiveSprite({ prompt: 'orange cat', seed: 1 });
  const gb = S.bands.find((b) => b.id === 'ground');
  const yC = 100;
  const ch = { id: 'c', raw: {}, prompt: 'orange cat', isChild: false, band: gb, bandIndex: gb.index, hierarchyDepth: 0, parallax: 1, layerW: 192, sprite, trimW: 26, trimH: 22, xBox: 80, yBox: yC - 22, yFoot: yC, sizeClass: 2, scale: 2, seed: 1 };
  const solid = (w, h, rgb) => { const d = new Uint8ClampedArray(w * h * 4); for (let i = 0; i < d.length; i += 4) { d[i] = rgb[0]; d[i + 1] = rgb[1]; d[i + 2] = rgb[2]; d[i + 3] = 255; } return { w, h, data: d }; };
  const behind = { key: 'b', x: 84, y: yC - 3 - 30, yFoot: yC - 3, f: 1, bmp: solid(18, 30, [255, 0, 255]), band: gb };
  const front = { key: 'f', x: 90, y: yC + 6 - 12, yFoot: yC + 6, f: 1, bmp: solid(10, 12, [0, 255, 255]), band: gb };
  const plan = { ground: [front, behind], far: [], fore: [], ceilBack: [], ceilFront: [], fill: null };
  const buf = new Uint8ClampedArray(VIEW_W * VIEW_H * 4);
  const items = [ch];
  R.drawSceneBuffer(buf, { resolvedBands: S.bands, sortedObjects: items, frame: computeFrame(items, 0, { W: VIEW_W }), weather: 'clear', seed: 1, surround: plan }, 0, LAYOUT);
  const px = (x, y) => { const i = (y * VIEW_W + x) * 4; return [buf[i], buf[i + 1], buf[i + 2]]; };
  let catOverBehind = 0, frontOverCat = 0, behindVisible = 0;
  const fr = computeFrame(items, 0, { W: VIEW_W }).get('c');
  for (let y = ch.yBox; y < yC; y++) for (let x = 84; x < 102; x++) {
    const sx = x - ch.xBox - fr.ox + (fr.bmp.padX || 0), sy = y - ch.yBox - fr.oy;
    const catPx = sx >= 0 && sx < fr.bmp.w && sy >= 0 && sy < fr.bmp.h && fr.bmp.data[(sy * fr.bmp.w + sx) * 4 + 3] > 0;
    const p = px(x, y);
    const isMag = p[0] === 255 && p[1] === 0 && p[2] === 255, isCyan = p[0] === 0 && p[1] === 255 && p[2] === 255;
    if (catPx && !isMag && !(x >= 90 && x < 100 && y >= front.y)) catOverBehind++;
    if (!catPx && isMag) behindVisible++;
    if (x >= 90 && x < 100 && y >= front.y && y < front.yFoot && isCyan) frontOverCat++;
  }
  ok(catOverBehind > 20 && behindVisible > 10, `character drawn over the instance behind it (${catOverBehind} px), which shows around it (${behindVisible} px)`);
  ok(frontOverCat >= 10 * Math.max(0, yC - front.y) - 2, `instance in front covers the character (${frontOverCat} px)`);

  // pixel lock: a ground instance moves exactly with the ground row under its foot
  const S2 = await setup(SCENES[1], 576);
  let locked = true;
  for (const camX of [0, 37, 101.5, 250, 384]) {
    const view = makeView(S2.par, { x: camX });
    for (const it of S2.plan.ground) if (view.rowOff[it.yFoot] !== layerOffset(Math.min(camX, S2.par.M), S2.par.rowF[it.yFoot])) locked = false;
  }
  ok(locked, 'ground instances use their foot row\'s integer offset');
  ok(S2.plan.far.every((i) => i.f === PARALLAX.far) && S2.plan.fore.every((i) => i.f === PARALLAX.fg), 'far row at the far factor, foreground at the fg factor');
  const S3 = await setup(SCENES[0], 384);
  ok(S3.plan.ceilBack.every((i) => i.f === CEIL_F.back) && S3.plan.ceilFront.every((i) => i.f === CEIL_F.front) && S3.plan.fill, 'ceiling rows at their factors with a fill');
}

// ---------------------------------------------------------------- 7. legacy identity: no plan / an empty plan = the old picture
{
  const S = await setup(SCENES[1], 384);
  const empty = buildSurroundPlan(S.r.spec.surround, { resolvedBands: S.bands, worldW: 384, seed: 1, getSprite: () => null });
  ok(empty.missing > 0 && !empty.ground.length && !empty.far.length && !empty.fill, 'no sprites yet: an empty plan that counts the missing ones');
  for (const camX of [0, 96, 192]) {
    const draw = (sur) => {
      const buf = new Uint8ClampedArray(VIEW_W * VIEW_H * 4);
      R.drawSceneBuffer(buf, { resolvedBands: S.bands, sortedObjects: S.items, frame: computeFrame(S.items, 3, { W: VIEW_W }), weather: 'clear', seed: 1, worldW: 384, camera: { x: camX, y: 0 }, surround: sur }, 3, { ...LAYOUT, foreground: true });
      return fnv(buf);
    };
    ok(draw(undefined) === draw(empty), `cam ${camX}: an empty plan draws the legacy picture`);
    ok(draw(undefined) !== draw(S.plan), `cam ${camX}: a full plan changes the picture`);
  }
}

console.log(`${n} checks, ${fails} failures`);
process.exit(fails ? 1 : 0);
