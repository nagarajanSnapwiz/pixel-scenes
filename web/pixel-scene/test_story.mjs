// Story mode checks (scene_story.js timeline + camera, scene_pose.js operators, pixel_font.js), Node only, no models:
// the bundled stories compile to valid scene graphs, timelines are deterministic pure functions of the tick, gaits order by speed,
// a chase closes the gap, exits end off screen, sync beats start together, subjects stay framed, pose operators keep the palette.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { compileScene } from './scene_compiler.js';
import * as R from './scene_render.js';
import { buildBitmap, spriteFacing, spriteFacingScore, computeFacing, computeFrame } from './scene_anim.js';
import { makeParallax, VIEW_W } from './scene_camera.js';
import { normalizeStory, storySceneGraph, storyProps, compileTimeline, frameState, actorScreenX, castCaption, castScale, captionFacing, SPEED, STORY_FPS } from './scene_story.js';
import { poseFrame, headPoint, spriteMetrics, POSES, JUMP_TICKS } from './scene_pose.js';
import { drawBubble, textWidth, wrapText } from './pixel_font.js';

const here = path.dirname(fileURLToPath(import.meta.url));
let n = 0, fails = 0;
const ok = (c, msg) => { n++; if (!c) { fails++; console.log('FAIL', msg); } };

// ------------------------------------------------------------------------------------------------ helpers
async function envFor(scene) {
  const res = await compileScene(storySceneGraph(scene), { seed: 1, repair: true, spec: 'v4' });
  const bands = R.resolveBandGeometry(res.spec.bands);
  const worldW = 192 * (Number(scene.setup && scene.setup.world) || 2);
  const par = makeParallax(bands, worldW);
  const gb = bands.find((b) => b.id === 'ground');
  return { res, env: { worldW, par, ground: { yTop: gb.yTopPx, yEnd: gb.yEndPx } } };
}
const gapAt = (tl, a, b, k) => Math.abs(a.x[k] - b.x[k]) - (a.w / 2) * tl.worldW / 384 - (b.w / 2) * tl.worldW / 384;
const same = (p, q) => p.length === q.length && p.every((v, i) => v === q[i] || (Number.isNaN(v) && Number.isNaN(q[i])));

// ------------------------------------------------------------------------------------------------ bundled stories
const index = JSON.parse(fs.readFileSync(path.join(here, 'stories', 'index.json'), 'utf8')).stories;
ok(index.length >= 6 && index.length <= 8, `6-8 bundled stories (${index.length})`);
const verbsSeen = new Set(), relsSeen = new Set();
let syncPairs = 0, sayLines = 0;
const timelines = {};
for (const { name } of index) {
  const raw = JSON.parse(fs.readFileSync(path.join(here, 'stories', `${name}.json`), 'utf8'));
  const story = normalizeStory(raw);
  ok(!story.errors.length, `${name}: story normalises without errors (${story.errors.join('; ')})`);
  ok(/narrations\.json \(dev set\)/.test(raw.source || ''), `${name}: source names the dev set`);
  ok(story.sentences.length > 0, `${name}: has sentences`);
  timelines[name] = [];
  for (const [si, sc] of story.scenes.entries()) {
    const { res, env } = await envFor(sc);
    // the generated scene graph: every cast member is an obj with its species caption, props are objs too, no repairs needed
    const ids = new Set(res.spec.objects.map((o) => String(o.id)));
    ok(sc.cast.every((c) => ids.has(c.id) && res.spec.objects.find((o) => o.id === c.id).prompt === castCaption(c.species)), `${name}/${si}: cast objs carry their species captions`);
    ok(storyProps(sc).every((p) => ids.has(p.id)), `${name}/${si}: props present`);
    ok(!res.notes.some((x) => x.level === 'warn'), `${name}/${si}: scene graph compiles without warnings (${res.notes.filter((x) => x.level === 'warn').map((x) => x.text).join('; ')})`);
    const tl = compileTimeline(sc, env);
    const tl2 = compileTimeline(sc, env);
    timelines[name].push({ sc, tl, env, story });
    // determinism: two compiles are identical, sampling is order independent
    ok(tl.ticks === tl2.ticks && same(tl.cam, tl2.cam) && tl.actors.every((a, i) => same(a.x, tl2.actors[i].x) && same(a.y, tl2.actors[i].y) && same(a.mode, tl2.actors[i].mode) && same(a.face, tl2.actors[i].face)), `${name}/${si}: timeline deterministic`);
    const ks = [0, 7, Math.floor(tl.ticks / 2), tl.ticks - 1, 3.5, 12.25];
    const fwd = ks.map((k) => JSON.stringify(frameState(tl, k, story.sentences)));
    const back = ks.slice().reverse().map((k) => JSON.stringify(frameState(tl, k, story.sentences))).reverse();
    ok(fwd.every((s, i) => s === back[i]), `${name}/${si}: frameState is a pure function of t`);
    ok(tl.ticks < 60 * STORY_FPS && tl.ticks > 3 * STORY_FPS, `${name}/${si}: sane length (${(tl.ticks / STORY_FPS).toFixed(1)} s)`);
    ok(tl.beats.every((b) => b.start != null && b.end != null && b.end >= b.start), `${name}/${si}: every beat starts and ends`);
    // beats in order: a non-sync beat starts after the previous one started
    ok(tl.beats.every((b, i) => i === 0 || b.start >= tl.beats[i - 1].start), `${name}/${si}: beats start in order`);
    for (const [i, b] of tl.beats.entries()) {
      verbsSeen.add(b.do); if (b.rel) relsSeen.add(b.rel);
      if (b.sync === 'with') { syncPairs++; ok(b.start === tl.beats[i - 1].start, `${name}/${si}: sync beat ${i} starts with beat ${i - 1} (${b.start} vs ${tl.beats[i - 1].start})`); }
    }
    // actors stay on their ground band; the camera stays inside the world
    ok(tl.actors.every((a) => a.y.every((y) => y >= env.ground.yTop && y <= env.ground.yEnd)), `${name}/${si}: actors keep to the ground band`);
    ok(tl.cam.every((c) => c >= 0 && c <= env.worldW - VIEW_W + 1e-6), `${name}/${si}: camera inside the world`);
    // camera: one second into each beat (or at its end), its subjects that are not leaving are in view
    for (const b of tl.beats) {
      if (b.rel === 'exit' || b.do === 'exit' || b.rel === 'away') continue;
      const k = Math.min(b.start + 12, b.end, tl.ticks - 1);
      for (const id of b.who) {
        const a = tl.actors.find((x) => x.id === id);
        if (!a.on[k]) continue;
        const sx = actorScreenX(env.par, env.worldW, a.x[k], a.y[k], tl.cam[k]);
        ok(sx > 0 && sx < VIEW_W, `${name}/${si}: beat ${b.i} subject ${id} framed at tick ${k} (screen x ${sx.toFixed(0)})`);
      }
    }
    // speech: a bubble line per say / think beat, shown long enough to read
    for (const b of tl.beats.filter((x) => x.do === 'say' || x.do === 'think')) {
      const l = tl.speech.find((x) => x.text === b.text);
      sayLines++;
      ok(l && l.t1 - l.t0 >= 1.6 * STORY_FPS, `${name}/${si}: "${b.text}" shown >= 1.6 s`);
      ok(l && frameState(tl, l.t0 + 2, story.sentences).speech.some((x) => x.text === b.text), `${name}/${si}: line visible in frameState`);
    }
    // subtitles: the sentence of the latest started beat
    const b1 = tl.beats[tl.beats.length - 1];
    ok(frameState(tl, b1.start + 1, story.sentences).subtitle === story.sentences[b1.s], `${name}/${si}: subtitle shows the current beat's sentence`);
  }
}
for (const v of ['walk', 'trot', 'gallop', 'bound', 'sit', 'lie', 'crouch', 'graze', 'alert', 'rear', 'bow', 'turn', 'jump', 'say', 'think', 'stand']) ok(verbsSeen.has(v), `stories cover verb ${v}`);
for (const r of ['toward', 'away', 'chase', 'follow', 'exit', 'at', 'to']) ok(relsSeen.has(r), `stories cover rel ${r}`);
ok(syncPairs >= 2, `stories use sync beats (${syncPairs})`);
ok(sayLines >= 2, `stories use speech (${sayLines})`);

// ------------------------------------------------------------------------------------------------ gait speeds (one actor, free run)
{
  const disp = {};
  for (const g of ['walk', 'trot', 'gallop', 'bound']) {
    const sc = normalizeStory({ scenes: [{ place: 'meadow', cast: [{ id: 'dog', species: 'dog' }], beats: [{ who: ['dog'], do: g, dir: 'right', dist: 400 }], setup: { world: 4, cast: { dog: { x: 1, d: 6, face: 'right' } } } }] }).scenes[0];
    const { env } = await envFor(sc);
    const tl = compileTimeline(sc, env);
    const a = tl.actors[0], s = tl.beats[0].start;
    disp[g] = a.x[s + 36] - a.x[s + 12];
    // gait cadence scales with distance: stride phase advances ~ proportionally to travel (no sliding feet)
    if (g !== 'bound') ok(Math.abs((a.phase[s + 36] - a.phase[s + 12]) * { walk: 12, trot: 15.6, gallop: 16 }[g] - disp[g]) < 1, `${g}: stride phase tracks distance`);
  }
  ok(disp.walk < disp.trot && disp.trot < disp.gallop && disp.trot < disp.bound, `gait speeds walk < trot < gallop / bound (${Object.entries(disp).map(([k, v]) => `${k} ${v.toFixed(1)}`).join(', ')})`);
  ok(SPEED.walk < SPEED.trot && SPEED.trot < SPEED.bound && SPEED.trot < SPEED.gallop, 'SPEED table ordered');
  ok(castScale('mouse') < castScale('wolf') && castScale('wolf') < castScale('elephant'), 'cast scale grows with species size');
  ok(captionFacing(castCaption('fox')) === -1, 'side-view captions are treated as facing left natively');
}

// ------------------------------------------------------------------------------------------------ chase closes the gap
{
  const { tl } = timelines.fox_rabbit[0];
  const fox = tl.actors.find((a) => a.id === 'fox'), rabbit = tl.actors.find((a) => a.id === 'rabbit');
  const ch = tl.beats.find((b) => b.rel === 'chase');
  const g0 = gapAt(tl, fox, rabbit, ch.start), g1 = gapAt(tl, fox, rabbit, ch.end);
  ok(g1 < g0 - 10 && g1 < 12, `chase closes the gap (${g0.toFixed(1)} -> ${g1.toFixed(1)} px)`);
  const away = tl.beats.find((b) => b.rel === 'away');
  ok(rabbit.x[away.end] > rabbit.x[away.start] + 20 && rabbit.face[away.end] === 1, 'the rabbit hops away (right, facing right)');
  // the park dog chases the cat too
  const t2 = timelines.park_dogs[0].tl, dog = t2.actors.find((a) => a.id === 'dog'), cat = t2.actors.find((a) => a.id === 'cat');
  const c2 = t2.beats.find((b) => b.rel === 'chase');
  ok(gapAt(t2, dog, cat, c2.end) < gapAt(t2, dog, cat, c2.start), 'park: the dog gains on the cat');
}

// ------------------------------------------------------------------------------------------------ exits end off screen, entrances start off screen
for (const [name, id] of [['dog_cat_river', 'dog'], ['dog_cat_river', 'cat'], ['monkey_panda', 'monkey'], ['farm', 'cow'], ['zebras_lion', 'lion']]) {
  const { tl, env } = timelines[name][0];
  const a = tl.actors.find((x) => x.id === id);
  const last = a.on.lastIndexOf(1);
  ok(last >= 0 && last < tl.ticks - 1 && !a.on[tl.ticks - 1], `${name}: ${id} leaves the stage`);
  const sx = actorScreenX(env.par, env.worldW, a.x[last], a.y[last], tl.cam[last]);
  ok(sx + a.w / 2 < 0 || sx - a.w / 2 > VIEW_W, `${name}: ${id} is off screen when it leaves (x ${sx.toFixed(0)})`);
}
for (const [name, id] of [['monkey_panda', 'panda'], ['zebras_lion', 'giraffe'], ['park_dogs', 'cat']]) {
  const { tl, env } = timelines[name][0];
  const a = tl.actors.find((x) => x.id === id);
  const first = a.on.indexOf(1);
  ok(first > 0, `${name}: ${id} starts off stage`);
  const sx = actorScreenX(env.par, env.worldW, a.x[first], a.y[first], tl.cam[first]);
  // on its first tick on stage at most a sliver (the first step in) shows
  const vis = Math.max(0, Math.min(VIEW_W, sx + a.w / 2) - Math.max(0, sx - a.w / 2)) / a.w;
  ok(vis <= 0.15, `${name}: ${id} enters from beyond the frame edge (x ${sx.toFixed(0)}, ${(vis * 100).toFixed(0)}% visible)`);
}
// facing: whenever an actor travels more than 1px in a tick, it faces the way it moves (or is mid-turn)
for (const name of Object.keys(timelines)) for (const { tl } of timelines[name]) for (const a of tl.actors) {
  let bad = 0;
  for (let k = 1; k < tl.ticks; k++) { const dx = a.x[k] - a.x[k - 1]; if (a.on[k] && a.on[k - 1] && Math.abs(dx) > 1 && Math.sign(dx) !== a.face[k] && a.turnU[k] < 0 && a.jumpT[k] < 0) bad++; }
  ok(bad === 0, `${name}: ${a.id} never moves backwards (${bad} ticks)`);
}

// ------------------------------------------------------------------------------------------------ pose operators
{
  for (const cap of ['camel', 'orange cat', 'red dragon']) {
    const sp = R.getActiveSprite({ prompt: cap, seed: 1 }, 'm-p1');
    const base = buildBitmap(sp, sp.trimW * 3, sp.trimH * 3, false, false);
    const pal = new Set();
    let opaque0 = 0;
    for (let i = 0; i < base.data.length; i += 4) if (base.data[i + 3]) { opaque0++; pal.add((base.data[i] << 16) | (base.data[i + 1] << 8) | base.data[i + 2]); }
    const M = spriteMetrics(base);
    ok(M.legTop > M.y0 && M.legTop < M.H, `${cap}: leg line inside the body (${M.legTop} of ${M.H})`);
    const states = [];
    for (const mode of POSES) for (const t of [0, 1, 2, 5, 9]) states.push({ mode, t, prev: 'stand', phase: t / 6, jumpT: mode === 'jump' ? t : undefined, breathT: t });
    states.push({ mode: 'stand', t: 9, turnU: 0.5, face: -1 }, { mode: 'gallop', t: 9, phase: 0.3, face: -1 });
    let palOk = true, countOk = true, footOk = true, boxOk = true, detOk = true;
    for (const st of states) {
      const { bmp, oy } = poseFrame(base, st);
      let opaque = 0;
      for (let i = 0; i < bmp.data.length; i += 4) {
        if (!bmp.data[i + 3]) continue;
        opaque++;
        if (bmp.data[i + 3] !== 255 || !pal.has((bmp.data[i] << 16) | (bmp.data[i + 1] << 8) | bmp.data[i + 2])) palOk = false;
      }
      const r = opaque / opaque0;
      if (r < 0.4 || r > 1.6) { countOk = false; console.log('  count', cap, st.mode, st.t, r.toFixed(2)); }
      if (bmp.padX < 0 || bmp.padTop < 0 || bmp.w !== base.w + 2 * bmp.padX || bmp.h !== base.h + bmp.padTop) boxOk = false;
      // ground poses keep a foot on the ground row (the contact pivot); airborne frames carry their lift in oy instead
      const grounded = !(st.mode === 'jump' && st.t >= 2 && st.t < 9) && st.mode !== 'bound' && st.mode !== 'gallop';
      if (grounded) {
        let foot = false;
        for (let x = 0; x < bmp.w; x++) if (bmp.data[((bmp.h - 1) * bmp.w + x) * 4 + 3]) foot = true;
        if (!foot || oy !== 0) { footOk = false; console.log('  foot', cap, st.mode, st.t, oy); }
      }
      const again = poseFrame(base, st).bmp;
      if (!same(Array.from(again.data), Array.from(bmp.data))) detOk = false;
    }
    ok(palOk, `${cap}: pose operators keep the sprite's palette exactly (no blending, no new colours)`);
    ok(countOk, `${cap}: opaque pixel count stays within 0.4x..1.6x for every pose`);
    ok(footOk, `${cap}: grounded poses keep the foot row planted`);
    ok(boxOk, `${cap}: padding keeps the original box aligned (padX symmetric, padTop above)`);
    ok(detOk, `${cap}: pose frames deterministic`);
    // the jump rises and lands; the lie pose is lower than standing; rear is taller
    const hOf = (st) => { const { bmp, oy } = poseFrame(base, st); let top = bmp.h; for (let y = 0; y < bmp.h && top === bmp.h; y++) for (let x = 0; x < bmp.w; x++) if (bmp.data[(y * bmp.w + x) * 4 + 3]) { top = y; break; } return bmp.h - top - oy; };
    const hs = hOf({ mode: 'stand', t: 9, breathT: 0 });
    ok(hOf({ mode: 'lie', t: 9, prev: 'stand' }) < hs * 0.7, `${cap}: lie is flatter`);
    ok(hOf({ mode: 'crouch', t: 9, prev: 'stand' }) < hs, `${cap}: crouch is lower`);
    ok(hOf({ mode: 'rear', t: 9, prev: 'stand' }) > hs, `${cap}: rear is taller`);
    const air = [];
    for (let j = 0; j < JUMP_TICKS; j++) air.push(-poseFrame(base, { mode: 'jump', t: j, jumpT: j, jumpH: 20 }).oy);
    ok(air[0] === 0 && Math.max(...air) >= 15 && air[JUMP_TICKS - 1] === 0, `${cap}: jump arc rises and lands (${air.join(',')})`);
    // transitions ease: the first tick of a hold is between the previous pose and the full pose
    ok(hOf({ mode: 'lie', t: 0, prev: 'stand' }) > hOf({ mode: 'lie', t: 9, prev: 'stand' }), `${cap}: lie eases in`);
    const hp = headPoint(poseFrame(base, { mode: 'stand', t: 9 }).bmp, 1), hpL = headPoint(poseFrame(base, { mode: 'stand', t: 9, face: -1 }).bmp, -1);
    ok(hp.x > base.w / 2 && hpL.x < base.w / 2, `${cap}: head point follows the facing`);
  }
}

// ------------------------------------------------------------------------------------------------ native sprite facing
{
  const mirror = (rgba) => { const o = new Uint8ClampedArray(rgba.length); for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) for (let c = 0; c < 4; c++) o[(y * 16 + 15 - x) * 4 + c] = rgba[(y * 16 + x) * 4 + c]; return o; };
  const fx = JSON.parse(fs.readFileSync(path.join(here, 'test_facing_sprites.json'), 'utf8')).sprites;
  let left = 0, right = 0;
  for (const [cap, b64] of Object.entries(fx)) {
    const rgba = new Uint8ClampedArray(Buffer.from(b64, 'base64'));
    const f = spriteFacing({ rgba }), fm = spriteFacing({ rgba: mirror(rgba) });
    ok(f === -1, `facing: diffused "${cap}" detected as facing left (score ${spriteFacingScore(rgba).score.toFixed(2)})`);
    if (f === -1) left++;
    if (fm === 1) right++;
  }
  ok(right >= 12, `facing: mirrored diffused sprites mostly detected as facing right (${right}/${Object.keys(fx).length})`);
  const B = (p) => R.getActiveSprite({ prompt: p, seed: 1 }, 'm-p1');
  for (const [p, f] of [['camel', 1], ['red dragon', 1], ['side-view knight with sword', 1], ['orange cat', -1], ['red car', 1], ['pine tree', 1]]) ok(spriteFacing(B(p)) === f, `facing: built-in "${p}" native facing ${f}`);
  ok(spriteFacing({ rgba: mirror(B('orange cat').rgba) }) === 1, 'facing: the mirrored built-in cat faces right');
  // faces / patrol use the native facing: a left-facing sprite is flipped exactly when it must look or walk right
  const cat = B('orange cat'), knight = B('side-view knight with sword');
  const mk = (id, sprite, x, extra = {}) => ({ id, sprite, xBox: x, yBox: 80, trimW: 16, trimH: 16, raw: {}, ...extra });
  for (const [sp, nat] of [[cat, -1], [knight, 1]]) for (const tx of [10, 150]) {
    const items = [mk('a', sp, 80, { raw: { faces: ['b'] } }), mk('b', knight, tx)];
    const want = Math.sign(tx - 80);
    ok(computeFacing(items).get('a') === (want !== nat), `faces: native ${nat} subject, target ${want > 0 ? 'right' : 'left'} -> flip ${want !== nat}`);
  }
}

// ------------------------------------------------------------------------------------------------ story actors face their target
for (const name of Object.keys(timelines)) for (const { tl } of timelines[name]) {
  const act = (id) => tl.actors.find((a) => a.id === id);
  for (const b of tl.beats) {
    if (!b.target.length || !['toward', 'chase', 'at', 'to'].includes(b.rel)) continue;
    // a chase can end with the quarry gone; check the moment the beat ends, or for a say the middle of its line
    const line = (b.do === 'say' || b.do === 'think') && tl.speech.find((x) => x.text === b.text);
    const k = line ? Math.round((line.t0 + line.t1) / 2) : Math.min(b.end, tl.ticks - 1);
    for (const id of b.who) {
      const A = act(id), T = b.target.map(act).find((x) => x.on[k]);
      if (!A.on[k] || !T || A.turnU[k] >= 0) continue;
      const d = Math.sign(T.x[k] - A.x[k]);
      ok(d === 0 || A.face[k] === d, `${name}: ${id} faces ${T.id} at the end of beat ${b.i} (${b.do} ${b.rel})`);
    }
  }
}

// ------------------------------------------------------------------------------------------------ pixel font / bubbles
{
  ok(textWidth('A') === 3 && textWidth('MW') === 11, 'font widths');
  ok(wrapText('Catch me if you can!', 40).every((l) => textWidth(l) <= 40), 'wrap respects the width');
  for (const x of [0, 96, 191]) {
    const buf = new Uint8ClampedArray(192 * 128 * 4);
    const box = drawBubble(buf, 192, 128, { x, y: 5, text: 'What a long day.', kind: x === 96 ? 'think' : 'say' });
    ok(box.x >= 0 && box.y >= 0 && box.x + box.w <= 192 && box.y + box.h <= 128, `bubble clamped into the view (anchor x ${x})`);
  }
}

console.log(`${n} checks, ${fails} failures`);
process.exit(fails ? 1 : 0);
