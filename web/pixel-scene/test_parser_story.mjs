// Parser -> story mode checks, Node only, no models: real outputs of animal-rigs' story parser (test_parser_outputs.json, made by
// POST /api/parse on stories written for this test: pronouns, unknown species, dialogue, many characters, several scenes, unknown verbs,
// no animals, a long story, typos, captions) go through storyFromParser -> normalizeStory -> storySceneGraph / compileScene ->
// compileTimeline -> frameState -> explainParse with no exception, every beat plays, and the misses are reported. Plus species / verb
// fallbacks and a fuzz pass of malformed IR.
//   node web/pixel-scene/test_parser_story.mjs                 run the checks
//   node web/pixel-scene/test_parser_story.mjs --regen URL     re-parse the fixture's stories with a running `serve.py --parser` (URL = its origin)
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { compileScene } from './scene_compiler.js';
import * as R from './scene_render.js';
import { makeParallax, VIEW_W } from './scene_camera.js';
import { normalizeStory, storySceneGraph, compileTimeline, frameState, actorScreenX, storyFromParser, explainParse, resolveSpecies, verbFallback, castCaption, MAX_SCENE_TICKS, STORY_FPS } from './scene_story.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const FIXTURE = path.join(here, 'test_parser_outputs.json');
const args = process.argv.slice(2);
if (args[0] === '--regen') {
  const origin = (args[1] || 'http://127.0.0.1:8773').replace(/\/$/, '');
  const fx = JSON.parse(fs.readFileSync(FIXTURE, 'utf8'));
  for (const st of fx.stories) {
    const r = await fetch(`${origin}/api/parse`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: st.text }) });
    const j = await r.json();
    if (!r.ok) throw new Error(`${st.name}: ${j.error}`);
    st.ir = j.ir;
    console.log(`${st.name}: ${j.ms} ms`);
  }
  fx.parser = (await (await fetch(`${origin}/api/parse`)).json()).versions;
  fs.writeFileSync(FIXTURE, JSON.stringify(fx, null, 1));
  process.exit(0);
}

let n = 0, fails = 0;
const ok = (c, msg) => { n++; if (!c) { fails++; console.log('FAIL', msg); } };
const priors = JSON.parse(fs.readFileSync(path.join(here, 'vocab_priors.json'), 'utf8'));
// offline stand-in for the sprite model's closed vocab (the page uses the real one from the diffuser): the priors' nouns + caption words
const vocab = new Set([...Object.keys(priors.anim), 'side-view', 'walking', 'standing']);
const opts = { vocab, priors };

async function envFor(scene) {
  const res = await compileScene(storySceneGraph(scene), { seed: 1, repair: true, spec: 'v4' });
  const bands = R.resolveBandGeometry(res.spec.bands);
  const worldW = 192 * (Number(scene.setup && scene.setup.world) || 2);
  const par = makeParallax(bands, worldW);
  const gb = bands.find((b) => b.id === 'ground') || bands[bands.length - 1];
  return { res, env: { worldW, par, ground: { yTop: gb.yTopPx, yEnd: gb.yEndPx } } };
}
// the whole page pipeline for one parser output; returns what the checks need (throws only on a bug)
async function play(ir, text) {
  const story = normalizeStory(storyFromParser(ir, text), opts);
  const report = explainParse(ir, story, opts);
  const scenes = [];
  for (const sc of story.scenes) {
    const { res, env } = await envFor(sc);
    const tl = compileTimeline(sc, env);
    const frames = [0, 5, Math.floor(tl.ticks / 2), tl.ticks - 1, tl.ticks + 5].map((k) => frameState(tl, k, story.sentences));
    scenes.push({ sc, res, env, tl, frames });
  }
  return { story, report, scenes };
}

// ------------------------------------------------------------------------------------------------ real parser outputs
const fx = JSON.parse(fs.readFileSync(FIXTURE, 'utf8'));
ok(fx.stories.length >= 10, `>= 10 real parser outputs (${fx.stories.length})`);
const P = {};
for (const st of fx.stories) {
  let r = null, err = null;
  try { r = await play(st.ir, st.text); } catch (e) { err = e; }
  ok(!err, `${st.name}: plays without an exception ${err ? err.stack : ''}`);
  if (!r) continue;
  P[st.name] = r;
  ok(r.story.scenes.length >= 1, `${st.name}: at least one scene`);
  for (const [k, s] of r.scenes.entries()) {
    ok(s.tl.ticks > 0 && s.tl.ticks <= MAX_SCENE_TICKS, `${st.name}/${k}: timeline length ${s.tl.ticks}`);
    ok(s.tl.beats.every((b) => b.start != null), `${st.name}/${k}: every beat starts (${s.tl.beats.filter((b) => b.start == null).map((b) => b.i).join(',')})`);
    const objs = s.res.spec.objects;
    ok(s.sc.cast.every((c) => objs.some((o) => String(o.id) === c.id && o.prompt === c.caption)) || (objs.length === 8 && objs.every((o) => s.sc.cast.some((c) => c.id === String(o.id) && o.prompt === c.caption) || !s.sc.cast.some((c) => c.id === String(o.id)))),
      `${st.name}/${k}: cast objs carry their captions (graph keeps 8 objs)`);
    ok(s.frames.every((f) => typeof f.subtitle === 'string'), `${st.name}/${k}: frameState has a subtitle`);
    ok(s.frames.slice(1, 4).some((f) => f.subtitle), `${st.name}/${k}: a subtitle is shown`);
    ok(s.tl.actors.every((a) => a.x.every(Number.isFinite) && a.y.every(Number.isFinite)), `${st.name}/${k}: finite positions`);
    ok(s.tl.cam.every((c) => c >= 0 && c <= s.env.worldW - VIEW_W + 1e-6), `${st.name}/${k}: camera inside the world`);
  }
  // every sentence is listed once, and a sentence with no beat is reported as a miss
  ok(r.report.lines.filter((l) => l.s != null).length === r.story.sentences.length, `${st.name}: one report line per sentence`);
  for (const l of r.report.lines) if (l.s != null && !l.beats.length) ok(l.flags.some((f) => f.kind === 'dropped'), `${st.name}: "${l.sentence}" flagged as dropped`);
  ok(r.report.totals.beats === r.story.scenes.reduce((a, sc) => a + sc.beats.length, 0), `${st.name}: totals count the beats`);
  ok(!/zq\d+qz/.test(r.story.sentences.join(' ')), `${st.name}: quote placeholders restored in the sentences`);
}
const flagsOf = (name, kind) => P[name] ? [...P[name].report.lines.flatMap((l) => [...l.flags, ...l.beats.flatMap((b) => b.flags)]), ...P[name].report.misses].filter((f) => !kind || f.kind === kind).map((f) => f.msg) : [];
// unknown species: penguin / kangaroo are declined or unused by the parser, and the report says the sprite model could draw them
ok(flagsOf('unknown_species').some((m) => /penguin/.test(m) && /could draw/.test(m)), 'unknown_species: penguin reported as drawable but unknown to the parser');
ok(flagsOf('unknown_species').some((m) => /kangaroo/.test(m)), 'unknown_species: kangaroo reported');
ok(flagsOf('mixed_known_unknown').some((m) => /dragon/.test(m)) && flagsOf('mixed_known_unknown').some((m) => /unicorn/.test(m)), 'mixed: dragon and unicorn reported');
// unknown verbs: presence beats fall back to stand (or walk when the verb implies motion), and are listed
const uv = P.unknown_verbs;
if (uv) {
  const beats = uv.story.scenes.flatMap((sc) => sc.beats);
  ok(beats.filter((b) => b.fallback).length >= 3, `unknown_verbs: >= 3 fallbacks (${beats.filter((b) => b.fallback).map((b) => b.fallback.from + '->' + b.fallback.to).join(', ')})`);
  ok(beats.filter((b) => b.fallback).every((b) => b.do === 'stand' || b.do === 'walk'), 'unknown_verbs: fallbacks are stand / walk');
  ok(flagsOf('unknown_verbs', 'verb').some((m) => /juggles/.test(m)), 'unknown_verbs: "juggles" flagged');
}
// dialogue: three lines in bubbles, in order
const dl = P.dialogue;
if (dl) {
  const speech = dl.scenes.flatMap((s) => s.tl.speech.map((l) => l.text));
  ok(speech.join('|') === 'Hello there!|Go away, I am fishing.|How rude.', `dialogue: bubbles in order (${speech.join('|')})`);
  ok(dl.story.sentences[1].includes('"Hello there!"'), `dialogue: the subtitle sentence keeps its quote (${dl.story.sentences[1]})`);
}
// many characters: everyone on the ground, spread out (no two start at the same spot), the world widens
const mc = P.many_characters;
if (mc) {
  const s = mc.scenes[0];
  ok(s.sc.cast.length >= 10, `many_characters: ${s.sc.cast.length} cast`);
  const xs = s.tl.actors.map((a) => Math.round(a.x[0]) + ':' + Math.round(a.y[0]));
  ok(new Set(xs).size === xs.length, 'many_characters: distinct start spots');
  ok(s.env.worldW > 2 * 192, `many_characters: wider world (${s.env.worldW})`);
}
// no animals: one backdrop scene whose subtitles are the sentences
const na = P.no_animals;
if (na) {
  ok(na.story.scenes.length === 1 && !na.story.scenes[0].cast.length, 'no_animals: one empty backdrop scene');
  const subs = new Set(Array.from({ length: na.scenes[0].tl.ticks }, (_, k) => frameState(na.scenes[0].tl, k, na.story.sentences).subtitle));
  ok(na.story.sentences.every((x) => subs.has(x)), `no_animals: every sentence shown as a subtitle (${[...subs].join(' | ')})`);
}
// multi-scene / long stories
ok(P.multi_scene && P.multi_scene.story.scenes.length >= 2, 'multi_scene: several scenes');
ok(P.long_story && P.long_story.story.scenes.length >= 3 && P.long_story.report.totals.beats >= 12, 'long_story: several scenes, many beats');
// late entrants walk in: the squirrel (first seen in sentence 6) starts off stage, then is on
if (P.long_story) {
  const s = P.long_story.scenes[0], sq = s.tl.actors.find((a) => a.id === 'squirrel');
  ok(sq && !sq.on[0] && sq.on.includes(1), 'long_story: the squirrel walks in later');
}

// ------------------------------------------------------------------------------------------------ species / verb fallbacks
{
  const r = (w) => resolveSpecies(w, opts);
  ok(r('lion').status === 'known' && r('lion').caption === castCaption('lion'), 'lion is known');
  ok(r('penguin').status === 'vocab' && r('penguin').caption === 'side-view penguin walking', `penguin: in the sprite vocab -> "side-view penguin walking" (${r('penguin').caption})`);
  ok(r('wolves').species === 'wolf' && r('wolves').status === 'nearest', 'wolves -> wolf');
  ok(r('wolfs').species === 'wolf', 'wolfs -> wolf');
  ok(r('zebre').species === 'zebra' && r('zebre').status === 'nearest', `zebre -> zebra (${r('zebre').species})`);
  ok(r('polar bear').species === 'bear', 'polar bear -> bear');
  ok(r('qwxzzy').status === 'default' && r('qwxzzy').species === 'dog', 'nonsense -> default dog');
  ok(r('').status === 'default' && r(null).status === 'default' && r(42).status === 'default', 'empty / non-string species -> default');
  ok(resolveSpecies('bench', opts).status !== 'vocab', 'bench is not a creature');
  ok(resolveSpecies('kangaroo').status === 'vocab', 'without a vocab, unknown words are trusted');
  ok(verbFallback('waddles').do === 'walk' && verbFallback('slithered away').do === 'walk' && verbFallback('ponders the moon').do === 'stand', 'verb fallback: motion -> walk, else stand');
  ok(verbFallback('meets at dusk it', { rel: 'meet', hasTarget: true }).do === 'walk', 'presence with a target -> walk to it');
  const st = normalizeStory({ scenes: [{ cast: [{ id: 'a', species: 'dog' }, { id: 'b', species: 'cat' }], beats: [{ who: 'a', do: 'swim', rel: 'toward', target: 'b' }, { who: ['b'], do: 'sneeze' }, { who: ['zz'], do: 'walk' }, { who: ['a'], do: 'walk', rel: 'into' }] }] });
  const b = st.scenes[0].beats;
  ok(b.length === 3 && b[0].do === 'walk' && b[0].rel === 'toward' && b[1].do === 'stand' && b[2].rel === null, `unknown verbs / rels fall back (${b.map((x) => x.do + '/' + x.rel).join(' ')})`);
  ok(st.notes.some((x) => x.kind === 'verb' && /swim/.test(x.msg)) && st.notes.some((x) => x.kind === 'rel' && /into/.test(x.msg)) && st.notes.some((x) => x.kind === 'who'), 'fallbacks are noted');
}

// ------------------------------------------------------------------------------------------------ fuzz: malformed / extreme IR never throws
{
  let seed = 7;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  const pick = (a) => a[Math.floor(rnd() * a.length)];
  const junk = [null, undefined, 0, -1, 1e9, NaN, '', 'x', [], {}, [null], { a: 1 }, true, 'none', 'walk', 'toward', 'meet', '<b>'];
  const words = ['lion', 'zebra', 'penguin', 'qq', '', 'dog', 'Wolves', 'polar bear', 42, null];
  const verbs = ['walk', 'gallop', 'none', 'say', 'think', 'swim', 'fly', '', null, 7, 'jump', 'turn', 'exit', 'enter', 'graze', 'hide', 'wait'];
  const rels = ['toward', 'away', 'chase', 'follow', 'exit', 'at', 'to', 'meet', 'into', null, '', 5];
  const cases = [null, undefined, 42, 'text', [], {}, { scenes: null }, { scenes: [null, 1, 'x', {}] }, { scenes: [{ cast: 'lion', beats: 'walk' }] }, { sentences: 'x', scenes: [{ beats: [{}] }] }];
  for (let c = 0; c < 60; c++) {
    const nS = Math.floor(rnd() * 4), ir = { scenes: [], sentences: [], declined: [pick(words)], unknown: [pick(verbs)], trace: [pick(junk)], unseen: [{ s: 0, word: pick(words) }, pick(junk)] };
    let s = 0;
    for (let k = 0; k < nS; k++) {
      const cast = Array.from({ length: Math.floor(rnd() * 7) }, (_, j) => rnd() < 0.1 ? pick(junk) : { id: rnd() < 0.1 ? pick(junk) : 'a' + j, species: pick(words), pose: pick(['sit', 'lie', 'fly', null]) });
      const ids = cast.map((x) => x && x.id);
      const beats = Array.from({ length: Math.floor(rnd() * 9) }, () => rnd() < 0.05 ? pick(junk) : { who: rnd() < 0.1 ? pick(junk) : [pick(ids)], do: pick(verbs), rel: pick(rels), target: rnd() < 0.5 ? [pick(ids)] : pick(junk), text: rnd() < 0.3 ? pick(junk) : 'hi', s: rnd() < 0.1 ? pick(junk) : s++, sync: pick(['with', null, 1]), for: pick([undefined, -3, 0, 2, 1e6]), dist: pick([undefined, -50, 0, 1e5]), verb: pick(['ponders', 'runs off', null]), prop: pick([undefined, { kind: 'tree', rel: 'on' }, 'x']), dest: pick([undefined, 'home']) });
      ir.scenes.push({ place: pick(['savanna', 'beach', null, 3, 'snowy']), time: pick(['night', 'noon', null]), caption: pick(['Later', null, 5]), cast, beats });
    }
    for (let i = 0; i < s + 1; i++) ir.sentences.push(rnd() < 0.1 ? pick(junk) : { i, text: `Sentence ${i} zq0qz.`, beats: 1, animals: 1 });
    cases.push(ir);
  }
  let thrown = 0, longest = 0;
  for (const [i, ir] of cases.entries()) {
    try {
      const r = await play(ir, 'A "quoted" story.');
      for (const s of r.scenes) longest = Math.max(longest, s.tl.ticks);
    } catch (e) { thrown++; if (thrown < 4) console.log('fuzz case', i, JSON.stringify(ir).slice(0, 300), e.stack); }
  }
  ok(!thrown, `fuzz: ${cases.length} malformed IRs play without an exception (${thrown} threw)`);
  ok(longest <= MAX_SCENE_TICKS, `fuzz: scenes stay bounded (${longest} ticks)`);
}

// ------------------------------------------------------------------------------------------------ a long story: many scenes, many cast
{
  const sp = ['lion', 'zebra', 'giraffe', 'elephant', 'dog', 'cat', 'fox', 'rabbit', 'bear', 'wolf', 'deer', 'horse'];
  const verbs = ['walk', 'trot', 'gallop', 'graze', 'sit', 'alert', 'jump', 'none', 'say'];
  const ir = { scenes: [], sentences: [] };
  let s = 0;
  for (let k = 0; k < 12; k++) {
    const cast = sp.map((x, j) => ({ id: j ? `${x}${k}` : x, species: x }));
    const beats = [];
    for (let j = 0; j < 14; j++) {
      const who = cast[(j * 5 + k) % cast.length].id, tgt = cast[(j * 7 + 3) % cast.length].id;
      beats.push({ who: [who], do: verbs[(j + k) % verbs.length], rel: j % 3 ? 'toward' : 'away', target: tgt === who ? [] : [tgt], text: 'Look!', s, verb: 'wanders about' });
      ir.sentences.push({ i: s, text: `Sentence ${s}.`, beats: 1, animals: 1 }); s++;
    }
    ir.scenes.push({ place: ['savanna', 'forest', 'meadow', 'snow'][k % 4], time: ['day', 'night', 'dusk'][k % 3], caption: k ? `Part ${k + 1}` : null, cast, beats });
  }
  const t0 = Date.now();
  let r = null, err = null;
  try { r = await play(ir, ''); } catch (e) { err = e; }
  ok(!err, `long synthetic story (12 scenes x 12 cast x 14 beats) plays ${err ? err.stack : ''}`);
  if (r) {
    ok(r.scenes.length === 12 && r.scenes.every((x) => x.tl.ticks <= MAX_SCENE_TICKS), `long story: 12 bounded scenes (${r.scenes.map((x) => (x.tl.ticks / STORY_FPS).toFixed(0)).join(' ')} s)`);
    const started = r.scenes.reduce((a, x) => a + x.tl.beats.filter((b) => b.start != null).length, 0);
    ok(started >= 0.8 * 12 * 14, `long story: most beats play within the scene limit (${started}/${12 * 14})`);
    console.log(`long story compiled in ${Date.now() - t0} ms`);
  }
}

console.log(`${n - fails}/${n} parser-story checks passed`);
if (fails) process.exit(1);
