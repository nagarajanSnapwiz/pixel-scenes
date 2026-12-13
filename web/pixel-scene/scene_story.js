// scene_story.js -- "Level A" story mode: story beats (the animal-rigs story IR) -> a pixel scene + a deterministic per-actor timeline.
//
// ES module, no DOM. Depends only on scene_camera.js (parallax model) and scene_pose.js (pose names / timings).
//
// Input: a story file (web/pixel-scene/stories/*.json) in the IR of animal-rigs motion/py/parse_story.py
//   { title, text, sentences:[...], scenes:[{ place, time, caption, cast:[{id, species, pose?}],
//                                             beats:[{who:[ids], do, rel?, target?:[ids], text?, sync?, s?}],
//                                             setup?: { world, weather, layers, props:[...], cast:{id:{x, d, face, off, side}} } }] }
//   plus a small per-scene `setup` header (positions, props, world width). Optional beat extensions: for (s), dist (px), stop (px),
//   dir ('left'|'right'), gait (enter / exit gait).
// Output:
//   storySceneGraph(scene)         -> scene-graph v4 text (setting / layer lines from place + time, one `obj` per cast member + props)
//   compileTimeline(scene, env)    -> timeline: per tick and actor { x (world px), y (foot row), face, on, mode, mode start, phase, ... },
//                                     the camera x per tick, speech lines, beat start / end ticks, subtitles. Pure, deterministic.
//   frameState(tl, t)              -> { camX, actors: [...], speech: [...], subtitle, beat }   (t may be fractional: positions interpolate)
//
// Semantics mirror animal-rigs motion/js/director.js where sensible: beats run in list order; `sync: 'with'` starts a beat together
// with the previous one, otherwise it starts once the previous beat group has finished (open-ended moves -- away / chase / follow /
// exit / free gaits -- release the next beat after LEAD ticks and keep running). A new beat for a busy actor interrupts what it was
// doing (except a jump or a turn, which finish first). Gaits turn the actor around first when they head the other way. Holds are
// states: the pose stays until the actor's next action. say / think hold the pose while a bubble shows the line (director lineTime).
//   toward / to / at  move next to the (nearest) target, matching its depth      chase   close in at the gait's speed; keep pace once
//   away              run directly away from the targets (a group shares one way)          caught; ends when the quarry has stopped
//   follow            trail the leader at an offset at whatever gait that needs; leaves the stage when the leader does
//   exit              leave the frame (the camera lets go of a leaver)           enter / off-stage actors walk in from beyond the frame edge
// World: x in world px 0..worldW (x / worldW is the fraction of every ground row's parallax layer, scene_camera.js), y = foot row.
// The camera follows the active beat's actors (who + targets; their midpoint, the subject kept in frame) with a critically damped spring.
import { VIEW_W, VIEW_H } from "./scene_camera.js";
import { HOLD_POSES, GAIT_POSES, JUMP_TICKS, TURN_TICKS, POSES, ICONS, iconForVerb } from "./scene_pose.js";

export const STORY_FPS = 12;
export const INTRO = 8, GAP = 2, LEAD = 12, TAIL = 20, MAX_SCENE_TICKS = STORY_FPS * 70;
export const SPEED = Object.freeze({ walk: 1.5, trot: 2.6, gallop: 4.0, bound: 3.4, sneak: 0.8, glide: 2.4, drive: 3.0 });   // world px / tick for a scale-3 actor
export const STRIDE = Object.freeze({ walk: 12, trot: 15.6, gallop: 16, bound: 20.4, sneak: 9, glide: 14, drive: 10 });      // px travelled per stride cycle
const BOUND_CYCLE = 6;                                                                             // ticks per hop (1 ground, 4 air, 1 land)
export const HOLD_TICKS = Object.freeze({ stand: 16, alert: 16, sit: 24, lie: 24, crouch: 18, graze: 30, bow: 18, rear: 16, sleep: 30 });
const REVERT = new Set(["rear", "bow"]);                                                           // momentary holds fall back to stand
export const MOVE_DIST = Object.freeze({ walk: 60, trot: 90, gallop: 150, bound: 120, sneak: 45, glide: 90, drive: 150 });   // free gaits / away runs (scale 3)
export const VERBS = [...HOLD_POSES, ...GAIT_POSES, "jump", "turn", "wait", "say", "think", "enter", "exit", "hide"];
const LONG_RELS = new Set(["away", "chase", "follow", "exit"]);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const lineTicks = (text) => Math.round(STORY_FPS * clamp(1.1 + 0.06 * String(text || "").length, 1.6, 5));   // director.js lineTime

// ------------------------------------------------------------------------------------------------ species -> sprite captions
// Every word is in the mini-pixel-art vocab. "side-view X walking" gives a standing quadruped; the model draws side views facing LEFT
// (checked on all of these), so cast bitmaps are mirrored once to face +x (native) and then flipped by heading.
// size: director.js ACTOR_SIZE (relative body length); render scale: 2 below .6, 3 up to 1.3, 4 above.
export const SPECIES = {
  mouse: 0.28, squirrel: 0.34, rabbit: 0.42, monkey: 0.44, cat: 0.54, fox: 0.58, raccoon: 0.63, dog: 0.64, pig: 0.70,
  sheep: 0.72, panda: 0.82, leopard: 0.84, wolf: 0.84, cheetah: 0.88, deer: 0.90, antelope: 0.88, gazelle: 0.88, lion: 1.00, tiger: 1.04,
  bear: 1.02, zebra: 1.02, horse: 1.10, cow: 1.12, hippo: 1.18, rhino: 1.22, giraffe: 1.45, elephant: 1.55, goat: 0.7, camel: 1.3
};
const CAPTION_WORD = { antelope: "gazelle" };
const CAPTION_OVERRIDE = { tiger: "side-view tiger standing" };
export function castCaption(species) {
  const s = String(species || "").toLowerCase();
  return CAPTION_OVERRIDE[s] || `side-view ${CAPTION_WORD[s] || s} walking`;
}
export const DEFAULT_SPECIES = "dog";
const IRREGULAR = { mice: "mouse", geese: "goose", oxen: "ox", wolves: "wolf", calves: "calf", sheep: "sheep", deer: "deer", fish: "fish" };
// singular candidates for a word ("wolves" -> wolves, wolf, wolve, ...), most specific first
function singulars(w) {
  const out = [w];
  if (IRREGULAR[w]) out.push(IRREGULAR[w]);
  if (w.endsWith("ves")) out.push(w.slice(0, -3) + "f", w.slice(0, -3) + "fe");
  if (w.endsWith("ies")) out.push(w.slice(0, -3) + "y");
  if (w.endsWith("es")) out.push(w.slice(0, -2));
  if (w.endsWith("s") && !w.endsWith("ss")) out.push(w.slice(0, -1));
  return out;
}
function editDistance(a, b) {
  if (Math.abs(a.length - b.length) > 3) return 99;
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    prev = cur;
  }
  return prev[b.length];
}
// A creature word the sprite model can draw: in its closed vocab and (when the vocab priors are known) animated as a living thing.
const isCreature = (w, vocab, priors) => !!w && (!vocab || vocab.has(w)) && (!priors || !priors.anim || priors.anim[w] === "breathe");
// Species of any story (hand-written or parser output) -> what is drawn.
//   opts.vocab: Set of the sprite model's words (simple.html gets it from the diffuser), opts.priors: vocab_priors.json ({anim})
//   -> { asked, species, word, caption, status, note }
//   status  known    a SPECIES-table animal (tuned caption, size)
//           vocab    not in the table, but the sprite model knows the word ("side-view <word> walking", default size)
//           nearest  not drawable as written: the closest known word (plural / typo, edit distance), e.g. "wolfs" -> wolf
//           default  nothing close: drawn as DEFAULT_SPECIES
// Without opts.vocab every non-table word is trusted as `vocab` (the sprite model maps unknown words to UNK, it does not fail).
export function resolveSpecies(species, opts = {}) {
  const asked = String(species ?? "").toLowerCase().trim().replace(/[^a-z\- ]/g, "").replace(/\s+/g, " ");
  const vocab = opts.vocab instanceof Set ? opts.vocab : Array.isArray(opts.vocab) ? new Set(opts.vocab) : null;
  const priors = opts.priors || null;
  const known = (w) => Object.prototype.hasOwnProperty.call(SPECIES, w);
  const make = (w, status, note) => ({ asked, species: w, word: w, caption: castCaption(w), status, note });
  if (!asked) return make(DEFAULT_SPECIES, "default", `no species given: drawn as ${DEFAULT_SPECIES}`);
  const head = asked.split(" ").pop();
  for (const w of singulars(head)) if (known(w)) return make(w, w === asked ? "known" : "nearest", w === asked ? null : `"${asked}" drawn as ${w}`);
  if (/^[a-z]+(-[a-z]+)?$/.test(asked) && (vocab ? isCreature(asked, vocab, priors) : true)) {
    const r = make(asked, "vocab", vocab ? `"${asked}" is not a tuned species; the sprite model knows the word` : `"${asked}" is not a tuned species (sprite vocab not checked)`);
    return r;
  }
  for (const w of singulars(head)) if (w !== asked && vocab && isCreature(w, vocab, priors)) return make(w, "nearest", `"${asked}" drawn as "${w}" (singular in the sprite vocab)`);
  // nearest known word by edit distance: the tuned species first, then any creature word of the sprite vocab
  const lim = Math.max(1, Math.floor(head.length / 4));
  let best = null;
  const consider = (w, pri) => { const d = editDistance(head, w); if (d <= lim && (!best || d < best.d || (d === best.d && pri < best.pri))) best = { w, d, pri }; };
  for (const w of Object.keys(SPECIES)) consider(w, 0);
  if (vocab) for (const w of vocab) if (/^[a-z]+$/.test(w) && isCreature(w, vocab, priors)) consider(w, 1);
  if (best) return make(best.w, "nearest", `"${asked}" is not in the sprite vocab: nearest known word "${best.w}"`);
  return make(DEFAULT_SPECIES, "default", `"${asked}" is not in the sprite vocab and nothing is close: drawn as ${DEFAULT_SPECIES}`);
}
export function castScale(species) {
  const z = SPECIES[String(species || "").toLowerCase()] ?? 0.8;
  return z < 0.6 ? 2 : z <= 1.3 ? 3 : 4;
}
// caption-only prior for the native facing (-1 = left for side-view captions). Rendering uses the pixel detector
// scene_anim.spriteFacing on the actual sprite instead; this is kept for callers without pixels.
export function captionFacing(caption) { return /side-view/.test(caption) ? -1 : 1; }

// ------------------------------------------------------------------------------------------------ places -> scene graph
// layer words are in the vocab; props are bounded things (objs) placed behind the action
export const PLACES = {
  savanna: { setting: "savanna", far: "hill ~rolling", ground: "dry grass", props: [{ id: "tree", caption: "acacia tree", size: "large", x: 7.6, d: 1.5, anim: "sway" }, { id: "bush", caption: "dry bush", size: "small", x: 2.2, d: 1, anim: "sway" }] },
  meadow: { setting: "meadow", far: "hill ~rolling", ground: "green grass", props: [{ id: "bush", caption: "green bush", size: "small", x: 2.5, d: 1.2, anim: "sway" }, { id: "tree", caption: "oak tree", size: "large", x: 8.2, d: 1, anim: "sway" }] },
  forest: { setting: "forest", far: "pine forest ~spiky", ground: "grass", props: [{ id: "pine", caption: "pine tree", size: "large", x: 1.6, d: 1, anim: "sway" }, { id: "pine2", caption: "pine tree", size: "large", x: 6.4, d: 0.6, anim: "sway" }] },
  snow: { setting: "snowy field", far: "snowy mountain ~jagged", ground: "snow", props: [{ id: "pine", caption: "snowy pine tree", size: "large", x: 2, d: 0.8, anim: "sway" }, { id: "pine2", caption: "snowy pine tree", size: "large", x: 8.4, d: 1.2, anim: "sway" }] },
  river: { setting: "river", far: "hill ~rolling", water: "river", ground: "grass", props: [{ id: "reeds", caption: "green bush", size: "small", x: 3, d: 0.6, anim: "sway" }] },
  park: { setting: "park", far: "tree ~spiky", ground: "green grass", props: [{ id: "tree", caption: "oak tree", size: "large", x: 3, d: 0.8, anim: "sway" }] },
  field: { setting: "field", far: "hill ~rolling", ground: "grass", props: [{ id: "fence", caption: "wooden fence", size: "medium", x: 5, d: 0.4, anim: "none" }] },
  desert: { setting: "desert", far: "sand dune ~rolling", ground: "sand", props: [{ id: "cactus", caption: "green cactus", size: "small", x: 7, d: 1, anim: "sway" }] }
};
const PLACE_ALIAS = { snowy: "snow", "snowy field": "snow", woods: "forest", grassland: "meadow", plain: "savanna", plains: "savanna", pond: "river", lake: "river", farm: "field" };
export function resolvePlace(place) {
  const p = String(place || "").toLowerCase().trim();
  return PLACES[p] ? p : PLACES[PLACE_ALIAS[p]] ? PLACE_ALIAS[p] : "meadow";
}
const TIMES = ["day", "night", "dawn", "dusk"];
const sizeOf = (sp) => { const z = SPECIES[sp] ?? 0.8; return z < 0.6 ? "small" : z <= 1.3 ? "medium" : "large"; };

const MAX_GRAPH_OBJS = 8;
// Scene graph v4 text for one story scene (SPEC.md): setting / layers from place + time, one obj per cast member, props behind.
export function storySceneGraph(scene) {
  const setup = scene.setup || {};
  const pk = resolvePlace(scene.place);
  const P = { ...PLACES[pk], ...(setup.layers || {}) };
  const time = TIMES.includes(scene.time) ? scene.time : "day";
  const weather = ["clear", "rain", "snow", "fog", "storm"].includes(setup.weather) ? setup.weather : "clear";
  const lines = [`setting: ${P.setting} | time: ${time} | weather: ${weather}`, `layer sky: ${time === "night" ? "night sky" : "sky"}`];
  if (P.far) lines.push(`layer far: ${P.far}`);
  if (P.water) lines.push(`layer water: ${P.water}`);
  lines.push(`layer ground: ${P.ground}`);
  const castLines = (scene.cast || []).map((c) => `obj ${c.id}: ${c.caption || castCaption(c.species)} [${sizeOf(c.species)}] ~breathe`);
  const propLines = storyProps(scene).map((p) => `obj ${p.id}: ${p.caption} [${p.size || "medium"}] ~${p.anim || "none"}`);
  // the compiler keeps 8 objs: with a big cast the props go first (the cast is animated from scene.cast either way, not from the graph)
  lines.push(...(castLines.length + propLines.length > MAX_GRAPH_OBJS ? [...propLines, ...castLines] : [...castLines, ...propLines]));
  return lines.join("\n");
}
export function storyProps(scene) {
  const setup = scene.setup || {};
  const castIds = new Set((scene.cast || []).map((c) => c.id));
  const props = Array.isArray(setup.props) ? setup.props : PLACES[resolvePlace(scene.place)].props;
  return props.filter((p) => p && p.id && !castIds.has(p.id));
}

// ------------------------------------------------------------------------------------------------ normalise
// Verbs the timeline does not know (parser `none` beats, or any other word): a verb that implies going somewhere becomes a walk, anything
// else a stand -- and the story's `notes` say so. Head word of the verb phrase, with simple inflections stripped.
export const MOTION_VERBS = new Set(("go come arrive move travel wander head return roam stroll amble saunter waddle slither swim fly soar glide swoop climb crawl creep " +
  "sneak prowl stalk slink march step leave depart approach visit migrate scurry scamper scuttle dart zoom rush hurry race dash sprint jog run walk trot gallop " +
  "lope canter prance hop skip leap bound bounce jump spring pounce chase pursue follow flee escape retreat dodge rush charge stampede cross pass enter exit circle " +
  "patrol ride paddle wade dive sail slide skate roll tumble drift float plod trudge tiptoe shuffle stagger limp hobble lumber stride hike trek tramp waltz dance " +
  "skitter zigzag swerve weave meander rove ramble drive fly flutter flap hurtle bolt scramble clamber bustle").split(" "));
function verbHead(v) {
  const w = String(v || "").toLowerCase().trim().split(/[^a-z]+/).filter(Boolean)[0] || "";
  const cands = [w];
  for (const [cut, add] of [["ies", "y"], ["es", ""], ["s", ""], ["ing", ""], ["ing", "e"], ["ed", ""], ["ed", "e"], ["d", ""]]) if (w.length > cut.length + 2 && w.endsWith(cut)) cands.push(w.slice(0, -cut.length) + add);
  if (/(.)\1(ed|ing)$/.test(w)) cands.push(w.replace(/(.)\1(ed|ing)$/, "$1"));
  return { word: w, lemma: cands.find((c) => MOTION_VERBS.has(c)) || cands[cands.length > 1 ? 1 : 0] };
}
export function verbFallback(verb, { rel = null, hasTarget = false } = {}) {
  const h = verbHead(verb);
  if (MOTION_VERBS.has(h.lemma) || MOTION_VERBS.has(h.word)) return { do: "walk", why: `"${h.lemma}" implies motion` };
  if (hasTarget && (rel === "meet" || rel === "toward" || rel === "to" || rel === "at" || rel === "chase" || rel === "follow")) return { do: "walk", why: `involves another animal (${rel}): goes to it` };
  if (rel === "away" || rel === "exit") return { do: "walk", why: `moves ${rel}` };
  return { do: "stand", why: "no pose for it, no motion implied" };
}
const RELS = new Set(["toward", "to", "at", "chase", "away", "follow", "exit"]);
const REL_ALIAS = { meet: "toward", towards: "toward", after: "chase", from: "away", behind: "follow", with: "follow" };
const asList = (v) => (Array.isArray(v) ? v : v == null ? [] : [v]).filter((x) => typeof x === "string" || typeof x === "number").map(String);
const isObj = (o) => !!o && typeof o === "object" && !Array.isArray(o);

// story JSON (bundled, hand-written or parser output: anything) -> { title, sentences, scenes:[{ ..., beats normalised }], errors, notes }
//   opts: { vocab, priors } for the cast vocab check (resolveSpecies)
//   errors  invalid input (bundled stories must have none)
//   notes   [{ scene, beat?, kind, msg }] every substitution made so arbitrary input still plays: kind = species | verb | rel | who | target |
//           cast | scene. Never throws.
export function normalizeStory(src, opts = {}) {
  const errors = [], notes = [];
  if (!isObj(src)) { errors.push("story is not an object"); src = {}; }
  const note = (scene, beat, kind, msg) => notes.push(beat == null ? { scene, kind, msg } : { scene, beat, kind, msg });
  const story = { title: String(src.title || "story"), text: String(src.text || ""), source: typeof src.source === "string" ? src.source : "",
    sentences: Array.isArray(src.sentences) ? src.sentences.map((x) => (isObj(x) ? String(x.text ?? "") : String(x ?? ""))) : [], scenes: [], errors, notes };
  (Array.isArray(src.scenes) ? src.scenes : []).forEach((sc, si) => {
    if (!isObj(sc)) { errors.push(`scene ${si} is not an object`); return; }
    const cast = [], ids = new Set();
    for (const c of Array.isArray(sc.cast) ? sc.cast : []) {
      if (!isObj(c) && typeof c !== "string") continue;
      const id = String(isObj(c) ? c.id ?? c.species ?? "" : c).trim();
      if (!id || ids.has(id)) { if (id) note(si, null, "cast", `duplicate cast id "${id}" dropped`); continue; }
      const r = resolveSpecies(isObj(c) && c.species != null ? c.species : id.replace(/\d+$/, ""), opts);
      if (r.status !== "known") note(si, null, "species", `${id}: ${r.note}`);
      ids.add(id);
      cast.push({ id, species: r.species, asked: r.asked, caption: r.caption, speciesStatus: r.status, pose: isObj(c) && HOLD_POSES.includes(c.pose) ? c.pose : "stand" });
    }
    const beats = [];
    (Array.isArray(sc.beats) ? sc.beats : []).forEach((b, bi) => {
      if (!isObj(b)) { errors.push(`scene ${si} beat ${bi}: not an object`); return; }
      const who = asList(b.who).filter((id) => { if (!ids.has(id)) { errors.push(`scene ${si} beat ${bi}: who "${id}" not in cast`); note(si, bi, "who", `"${id}" is not in the cast: dropped from the beat`); } return ids.has(id); });
      const target = asList(b.target).filter((id) => { if (!ids.has(id)) { errors.push(`scene ${si} beat ${bi}: target "${id}" not in cast`); note(si, bi, "target", `target "${id}" is not in the cast: dropped`); } return ids.has(id); });
      let verb = typeof b.do === "string" ? b.do.toLowerCase() : "";
      let rel = typeof b.rel === "string" ? b.rel.toLowerCase() : null;
      const orig = { do: verb || String(b.do ?? ""), rel, verb: typeof b.verb === "string" ? b.verb : null };
      let fallback = null;
      if (rel && !RELS.has(rel)) {
        const to = REL_ALIAS[rel] || null;
        note(si, bi, "rel", to ? `rel "${rel}" played as "${to}"` : `rel "${rel}" not supported: dropped`);
        rel = to;
      }
      if (!VERBS.includes(verb)) {
        const phrase = verb === "none" || !verb ? orig.verb || verb || "?" : verb;
        const fb = verbFallback(phrase, { rel: orig.rel, hasTarget: target.length > 0 });
        const what = verb === "none" ? `"${phrase}" (parser: presence only)` : `unknown verb "${phrase}"`;
        note(si, bi, "verb", `${what} -> ${fb.do} (${fb.why})`);
        if (verb !== "none") errors.push(`scene ${si} beat ${bi}: unknown verb "${verb}"`);
        fallback = { from: phrase, to: fb.do, why: fb.why };
        verb = fb.do;
        if (verb === "stand") rel = null;
        else if (!rel && target.length) rel = "toward";
      }
      if (!who.length) { note(si, bi, "who", `beat "${orig.do}" has nobody in the cast to do it: skipped`); return; }
      if ((verb === "say" || verb === "think") && (b.text == null || String(b.text).trim() === "")) note(si, bi, "verb", `${verb} without words: shows "..."`);
      beats.push({ i: beats.length, src: bi, who, do: verb, rel: rel || null, target, text: b.text != null ? String(b.text) : "", sync: b.sync === "with" ? "with" : null,
        s: Number.isFinite(b.s) ? b.s : null, for: Number.isFinite(b.for) ? b.for : null, dist: Number.isFinite(b.dist) ? b.dist : null,
        stop: Number.isFinite(b.stop) ? b.stop : null, depth: Number.isFinite(b.depth) ? b.depth : null, dir: b.dir === "left" ? -1 : b.dir === "right" ? 1 : 0, gait: GAIT_POSES.includes(b.gait) ? b.gait : null,
        orig, fallback });
    });
    if (!cast.length) note(si, null, "scene", "no cast: the scene plays as a backdrop with its sentences as subtitles");
    else if (!beats.length) note(si, null, "scene", "no beats: the cast stands while the sentences show as subtitles");
    const lines = asList(sc.lines);
    story.scenes.push({ place: typeof sc.place === "string" ? sc.place : null, time: TIMES.includes(sc.time) ? sc.time : "day", caption: typeof sc.caption === "string" && sc.caption ? sc.caption : null,
      cast, beats, lines, setup: isObj(sc.setup) ? sc.setup : {} });
  });
  if (!story.scenes.length) {
    note(0, null, "scene", "no scenes: a single backdrop scene shows the text");
    story.scenes.push({ place: null, time: "day", caption: null, cast: [], beats: [], lines: story.sentences.length ? story.sentences.slice() : story.text ? [story.text] : [], setup: {} });
  }
  return story;
}

// ------------------------------------------------------------------------------------------------ timeline
// env: { worldW, par (scene_camera makeParallax), ground: { yTop, yEnd } (foot rows actors may use), sizes: { id: { w, h, scale } } }
export function compileTimeline(scene, env) {
  const worldW = env.worldW, par = env.par, M = Math.max(0, worldW - VIEW_W);
  const yLo = env.ground.yTop + 0.22 * (env.ground.yEnd - env.ground.yTop), yHi = env.ground.yEnd - 3;
  const f = (y) => par.rowFactor(y);
  const LW = (y) => par.layerW(f(y));
  const toScreen = (X, y, camX) => (X / worldW) * LW(y) - camX * f(y);
  const toWorld = (sx, y, camX) => ((sx + camX * f(y)) / LW(y)) * worldW;
  const setup = scene.setup || {};
  const cs = setup.cast || {};
  const beats = scene.beats;
  const isV5 = beats.some((b) => b.motion);
  // ---- actors
  const actors = scene.cast.map((c, k) => {
    const s = cs[c.id] || {};
    const sc0 = Number.isFinite(s.scale) ? s.scale : castScale(c.species);
    const sz = (env.sizes && env.sizes[c.id]) || { w: 14 * sc0, h: 13 * sc0, scale: sc0 };
    const n = scene.cast.length;
    const d = Number.isFinite(s.d) ? s.d : 5 + ((k % 3) - 1) * 1.5;
    // v5 setups give absolute world positions (X world px, y foot row, alt px above it) taken from the compiled layout
    const y = Number.isFinite(s.y) ? clamp(s.y, env.ground.yTop, VIEW_H - 1) : clamp(env.ground.yTop + (clamp(d, 0, 10) / 10) * (env.ground.yEnd - env.ground.yTop), yLo, yHi);
    const xn = Number.isFinite(s.x) ? s.x : 5 + (k - (n - 1) / 2) * (n > 1 ? Math.min(1.2, 8.4 / (n - 1)) : 0);   // a big cast spreads over the world
    const alt0 = Number.isFinite(s.alt) ? Math.max(0, s.alt) : 0;
    return {
      id: c.id, species: c.species, w: sz.w, h: sz.h, sf: 0.5 + (Number.isFinite(s.X) ? Math.max(2, sz.scale || sc0) : sz.scale || sc0) / 6,
      X: Number.isFinite(s.X) ? s.X : (clamp(xn, 0, 10) / 10) * worldW, y, face: s.face === "left" ? -1 : 1, on: !s.off, side: s.side === "right" ? 1 : s.side === "left" ? -1 : 0,
      mode: c.pose || "stand", modeT0: -100, prev: null, phase: 0, boundT: 0,
      act: null, queue: [], turn: null, jump: null, vx: 0, vy: 0, lastX: 0, lastY: 0, everOn: !s.off,
      // v5 state: alt (px above the foot row), bob (this tick's extra lift, render only), scaleK (grow / shrink), vis (dither fade) and
      // its goal, icon, swim (in the water band), attach ({to, dx, dy, alt, kind, faceRel}: moves with another actor), support (stands
      // on top of another actor / thing), hover (stays aloft), flight (a thrown thing in the air), shake (hit), fixed (a prop: never acts)
      alt: alt0, bob: 0, altCtl: false, scaleK: Number.isFinite(s.scale) ? s.scale : 1, vis: s.hidden ? 0 : 1, visGoal: s.hidden ? 0 : 1, gone: false,
      icon: -1, iconT0: 0, iconUntil: -1, swim: false, attach: null, support: null, hover: alt0 > 0 && !s.attachTo && !s.supportBy, flight: null, shakeUntil: -1,
      rigid: !!s.rigid, fixed: !!s.fixed, depth: 0, topK: Number.isFinite(s.topK) ? s.topK : 0.82,
      rec: { x: [], y: [], face: [], on: [], mode: [], modeT0: [], prev: [], phase: [], turnU: [], jumpT: [], jumpH: [], alt: [], scale: [], vis: [], icon: [], iconT: [], sink: [], depth: [], shake: [] }
    };
  });
  const byId = new Map(actors.map((a) => [a.id, a]));
  // initial attachments from the layout (`rel mo in boat`, `rel cat on books`): a rider moves with its carrier, a sitter stands on it
  for (const A of actors) {
    const s = cs[A.id] || {};
    const B = s.attachTo != null ? byId.get(s.attachTo) : null, S = s.supportBy != null ? byId.get(s.supportBy) : null;
    if (B && B !== A) A.attach = { to: B, dx: A.X - B.X, dy: 0.4, alt: Math.max(0, A.alt - B.alt), kind: "ride", faceRel: false };
    else if (S && S !== A) A.support = S;
  }
  const water = env.water && Number.isFinite(env.water.yTop) ? env.water : null;   // rows of a water band (swim, half-submerged mask)
  const inWaterRow = (y) => !!water && y >= water.yTop - 0.5 && y <= water.yEnd + 0.5;
  const hwW = (A) => ((A.w / 2) * worldW) / LW(A.y);                     // half body width in world px at its row
  const gapX = (A, B) => Math.abs(B.X - A.X) - hwW(A) - hwW(B);
  const speedOf = (A, g) => SPEED[g] * A.sf;
  const onStage = (A) => A.on;
  const setMode = (A, m, t) => { if (A.mode === m) return; A.prev = A.mode; A.mode = m; A.modeT0 = t; };
  // ---- beats -> groups
  const groups = [];
  for (const b of beats) { if (b.sync === "with" && groups.length) groups[groups.length - 1].push(b); else groups.push([b]); }
  const beatRun = beats.map(() => ({ start: null, end: null, acts: [] }));
  let gNext = 0;
  const speech = [];
  const camX = [], camState = { x: null, v: 0, focus: [] };
  let endTick = null, t = 0;
  // a scene without beats holds long enough to read its lines (subtitles), one after the other
  const lines = [];
  if (!beats.length) {
    let t0 = INTRO;
    for (const text of (scene.lines || []).filter((x) => String(x).trim())) { const d = lineTicks(text) + STORY_FPS; lines.push({ t0, t1: t0 + d, text: String(text) }); t0 += d; }
  }
  const holdUntil = lines.length ? lines[lines.length - 1].t1 : beats.length ? 0 : INTRO + 2 * STORY_FPS;

  // ---- actions
  function makeAct(A, b, members) {
    const tg = b.target.map((id) => byId.get(id)).filter(Boolean).filter((B) => B !== A);
    if (b.motion) return makeActV5(A, b, members);
    const base = { beat: b.i, kind: null, t0: null, done: false, tg, b, members };
    const verb = b.do;
    if (HOLD_POSES.includes(verb)) return { ...base, kind: "hold", pose: verb, dur: b.for ? Math.round(b.for * STORY_FPS) : HOLD_TICKS[verb] };
    if (verb === "hide") return { ...base, kind: "hold", pose: "crouch", dur: HOLD_TICKS.crouch };
    if (verb === "wait") return { ...base, kind: "wait", dur: Math.round((b.for ?? 1) * STORY_FPS) };
    if (verb === "turn") return { ...base, kind: "turn" };
    if (verb === "say" || verb === "think") return { ...base, kind: "say", speech: verb, text: b.text || "...", dur: b.for ? Math.round(b.for * STORY_FPS) : lineTicks(b.text) };
    if (verb === "jump") return { ...base, kind: "jump" };
    if (verb === "exit") return { ...base, kind: "move", gait: b.gait || "walk", rel: "exit" };
    if (verb === "enter") return { ...base, kind: "enter", gait: b.gait || "walk" };
    // gaits
    let rel = b.rel;
    if (rel === "to" || rel === "at") rel = "toward";
    if (!tg.length && rel !== "exit") rel = rel === "exit" ? "exit" : null;
    return { ...base, kind: "move", gait: verb, rel };
  }
  const interruptible = (A) => !A.act || !(A.act.kind === "jump" || A.act.kind === "turn" || A.turn);
  // an entering actor's spot: its setup position, but at least one body length past the edge it comes from and at most ~45% into the
  // frame (the camera pans to it as it walks in)
  function entrySpot(A, side, spot, cam, x0) {
    const minIn = x0 - side * 2.2 * hwW(A);
    const far = toWorld(side < 0 ? 0.45 * VIEW_W : 0.55 * VIEW_W, A.y, cam);
    return side < 0 ? Math.max(minIn, Math.min(spot, far)) : Math.min(minIn, Math.max(spot, far));
  }
  function beginAct(A, act, t) {
    if (A.act && !A.act.done) finishAct(A, A.act, t, true);
    A.act = act; act.t0 = t; act.travel = 0;
    if (act.v5) {
      if (A.attach && DETACH.has(act.kind)) { A.attach = null; A.hover = false; }
      if (!KEEP_HOVER.has(act.kind) && !(act.kind === "hold" && A.alt > 0 && A.support)) A.hover = false;
      if (A.hidden && act.kind !== "hide" && act.kind !== "fade") { A.hidden = false; A.visGoal = 1; }
      if (A.gone && (act.kind !== "fade" || act.goal > 0)) { A.on = true; A.gone = false; A.visGoal = 1; }   // a vanished actor that acts again fades back in place
      if (A.flight) { A.flight = null; }
    }
    // an actor that is off stage walks in first: from just beyond the frame edge on its side
    if (!A.on) {
      const cam = camState.x ?? 0;
      let side = A.side;
      if (!side) {
        if (act.kind === "move" && act.tg.length) side = Math.sign(toScreen(act.tg[0].X, act.tg[0].y, cam) - VIEW_W / 2) <= 0 ? 1 : -1;
        else side = Math.sign(toScreen(A.X, A.y, cam) - VIEW_W / 2) >= 0 ? 1 : -1;
      }
      const spot = A.X;                                           // its setup position is where it heads
      A.X = toWorld(side < 0 ? -(A.w / 2 + 3) : VIEW_W + A.w / 2 + 3, A.y, cam);
      A.on = true; A.everOn = true; A.face = -side;
      if (act.kind !== "move" && act.kind !== "enter") {
        A.queue.unshift(act);
        A.act = { kind: "enter", gait: "walk", goal: entrySpot(A, side, spot, cam, A.X), t0: t, tg: [], b: act.b, beat: act.beat, members: [A] };
        act.t0 = null;
        return;
      }
      if (act.kind === "enter") act.goal = entrySpot(A, side, spot, cam, A.X);
    } else if (act.kind === "enter") act.goal = A.X;
    act.x0 = A.X;
    beatRun[act.beat].acts.push(act);
  }
  function finishAct(A, act, t, interrupted = false) {
    if (act.done) return;
    act.done = true; act.end = t;
    if (act.kind === "move" || act.kind === "enter") setMode(A, "stand", t);
    if (act.kind === "hold" && !interrupted && REVERT.has(act.pose)) setMode(A, "stand", t);
    if (act.kind === "say" && act.line) act.line.t1 = t;
    if (A.act === act) A.act = null;
    if (!interrupted && act.next) { beginAct(A, act.next, t); return; }
    if (!interrupted && A.queue.length) { const nx = A.queue.shift(); beginAct(A, nx, t); }
  }
  // heading: true while a turn is running (start one if facing the wrong way)
  function heading(A, d, t) {
    if (A.turn) return true;
    if (d && d !== A.face) { A.turn = { t0: t, from: A.face }; return true; }
    return false;
  }
  const centroid = (L) => L.reduce((s, B) => s + B.X, 0) / L.length;
  function groupDir(A, act) {
    if (act.dirShared) return act.dirShared;
    const mem = act.members.filter(onStage);
    let d = act.b.dir;
    if (!d && act.rel === "away" && act.tg.length) d = Math.sign(centroid(mem) - centroid(act.tg.filter(onStage).length ? act.tg.filter(onStage) : act.tg));
    if (!d && act.rel === "exit" && act.tg.length) d = Math.sign(centroid(mem) - centroid(act.tg));
    if (!d) d = Math.sign(mem.reduce((s, B) => s + B.face, 0)) || A.face || 1;
    for (const m of act.members) if (m.act && m.act.beat === act.beat) m.act.dirShared = d;
    act.dirShared = d;
    return d;
  }
  const offFrame = (A, cam) => { const sx = toScreen(A.X, A.y, cam); return sx + A.w / 2 < -2 || sx - A.w / 2 > VIEW_W + 2; };

  // one movement step toward (gx, gy) at speed v; returns true when arrived
  function stepTo(A, gx, gy, v) {
    const dx = gx - A.X, dy = gy - A.y;
    const dist = Math.hypot(dx, dy * 2);
    if (dist <= v) { A.X = gx; A.y = gy; return true; }
    A.X += (dx / dist) * v; A.y += ((dy * 2) / dist) * v / 2;
    return false;
  }
  function advanceGait(A, g, moved) {
    A.phase += moved / (STRIDE[g] * A.sf);
  }
  // travel in the gait: bound moves only while airborne (no sliding on the ground)
  function gaitStep(A, g, v) {
    if (g !== "bound") return v;
    const k = A.boundT % BOUND_CYCLE;
    return k >= 1 && k <= 4 ? (v * BOUND_CYCLE) / 4 : 0;
  }

  function stepActor(A, t) {
    // turns resolve first (the facing flips halfway through)
    if (A.turn && t - A.turn.t0 >= TURN_TICKS) A.turn = null;
    if (A.turn && t - A.turn.t0 === Math.floor(TURN_TICKS / 2)) A.face = -A.turn.from;
    if (A.flight) flightStep(A, t);
    const act = A.act;
    if (!act) return;
    const el = t - act.t0;
    if (act.faceTo && !act.faced) {                    // v5 holds / waits with a target face it first
      const B = act.faceTo;
      if (B.on && heading(A, Math.sign(B.X - A.X) || A.face, t)) { if (GAIT_POSES.includes(A.mode)) setMode(A, "stand", t); act.t0 = t + 1; return; }
      if (A.turn) { act.t0 = t + 1; return; }
      act.faced = true;
    }
    if (act.kind === "hold") {
      if (!A.turn) setMode(A, act.pose, t);
      if (el >= act.dur) finishAct(A, act, t);
    } else if (act.kind === "wait") {
      if (act.v5 && GAIT_POSES.includes(A.mode)) setMode(A, "stand", t);
      if (el >= act.dur) finishAct(A, act, t);
    } else if (act.kind === "turn") {
      if (act.started == null) {
        const B = act.tg.filter(onStage)[0];
        const want = B ? Math.sign(B.X - A.X) || A.face : -A.face;
        if (GAIT_POSES.includes(A.mode)) setMode(A, "stand", t);
        act.started = heading(A, want, t);
        if (!act.started) return finishAct(A, act, t);
        return;
      }
      if (!A.turn) finishAct(A, act, t);
    } else if (act.kind === "say") {
      if (!act.line) {
        const B = act.tg.filter(onStage)[0];
        if (B && heading(A, Math.sign(B.X - A.X) || A.face, t)) return;
        if (A.turn) return;
        if (GAIT_POSES.includes(A.mode)) setMode(A, "stand", t);
        act.line = { who: A.id, kind: act.speech, text: act.text, t0: t, t1: null };
        speech.push(act.line);
        act.lt0 = t;
        return;
      }
      if (t - act.lt0 >= act.dur) finishAct(A, act, t);
    } else if (act.kind === "jump") {
      if (!A.jump) {
        const B = act.tg.filter(onStage)[0];
        const d = B ? Math.sign(B.X - A.X) || A.face : act.b.dir || A.face;
        if (heading(A, d, t)) return;
        let D = B ? clamp(gapX(A, B) - 3, 0, 3.2 * hwW(A) * 2) : (act.b.dist ?? 0.45 * 2 * hwW(A));
        A.jump = { t0: t, x0: A.X, d, D, H: Math.round(clamp(9 + 0.22 * D, 9, 26) * A.sf), y0: A.y, gy: B ? clamp(B.y, yLo, yHi) : A.y };
        setMode(A, "jump", t);
      }
      const j = t - A.jump.t0;
      const u = clamp((j - 2 + 1) / 7, 0, 1);
      A.X = A.jump.x0 + A.jump.d * A.jump.D * u;
      A.y = A.jump.y0 + (A.jump.gy - A.jump.y0) * u;
      if (j >= JUMP_TICKS - 1) { A.jump = null; setMode(A, "stand", t); finishAct(A, act, t); }
    } else if (act.kind === "enter") {
      const d = Math.sign(act.goal - A.X) || A.face;
      if (heading(A, d, t)) return;
      if (!act.g) { const dist = Math.abs(act.goal - A.X); act.g = act.b.gait || ["walk", "trot", "gallop"].find((k) => dist / speedOf(A, k) <= 2.5 * STORY_FPS) || "gallop"; }
      const g = act.g, v = gaitStep(A, g, speedOf(A, g));
      setMode(A, g, t);
      const x0 = A.X;
      // stop short of anyone already standing in the way (same depth band)
      const block = actors.find((B) => B !== A && B.on && !(B.act && B.act.kind === "enter") && Math.abs(B.y - A.y) < 10 && Math.sign(B.X - A.X) === d && gapX(A, B) < 10);
      if (block) return finishAct(A, act, t);
      const arrived = stepTo(A, act.goal, A.y, v) && (g !== "bound" || A.boundT % BOUND_CYCLE === 0);
      if (g === "bound") A.boundT++;
      advanceGait(A, g, Math.abs(A.X - x0));
      if (arrived || Math.abs(act.goal - A.X) < 0.01) finishAct(A, act, t);
    } else if (act.kind === "move") moveStep(A, act, t, el);
    else if (act.v5) stepV5(A, act, t, el);
  }

  function moveStep(A, act, t, el) {
    if (act.v5 && act.gait === "walk" && act.rel === "toward" && !act.gUp && act.tg.length) {     // v5: far targets are reached at a trot / gallop
      act.gUp = true;
      const dist = Math.abs(act.tg[0].X - A.X);
      if (dist / speedOf(A, "walk") > 4 * STORY_FPS) act.gait = dist / speedOf(A, "trot") > 4 * STORY_FPS ? "gallop" : "trot";
    }
    const g0 = act.gait;
    let g = g0, v = speedOf(A, g0), d = A.face, gx = null, gy = A.y, done = false, rate = 1;
    const tg = act.tg.filter(onStage);
    if ((act.rel === "toward" || act.rel === "chase" || act.rel === "follow") && !tg.length) {
      // whoever it was after has left the stage: a follower leaves the same way, others stop
      if (act.rel === "follow" && act.tg.length) { act.rel = "exit"; act.dirShared = Math.sign(act.tg[0].X - A.X) || A.face; }
      else return finishAct(A, act, t);
    }
    const memberIdx = Math.max(0, act.members.indexOf(A));
    if (act.rel === "toward" || act.rel === "chase") {
      const B = tg.reduce((m, Bx) => (!m || Math.abs(Bx.X - A.X) < Math.abs(m.X - A.X) ? Bx : m), null);
      const stop = (act.b.stop ?? (act.rel === "chase" ? 3 : 6)) + memberIdx * 0.6 * 2 * hwW(A);
      const side = Math.sign(A.X - B.X) || -B.face || -1;
      gx = B.X + side * (hwW(A) + hwW(B) + stop);
      gy = clamp(B.y + (memberIdx ? (memberIdx % 2 ? 7 : -7) : 0), yLo, yHi);
      d = Math.sign(gx - A.X) || Math.sign(B.X - A.X) || A.face;
      if (act.rel === "chase") {
        const close = Math.abs(gx - A.X) < 1.5 * v + 0.5 && Math.abs(gy - A.y) < 2;
        act.still = Math.abs(B.vx) + Math.abs(B.vy) < 0.05 ? (act.still || 0) + 1 : 0;
        if (Math.abs(B.vx) > 0.2) act.moved = true;
        if (close) {
          act.caught = true;
          // keep pace with a running quarry (same speed, legs at that rate); stop once it has stopped
          if ((act.moved && act.still >= 4) || act.still >= 10) done = true;
          else { rate = clamp((Math.abs(B.vx) + 0.2) / v, 0, 1); d = Math.sign(B.X - A.X) || A.face; }
        }
        if (el > STORY_FPS * 14) done = true;
      } else {
        if (Math.abs(gx - A.X) < 0.5 && Math.abs(gy - A.y) < 0.6) done = true;
        if (el > STORY_FPS * 16) done = true;
      }
    } else if (act.rel === "follow") {
      const B = tg[0];
      const stop = act.b.stop ?? 12;
      const side = Math.sign(A.X - B.X) || -B.face || -1;
      gx = B.X + side * (hwW(A) + hwW(B) + stop);
      gy = clamp(B.y + (A.y < B.y ? -4 : 4), yLo, yHi);
      d = Math.sign(gx - A.X) || A.face;
      const gap = Math.abs(gx - A.X);
      if (Math.abs(B.vx) > 0.2) act.moved = true;
      act.still = Math.abs(B.vx) < 0.05 ? (act.still || 0) + 1 : 0;
      if ((act.moved && act.still >= 6 && gap < 4) || (!act.moved && gap < 1 && el > 6) || el > STORY_FPS * 20) done = true;
      // gait by the speed needed: the leader's pace plus a share of the gap (hysteresis so it does not flicker)
      const want = Math.abs(B.vx) + Math.max(0, gap - 1) * 0.12;
      const order = ["walk", "trot", "gallop"];
      if (!act.g || want > speedOf(A, act.g) * 1.05 || want < 0.45 * speedOf(A, act.g)) act.g = order.find((k) => speedOf(A, k) >= want) || "gallop";
      g = act.g; v = speedOf(A, g);
      rate = clamp(want / v, 0, 1);
      if (gap < 1 && Math.abs(B.vx) < 0.05) rate = 0;
    } else if (act.rel === "away" || act.rel === null) {
      d = groupDir(A, act);
      const dist = act.b.dist ?? MOVE_DIST[g0] * A.sf;
      gx = act.x0 + d * dist;
      if (Number.isFinite(act.b.depth)) gy = clamp(env.ground.yTop + (clamp(act.b.depth, 0, 10) / 10) * (env.ground.yEnd - env.ground.yTop), yLo, yHi);
      if (Math.abs(A.X - act.x0) >= dist - 0.01) done = true;
      // running out of the world: becomes an exit (off the frame edge)
      if (!done && (gx < hwW(A) + 2 || gx > worldW - hwW(A) - 2)) { act.rel = "exit"; act.dirShared = d; }
    }
    if (act.rel === "exit") {
      d = groupDir(A, act);
      gx = d > 0 ? Infinity : -Infinity;
      if (!act.exitG) {
        const cam = camState.x ?? 0, sx = toScreen(A.X, A.y, cam);
        const distPx = Math.max(...act.members.filter(onStage).map((m) => { const s0 = toScreen(m.X, m.y, cam); return d > 0 ? VIEW_W - s0 + m.w / 2 : s0 + m.w / 2; }), d > 0 ? VIEW_W - sx : sx);
        const order = ["walk", "trot", "gallop"];
        let gg = g0;
        while (order.includes(gg) && gg !== "gallop" && distPx / speedOf(A, gg) > 5 * STORY_FPS) gg = order[order.indexOf(gg) + 1];
        act.exitG = gg;
      }
      g = act.exitG; v = speedOf(A, g);
      if (A.on && offFrame(A, camState.x ?? 0) && el > 2) { A.on = false; done = true; }
    }
    // a group moving together keeps the slowest member's pace
    if (act.members.length > 1 && (act.rel === null || act.rel === "away" || act.rel === "exit")) {
      const slow = Math.min(...act.members.map((m) => speedOf(m, g)));
      rate = Math.min(rate, slow / v);
    }
    if (done) return finishAct(A, act, t);
    if (heading(A, d, t)) { if (!GAIT_POSES.includes(A.mode)) setMode(A, "stand", t); return; }
    if (rate <= 0.001) { setMode(A, act.caught ? g : "stand", t); return; }
    setMode(A, g, t);
    const step = gaitStep(A, g, v * rate);
    if (g === "bound") A.boundT++;
    const x0 = A.X, y0 = A.y;
    if (Number.isFinite(gx)) stepTo(A, gx, gy, step);
    else A.X += d * step;
    // back into the walkable band (a swimmer / a v5 actor laid out outside it walks back in instead of jumping)
    if (A.swim && water) A.y = clamp(A.y, water.yTop, water.yEnd);
    else if (A.y < yLo - 1.5 || A.y > yHi + 1.5) A.y += clamp((A.y < yLo ? yLo : yHi) - A.y, -1.5, 1.5);
    else A.y = clamp(A.y, yLo, yHi);
    advanceGait(A, g, Math.hypot(A.X - x0, (A.y - y0) * 2));
  }

  // ================================================================================================ v5 motions (training/SPEC_v5.md)
  // Beats with a `motion` (scene_v5.js) are played by the acts below; the old verbs keep their code paths. Everything stays a pure
  // function of the tick: positions are stepped here, poses are scene_pose.js functions of (mode, ticks in mode, phase).
  const yGround = (y) => clamp(y, yLo, yHi);
  const yFor = (A, y) => (A.swim && water ? clamp(y, water.yTop + 2, water.yEnd - 2) : yGround(y));
  const topOf = (B) => B.alt + B.h * B.scaleK * B.topK;                    // standing height on top of B (px above the ground row)
  const sideOf = (act, A, B) => { act.sides = act.sides || {}; return act.sides[B.id] ?? (act.sides[B.id] = Math.sign(A.X - B.X) || -B.face || -1); };
  const gaitOf = (A, g) => (A.rigid && g !== "drive" && g !== "glide" ? g : g);
  // walk next to B (or to world x `x`); true once there. Gaits turn first, the depth row is matched (sameY).
  function approach(A, act, B, t, { gap = 2, gait = "walk", x = null, y = null, maxTicks = STORY_FPS * 16 } = {}) {
    if (x == null && (!B || !B.on)) return true;          // gone (eaten, left): nothing to walk to
    const side = B ? sideOf(act, A, B) : 1;
    const gx = x != null ? x : B.X + side * (hwW(A) + hwW(B) + gap);
    const gy = y != null ? yFor(A, y) : B ? yFor(A, B.y) : A.y;
    act.apT0 = act.apT0 ?? t;
    if ((Math.abs(gx - A.X) < 0.6 && Math.abs(gy - A.y) < 0.8) || t - act.apT0 > maxTicks) { if (GAIT_POSES.includes(A.mode)) setMode(A, "stand", t); act.apT0 = null; return true; }
    const d = Math.sign(gx - A.X) || A.face;
    if (Math.abs(gx - A.X) >= 0.6 && heading(A, d, t)) { if (!GAIT_POSES.includes(A.mode)) setMode(A, "stand", t); return false; }
    // a long way to go: a faster gait (chosen once per approach so the legs do not flicker between gaits)
    if (act.apG == null || act.apG0 !== act.apT0) {
      const dist = Math.abs(gx - A.X); act.apG0 = act.apT0;
      const g0 = gait === "sneak" && dist / speedOf(A, "sneak") > 3 * STORY_FPS ? "walk" : gait;     // too far to creep all the way
      act.apG = g0 === "walk" && dist / speedOf(A, "walk") > 4 * STORY_FPS ? (dist / speedOf(A, "trot") > 4 * STORY_FPS ? "gallop" : "trot") : g0;
    }
    const g = gaitOf(A, act.apG);
    setMode(A, g, t);
    const v = gaitStep(A, g, speedOf(A, g));
    if (g === "bound") A.boundT++;
    const x0 = A.X, y0 = A.y;
    stepTo(A, gx, gy, v);
    advanceGait(A, g, Math.hypot(A.X - x0, (A.y - y0) * 2));
    return false;
  }
  // carry offsets of P held by A: small things in front at chest height, big ones low in front
  function holdOffsets(A, P) {
    const small = P.h * P.scaleK <= A.h * A.scaleK * 0.6;
    // big things go overhead (both stay readable), small ones are held in front at chest height
    return small ? { dx: hwW(A) * 0.55, dy: 0.5, alt: A.h * A.scaleK * 0.42, kind: "carry", faceRel: true }
      : { dx: hwW(A) * 0.15, dy: 0.5, alt: A.h * A.scaleK * 0.82, kind: "carry", faceRel: true };
  }
  const attachTo = (P, A, o) => { P.attach = { to: A, ...o }; P.support = null; P.hover = false; P.flight = null; P.swim = false; if (A.support === P) A.support = null; };
  const heldBy = (P, A) => !!P && !!P.attach && P.attach.to === A;
  // nearest thing to climb / hide behind: another actor or prop big enough, on stage, within ~0.7 view widths
  function nearestCover(A, minK, act) {
    let best = null, bd = Infinity;
    for (const B of actors) {
      if (B === A || !B.on || B.attach || act.members.includes(B) || heldBy(B, A)) continue;
      if (B.w < A.w * minK && B.h < A.h * minK) continue;
      const dd = Math.abs(B.X - A.X);
      if (dd < VIEW_W * 0.7 && dd < bd) { bd = dd; best = B; }
    }
    return best;
  }
  const DROP_VERBS = /\b(drop|release|let|dump|spill|lay|put|set|place|plop)\b/;
  const HUG_VERBS = /\b(hug|kiss|cuddle|nuzzle|snuggle|embrace|love)\b/;
  const iconIdx = (name) => (name ? ICONS.indexOf(name) : -1);
  const showIcon = (A, name, t, dur) => { const k = iconIdx(name); if (k >= 0) { A.icon = k; A.iconT0 = t; A.iconUntil = t + dur; } };
  // the acts that keep an airborne actor up (everything else lands it: alt falls back to its support / the ground)
  const KEEP_HOVER = new Set(["say", "turn", "look", "emote", "fade", "scale", "wait", "fly", "float", "fall", "perch", "climb"]);
  // acts after which a held / riding actor lets go of its carrier (it is doing something itself)
  const DETACH = new Set(["move", "enter", "perch", "fly", "swim", "climb", "roll", "float", "fall", "hide", "eat", "carry", "give", "push", "pull", "throw", "touch", "fight", "work", "dance", "jump"]);

  function makeActV5(A, b, members) {
    const T = (ids) => (ids || []).map((id) => byId.get(id)).filter(Boolean).filter((B) => B !== A);
    const tg = T(b.target), pat = T(b.patient);
    const base = { beat: b.i, kind: null, t0: null, done: false, tg, pat, b, members, v5: true, lead: members.indexOf(A) <= 0 };
    const m = b.motion, rel = b.rel;
    const holdFor = (pose, dur) => ({ ...base, kind: "hold", pose, dur: dur ?? HOLD_TICKS[pose] ?? 16, faceTo: tg[0] || null });
    switch (m) {
      case "walk": case "run": case "sneak": case "hop": {
        const gait = { walk: "walk", run: "gallop", sneak: "sneak", hop: "bound" }[m];
        if (rel === "on" && tg.length) return { ...base, kind: "perch", gait, pose: null };
        let r = rel === "to" || rel === "at" ? "toward" : rel === "flee" ? "away" : rel === "with" ? "follow" : rel;
        if (!tg.length || r === "on") r = null;
        return { ...base, kind: "move", gait, rel: r };
      }
      case "stand": case "sit": case "lie": case "crouch": case "rear": case "alert": case "sleep": {
        if (rel === "on" && tg.length) return { ...base, kind: "perch", gait: "walk", pose: m === "stand" ? null : m };
        if (rel === "to" && tg.length) return { ...base, kind: "move", gait: "walk", rel: "toward", next: holdFor(m) };
        return holdFor(m);
      }
      case "wait": return { ...base, kind: "wait", dur: Math.round((b.for ?? 1.2) * STORY_FPS), faceTo: tg[0] || null };
      case "jump":
        if (tg.length && (rel === "on" || rel === "to")) return { ...base, kind: "perch", gait: "walk", pose: null, leapOnly: true, onTop: rel === "on" };
        return { ...base, kind: "jump" };
      case "enter": {
        const e = { ...base, kind: "enter", gait: "walk" };
        if (tg.length && rel !== "with") e.next = { ...base, kind: "move", gait: "walk", rel: rel === "follow" ? "follow" : "toward" };
        return e;
      }
      case "exit":
        if (tg.length && (rel === "to" || rel === "toward" || rel === "on")) return { ...base, kind: "move", gait: "walk", rel: "toward", next: { ...base, kind: "fade", goal: 0, gone: true } };
        return { ...base, kind: "move", gait: "walk", rel: "exit" };
      case "turn": return { ...base, kind: "turn" };
      case "say": case "think": return { ...base, kind: "say", speech: m, text: b.text || "...", dur: b.for ? Math.round(b.for * STORY_FPS) : lineTicks(b.text) };
      case "appear": return { ...base, kind: "fade", goal: 1 };
      case "vanish": return { ...base, kind: "fade", goal: 0, gone: true };
      case "grow": case "shrink": return { ...base, kind: "scale", k: m === "grow" ? 1.2 : 0.8 };
      case "fly": case "swim": case "climb": case "roll": case "drive": case "float": case "fall": case "hide": case "look": case "eat": case "carry":
      case "give": case "push": case "pull": case "throw": case "touch": case "fight": case "work": case "dance": case "emote":
        return { ...base, kind: m, ph: 0 };
      default: return holdFor("stand", 16);              // `other` (and anything unknown): idle, flagged in the panel
    }
  }

  // a thrown thing in the air: parabola from its release point to the landing spot (any actor, whatever it is doing)
  function flightStep(A, t) {
    const F = A.flight, u = clamp((t - F.t0) / F.T, 0, 1);
    A.X = F.x0 + (F.x1 - F.x0) * u; A.y = F.y0 + (F.y1 - F.y0) * u;
    A.alt = F.a0 + (F.a1 - F.a0) * u + 4 * F.H * u * (1 - u);
    A.altCtl = true;
    setMode(A, F.H > 0 ? "roll" : "fall", t);
    A.phase = F.H > 0 ? u * 2 : 0;
    if (u >= 1) {
      A.flight = null; A.alt = F.a1; A.phase = 0; setMode(A, "stand", t);
      if (F.onto) A.support = F.onto;
      if (F.hit && F.hit.on) F.hit.shakeUntil = t + 4;
    }
  }

  function stepV5(A, act, t, el) {
    const k = act.kind;
    const P = act.pat.filter(onStage)[0] || null;
    const B = act.tg.filter(onStage)[0] || null;
    if (k === "fade") {
      if (el === 0) { A.visGoal = act.goal; if (act.goal > 0) { A.on = true; showIcon(A, "spark", t, 10); } if (GAIT_POSES.includes(A.mode)) setMode(A, "stand", t); }
      if (Math.abs(A.vis - act.goal) < 1e-3) { if (act.gone) { A.on = false; A.gone = true; A.hover = false; } return finishAct(A, act, t); }
      return;
    }
    if (k === "scale") {
      if (GAIT_POSES.includes(A.mode)) setMode(A, "stand", t);
      if (el === 0) showIcon(A, "spark", t, 14);
      if (el === 0 || el === 5 || el === 10) A.scaleK = clamp(A.scaleK * act.k, 0.35, 2.6);
      if (el >= 14) finishAct(A, act, t);
      return;
    }
    if (k === "look") {
      if (B) { if (heading(A, Math.sign(B.X - A.X) || A.face, t)) return; if (A.turn) return; setMode(A, "alert", t); if (el >= 16) finishAct(A, act, t); return; }
      if (GAIT_POSES.includes(A.mode)) setMode(A, "stand", t);
      if (el === 2) setMode(A, "alert", t);
      if (el === 10 && !A.turn) A.turn = { t0: t, from: A.face };
      if (el >= 22) finishAct(A, act, t);
      return;
    }
    if (k === "emote") {
      if (B && !act.faced) { if (heading(A, Math.sign(B.X - A.X) || A.face, t)) return; if (A.turn) return; }
      act.faced = true;
      if (act.e0 == null) { act.e0 = t; setMode(A, "emote", t); showIcon(A, iconForVerb(act.b.verb), t, 20); }
      const e = t - act.e0;
      if (!A.hover) A.bob = Math.round(3 * Math.max(0, Math.sin((Math.PI * (e % 6)) / 4)) * (e % 6 < 4 ? 1 : 0));
      if (e >= 18) { setMode(A, "stand", t); finishAct(A, act, t); }
      return;
    }
    if (k === "fly") return flyStep(A, act, t, el, B);
    if (k === "swim") return swimStep(A, act, t, el, B);
    if (k === "float") {
      if (el === 0) { act.a0 = A.alt; act.base = inWaterRow(A.y) && !A.hover && (A.rigid || A.swim) ? 0 : Math.max(A.alt, 6); act.d0 = B ? Math.sign(B.X - A.X) || A.face : act.b.dir || A.face; A.hover = act.base > 0; A.support = null; }
      A.altCtl = true;
      const w = Math.min(1, el / 8);
      A.alt = act.a0 + (act.base - act.a0) * w;
      A.bob = (act.base > 0 ? 3 : 1) * Math.sin((2 * Math.PI * el) / 24) * w;
      const gx = B ? B.X + sideOf(act, A, B) * (hwW(A) + hwW(B) + 3) : null;
      if (gx == null || Math.abs(gx - A.X) > 0.5) A.X += (gx == null ? act.d0 : Math.sign(gx - A.X)) * 0.4;
      setMode(A, "float", act.m0 ?? (act.m0 = t));
      if (el >= 36) { A.bob = 0; finishAct(A, act, t); }
      return;
    }
    if (k === "fall") {
      if (el === 0) { A.support = null; A.hover = false; A.va = 0; act.ph = A.alt > 0.5 ? "drop" : B && topOf(B) > 2 ? "leap" : "tumble"; act.landAlt = B && act.b.rel === "on" ? null : 0; }
      if (act.ph === "leap") { if (leapTo(A, act, t, B, 14)) { act.ph = "land"; act.l0 = t; } return; }
      if (act.ph === "drop") {
        A.altCtl = true; setMode(A, "fall", act.m0 ?? (act.m0 = t));
        const land = B && act.b.rel === "on" ? topOf(B) : 0;
        if (B) A.X += clamp(B.X - A.X, -1.5, 1.5);
        A.va += 0.7; A.alt = Math.max(land, A.alt - A.va);
        if (A.alt <= land + 1e-6) { if (land > 0) A.support = B; act.ph = "land"; act.l0 = t; }
        return;
      }
      if (act.ph === "tumble") { setMode(A, "fall", act.m0 ?? (act.m0 = t)); if (el >= 4) { act.ph = "land"; act.l0 = t; } return; }
      // landed: a squash, then lying (things just settle)
      setMode(A, A.rigid ? "crouch" : "lie", t);
      if (t - act.l0 >= (A.rigid ? 4 : 14)) { if (A.rigid) setMode(A, "stand", t); finishAct(A, act, t); }
      return;
    }
    if (k === "climb") {
      if (el === 0) { act.C = B || nearestCover(A, 0.5, act); A.hover = false; act.ph = act.C ? "go" : "inplace"; }
      const C = act.C;
      if (act.ph === "inplace") { setMode(A, "climb", act.m0 ?? (act.m0 = t)); if (el >= 18) { setMode(A, "stand", t); finishAct(A, act, t); } return; }
      if (!C.on) return finishAct(A, act, t);
      if (act.ph === "go") {
        if (A.support === C) return finishAct(A, act, t);
        const side = sideOf(act, A, C);
        if (approach(A, act, C, t, { x: C.X + side * hwW(C) * 0.55, y: C.y + 0.4 })) { act.ph = "up"; act.u0 = t; }
        return;
      }
      A.altCtl = true; A.support = null;
      setMode(A, "climb", act.u0);
      const top = topOf(C), rate = Math.max(1.1, top / 36);
      A.alt = Math.min(top, A.alt + rate);
      A.X += clamp(C.X - A.X, -0.6, 0.6);
      A.y = yFor(A, C.y + 0.4);
      if (A.alt >= top - 1e-6) { A.support = C; setMode(A, "stand", t); finishAct(A, act, t); }
      return;
    }
    if (k === "perch") {
      const C = B;
      if (!C) return finishAct(A, act, t);
      if (!act.ph) act.ph = A.support === C ? "hold" : "go";
      if (heldBy(C, A)) { C.attach = null; C.alt = 0; C.X = A.X + A.face * (hwW(A) + hwW(C) + 1); C.y = A.y; }   // sit on what it carries: put it down first
      if (act.ph === "go") {
        const side = sideOf(act, A, C);
        const reach = act.leapOnly ? 3.2 * 2 * hwW(A) : 0;
        const gx = C.X + side * (hwW(A) + hwW(C) + 1);
        if (act.leapOnly && Math.abs(A.X - gx) <= reach) { act.ph = "leap"; return; }
        if (approach(A, act, C, t, { x: gx, y: C.y + 0.4, gait: act.gait })) act.ph = "leap";
        return;
      }
      if (act.ph === "leap") {
        if (act.leapOnly && act.onTop === false) {   // jump to: land beside it
          if (leapTo(A, act, t, C, 10, C.X + sideOf(act, A, C) * (hwW(A) + hwW(C) + 1), 0)) { act.ph = "hold"; act.h0 = t; }
          return;
        }
        if (leapTo(A, act, t, C, 10)) { act.ph = "hold"; act.h0 = t; }
        return;
      }
      if (act.h0 == null) act.h0 = t;
      if (act.pose) setMode(A, act.pose, act.hm0 ?? (act.hm0 = t)); else if (GAIT_POSES.includes(A.mode) || A.mode === "jump") setMode(A, "stand", t);
      if (t - act.h0 >= (act.pose ? HOLD_TICKS[act.pose] || 16 : 6)) finishAct(A, act, t);
      return;
    }
    if (k === "roll") {
      if (el === 0) { act.x0 = A.X; act.d0 = B ? (act.b.rel === "away" || act.b.rel === "flee" ? Math.sign(A.X - B.X) : Math.sign(B.X - A.X)) || A.face : act.b.dir || A.face; act.dist = 90 * A.sf; A.hover = false; }
      const toB = B && act.b.rel !== "away" && act.b.rel !== "flee";
      const gx = toB ? B.X + sideOf(act, A, B) * (hwW(A) + hwW(B) + 2) : act.x0 + act.d0 * act.dist;
      const d = Math.sign(gx - A.X) || A.face;
      if (!act.headed) { if (Math.abs(gx - A.X) > 1 && heading(A, d, t)) return; if (A.turn) return; act.headed = true; }
      setMode(A, "roll", act.m0 ?? (act.m0 = t));
      const x0 = A.X;
      const arrived = stepTo(A, gx, toB ? yFor(A, B.y) : A.y, speedOf(A, "walk") * 1.3);
      A.phase += Math.abs(A.X - x0) / Math.max(4, (A.w + A.h) * 0.5);
      if (arrived || el > STORY_FPS * 12) { A.phase = 0; setMode(A, "stand", t); finishAct(A, act, t); }
      return;
    }
    if (k === "drive") return driveStep(A, act, t, el, B);
    if (k === "hide") {
      if (el === 0) { act.C = B || nearestCover(A, 0.6, act); act.ph = act.C ? "go" : "fade"; }
      if (act.ph === "go") {
        const C = act.C;
        if (approach(A, act, C, t, { x: C.X, y: C.y - 4, gait: "sneak" })) { act.ph = "fade"; act.behind = A.y < C.y - 0.5 && C.h >= A.h * 0.6; }
        return;
      }
      if (act.f0 == null) { act.f0 = t; A.visGoal = act.behind ? 0.75 : 0.35; A.hidden = true; }
      setMode(A, "crouch", act.f0);
      if (t - act.f0 >= 14) finishAct(A, act, t);
      return;
    }
    if (k === "eat") {
      const F = P || B;
      if (!act.ph) act.ph = F && !heldBy(F, A) && gapX(A, F) > 3 ? "go" : "eat";
      if (act.ph === "go") { if (approach(A, act, F, t, { gap: 1 })) act.ph = "eat"; return; }
      if (act.e0 == null) { act.e0 = t; act.s0 = F ? F.scaleK : 1; if (F && !act.faced && Math.sign(F.X - A.X) && Math.sign(F.X - A.X) !== A.face && !heldBy(F, A)) A.turn = { t0: t, from: A.face }; }
      const e = t - act.e0;
      setMode(A, A.rigid ? "work" : "graze", act.e0);
      if (F && act.lead) {
        if (F.rigid || F.fixed) { if (e === 8 || e === 16 || e === 24) F.scaleK = act.s0 * [0.8, 0.62, 0.45][e / 8 - 1]; if (e === 29 && F.h * F.scaleK < A.h * 0.6) { F.visGoal = 0; F.goneAfterFade = true; } }
        else F.shakeUntil = Math.max(F.shakeUntil, t + 1), F.vis = e < 12 ? (e >> 1) % 2 ? 0.5 : 1 : F.vis;
      }
      if (e >= 30) { setMode(A, "stand", t); finishAct(A, act, t); }
      return;
    }
    if (k === "carry" || k === "give") {
      const R = k === "give" ? B : null;
      const D = k === "carry" ? B : null;
      if (!act.ph) act.ph = P && !heldBy(P, A) ? "get" : R ? "go" : D ? "bring" : "show";
      if (act.ph === "get") {
        if (!act.lead) { if (approach(A, act, P, t, { gap: 3 })) { act.ph = R ? "go" : D ? "bring" : "end"; } return; }
        const H = P.attach && P.attach.to !== A ? P.attach.to : null;     // taking it from someone who holds it
        if (approach(A, act, H || P, t, { gap: H ? 1 : -Math.min(hwW(P), hwW(A)) * 0.5 })) { act.ph = "pick"; act.p0 = t; }
        return;
      }
      if (act.ph === "pick") {
        setMode(A, "crouch", act.p0);
        if (t - act.p0 >= 4) { attachTo(P, A, holdOffsets(A, P)); setMode(A, "stand", t); act.ph = R ? "go" : D ? "bring" : "end"; }
        return;
      }
      if (act.ph === "bring") { if (approach(A, act, D, t, { gap: 2 }) ) act.ph = "end"; return; }
      if (act.ph === "go") { if (approach(A, act, R, t, { gap: 2 })) { act.ph = "hand"; act.h0 = t; } return; }
      if (act.ph === "hand") {
        setMode(A, "bow", act.h0);
        if (t - act.h0 === 4 && P && act.lead && (heldBy(P, A) || !P.attach)) { attachTo(P, R, holdOffsets(R, P)); if (R.face !== Math.sign(A.X - R.X) && !R.act && !R.turn && Math.sign(A.X - R.X)) R.turn = { t0: t, from: R.face }; }
        if (t - act.h0 >= 9) { setMode(A, "stand", t); finishAct(A, act, t); }
        return;
      }
      if (act.ph === "show") { if (GAIT_POSES.includes(A.mode)) setMode(A, "stand", t); if (el >= 8) finishAct(A, act, t); return; }
      return finishAct(A, act, t);
    }
    if (k === "throw") {
      if (!P) { setMode(A, "throw", act.m0 ?? (act.m0 = t)); if (el >= 9) { setMode(A, "stand", t); finishAct(A, act, t); } return; }
      if (!act.ph) act.ph = !heldBy(P, A) && gapX(A, P) > 4 ? "go" : "wind";
      if (act.ph === "go") { if (approach(A, act, P, t, { gap: 1 })) act.ph = "wind"; return; }
      if (act.ph === "wind") {
        if (act.w0 == null) { act.w0 = t; if (B && Math.sign(B.X - A.X) && Math.sign(B.X - A.X) !== A.face) A.turn = { t0: t, from: A.face }; }
        if (A.turn) return;
        setMode(A, "throw", act.w0);
        if (t - act.w0 >= 4 && act.lead) {
          const drop = DROP_VERBS.test(act.b.verb || "");
          P.attach = null; P.support = null; P.hover = false;
          let x1, y1 = P.y, a1 = 0, onto = null, hit = null;
          if (B && !drop) {
            if (act.b.rel === "on") { x1 = B.X; y1 = B.y + 0.4; a1 = topOf(B); onto = B; }
            else { const sd = Math.sign(P.X - B.X) || -A.face; x1 = B.X + sd * (hwW(B) * 0.8 + hwW(P) * 0.5); y1 = B.y + 0.3; hit = B.rigid ? null : B; }
          } else x1 = P.X + A.face * (drop ? 2 : 70 * A.sf);
          const dist = Math.abs(x1 - P.X);
          P.flight = { t0: t, x0: P.X, y0: P.y, a0: P.alt, x1, y1: yFor(P, y1), a1, onto, hit,
            T: drop ? Math.max(4, Math.round(Math.sqrt(Math.max(1, P.alt)) * 2)) : clamp(Math.round(dist / 4.5), 8, 20), H: drop ? 0 : clamp(10 + dist * 0.12, 10, 28) };
          act.ph = "air";
        } else if (t - act.w0 >= 4) act.ph = "air";
        return;
      }
      if (t - act.w0 >= 8 && !A.turn) setMode(A, "stand", t);
      if (!P.flight || el > STORY_FPS * 6) { setMode(A, "stand", t); finishAct(A, act, t); }
      return;
    }
    if (k === "push" || k === "pull") {
      const Q = P || B, D = P ? B : null;
      if (!Q) { setMode(A, "push", act.m0 ?? (act.m0 = t)); if (el >= 10) { setMode(A, "stand", t); finishAct(A, act, t); } return; }
      if (act.dir == null) act.dir = D ? Math.sign(D.X - Q.X) || A.face : k === "push" ? Math.sign(Q.X - A.X) || A.face : Math.sign(A.X - Q.X) || -A.face;
      const dir = act.dir, off = hwW(A) + hwW(Q) + 0.5;
      if (!act.ph) act.ph = "get";
      if (act.ph === "get") {
        const memberIdx = Math.max(0, act.members.indexOf(A));
        const gx = Q.X + (k === "push" ? -dir : dir) * (off + memberIdx * 2 * hwW(A) * 0.7);
        if (approach(A, act, Q, t, { x: gx, y: Q.y + (memberIdx ? (memberIdx % 2 ? 3 : -3) : 0) })) { act.ph = "move"; act.m0 = t; act.q0 = Q.X; }
        return;
      }
      if (heading(A, dir, t)) return;
      if (A.turn) return;
      const want = D ? Math.abs((D.X - dir * (hwW(D) + hwW(Q) + 2)) - act.q0) : 48 * A.sf;
      setMode(A, k === "push" ? "push" : "walk", act.m0);
      const v = speedOf(A, "walk") * 0.55;
      A.X += dir * v; A.phase += v / (STRIDE.walk * A.sf);
      if (act.lead) { Q.X = A.X + (k === "push" ? dir : -dir) * off; Q.dragged = true; }
      if (Math.abs((act.lead ? Q.X : A.X) - (act.lead ? act.q0 : A.X)) >= want - 0.01 || (!act.lead && el > STORY_FPS * 5) || el > STORY_FPS * 12) { setMode(A, "stand", t); finishAct(A, act, t); }
      return;
    }
    if (k === "touch") {
      const Q = P || B;
      if (!Q) { setMode(A, "touch", act.m0 ?? (act.m0 = t)); if (el >= 10) { setMode(A, "stand", t); finishAct(A, act, t); } return; }
      if (!act.ph) act.ph = "go";
      if (act.ph === "go") { if (approach(A, act, Q, t, { gap: -2 })) { act.ph = "in"; act.i0 = t; act.d = Math.sign(Q.X - A.X) || A.face; if (HUG_VERBS.test(act.b.verb || "")) showIcon(A, "heart", t, 14); } return; }
      if (act.d !== A.face && !act.turned) { act.turned = true; if (heading(A, act.d, t)) return; }
      if (A.turn) return;
      const e = t - act.i0;
      setMode(A, "touch", act.i0);
      if (e < 3) A.X += act.d * 1; else if (e >= 9 && e < 12) A.X -= act.d * 1;
      if (e >= 12) { setMode(A, "stand", t); finishAct(A, act, t); }
      return;
    }
    if (k === "fight") {
      const Q = P || B;
      if (!Q) { setMode(A, "fight", act.m0 ?? (act.m0 = t)); if (el >= 16) { setMode(A, "stand", t); finishAct(A, act, t); } return; }
      if (!act.ph) act.ph = "go";
      if (act.ph === "go") { if (approach(A, act, Q, t, { gap: 1, gait: "trot" })) { act.ph = "x"; act.x0 = t; } return; }
      const d = Math.sign(Q.X - A.X) || A.face;
      if (d !== A.face && heading(A, d, t)) return;
      if (A.turn) return;
      const e = t - act.x0, r = e % 8, n = Math.floor(e / 8);
      setMode(A, "fight", act.x0);
      if (r < 2) A.X += d * 1.5; else if (r >= 5) A.X -= d * 1;
      if (r === 2) Q.shakeUntil = t + 3;
      // the other side answers: crouches under the blow, lunges back on the second exchange
      if (act.lead && !Q.fixed && (!Q.act || Q.act.done) && !Q.attach) {
        if (Math.sign(A.X - Q.X) && Math.sign(A.X - Q.X) !== Q.face && !Q.turn) Q.turn = { t0: t, from: Q.face };
        else if (!Q.turn) { setMode(Q, n === 1 ? "fight" : "crouch", act.x0 + n * 8); if (n === 1 && r >= 4 && r < 6) Q.X -= d * 1.5; else if (n === 1 && r >= 6) Q.X += d * 1.5; }
      }
      if (e >= 24) { setMode(A, "stand", t); if (act.lead && !Q.fixed && (!Q.act || Q.act.done) && !Q.attach) setMode(Q, "stand", t); finishAct(A, act, t); }
      return;
    }
    if (k === "dance") {
      const Q = B;
      if (!act.ph) act.ph = Q && gapX(A, Q) > 10 ? "go" : "dance";
      if (act.ph === "go") { if (approach(A, act, Q, t, { gap: 5 })) act.ph = "dance"; return; }
      if (act.d0 == null) act.d0 = t;
      const e = t - act.d0, r = e % 10;
      setMode(A, "dance", act.d0);
      if (!A.hover) A.bob = r < 5 ? 4 * Math.sin((Math.PI * r) / 5) : 0;
      if (r === 5 && !A.turn) A.turn = { t0: t, from: A.face };
      if (e >= 40 && !A.turn) { setMode(A, "stand", t); finishAct(A, act, t); }
      return;
    }
    if (k === "work") {
      const Q = P || B;
      if (!act.ph) act.ph = Q && !heldBy(Q, A) && gapX(A, Q) > 3 ? "go" : "face";
      if (act.ph === "go") { if (approach(A, act, Q, t, { gap: 1 })) act.ph = "face"; return; }
      if (act.ph === "face") { if (Q && !heldBy(Q, A) && heading(A, Math.sign(Q.X - A.X) || A.face, t)) return; if (A.turn) return; act.ph = "work"; act.w0 = t; }
      setMode(A, "work", act.w0);
      if (t - act.w0 >= 30) { setMode(A, "stand", t); finishAct(A, act, t); }
      return;
    }
    finishAct(A, act, t);
  }

  // hop onto C (or to world x gx at alt ga): a 12-tick jump whose height is the timeline's alt (the pose only squashes / stretches)
  function leapTo(A, act, t, C, H = 10, gx = null, ga = null) {
    if (!act.lp) {
      const tx = gx != null ? gx : C.X;
      const d = Math.sign(tx - A.X) || A.face;
      if (heading(A, d, t)) return false;
      if (A.turn) return false;
      act.lp = { t0: t, x0: A.X, y0: A.y, a0: A.alt, x1: tx, y1: C ? yFor(A, C.y + (gx != null ? 0 : 0.4)) : A.y, a1: ga != null ? ga : topOf(C), H };
      A.jump = { t0: t, x0: A.X, d, D: 0, H: 0, y0: A.y, gy: A.y };
      A.support = null;
      setMode(A, "jump", t);
    }
    const L = act.lp, j = t - L.t0, u = clamp((j - 2 + 1) / 7, 0, 1);
    A.altCtl = true;
    A.X = L.x0 + (L.x1 - L.x0) * u; A.y = L.y0 + (L.y1 - L.y0) * u;
    A.alt = L.a0 + (L.a1 - L.a0) * u + 4 * L.H * u * (1 - u);
    if (j >= JUMP_TICKS - 1) {
      A.jump = null; act.lp = null; A.alt = L.a1; setMode(A, "stand", t);
      if (ga == null && C) A.support = C;
      A.hover = false;
      return true;
    }
    return false;
  }

  function flyStep(A, act, t, el, B) {
    if (!act.init) {
      act.init = true; A.hover = true; A.support = null; A.swim = false;
      const rel = act.b.rel;
      act.away = !!B && (rel === "away" || rel === "flee");
      act.track = !!B && (rel === "follow" || rel === "chase" || rel === "with");
      act.onTop = !!B && rel === "on";
      act.land = !!B && !act.away && !act.track && rel !== "at";
      act.cruise = clamp(18 + A.h * 0.6, 18, 44);
      act.d0 = (B ? (act.away ? Math.sign(A.X - B.X) : Math.sign(B.X - A.X)) : 0) || act.b.dir || A.face || 1;
      act.x0 = A.X; act.dist = MOVE_DIST.gallop * A.sf * 1.2;
      act.long = !act.land;
    }
    let gx, gy = A.y, galt = act.cruise;
    if (B && !act.away) {
      const side = sideOf(act, A, B);
      gx = act.onTop ? B.X : B.X + side * (hwW(A) + hwW(B) + (act.track ? 8 : 2));
      gy = yFor(A, B.y + (act.onTop ? 0.4 : 0));
      if (act.onTop) galt = Math.max(galt, topOf(B) + 10);
      if (act.track || act.b.rel === "at") galt = Math.max(B.alt + 8, act.cruise * 0.7);
    } else gx = act.x0 + act.d0 * act.dist;
    const v = speedOf(A, "trot") * 1.25;
    const dx = gx - A.X, d = Math.sign(dx) || A.face;
    A.altCtl = true;
    setMode(A, "fly", act.m0 ?? (act.m0 = t));
    if (Math.abs(dx) > 1 && d !== A.face && heading(A, d, t)) return;
    const landAlt = act.onTop ? topOf(B) : 0;
    const near = Math.abs(dx), span = Math.max(24, (galt - landAlt) * 1.6);
    let want = galt;
    if (act.land && near < span) want = landAlt + (galt - landAlt) * (near / span);
    A.alt += clamp(want - A.alt, -2.5, 2.5);
    if (A.alt >= Math.min(galt * 0.35, 8) || (act.land && near < span)) {
      const x0 = A.X;
      stepTo(A, gx, gy, v);
      A.phase += Math.abs(A.X - x0) / 12;
    }
    // leaving the world: flies off the frame
    const out = gx < hwW(A) + 2 || gx > worldW - hwW(A) - 2;
    if (out && (!B || act.away)) { act.leaving = true; if (offFrame(A, camState.x ?? 0) && el > 2) { A.on = false; A.hover = false; A.alt = 0; return finishAct(A, act, t); } }
    if (act.land) {
      if (Math.abs(gx - A.X) < 0.6 && Math.abs(A.alt - landAlt) < 0.6) { A.alt = landAlt; A.hover = false; if (act.onTop) A.support = B; setMode(A, "stand", t); return finishAct(A, act, t); }
    } else if (B && !act.away) { if ((Math.abs(gx - A.X) < 3 && el > 8) || el > STORY_FPS * 8) return finishAct(A, act, t); }
    else if (!out && Math.abs(A.X - act.x0) >= act.dist - 0.01) return finishAct(A, act, t);
    if (el > STORY_FPS * 16) finishAct(A, act, t);
  }

  function swimStep(A, act, t, el, B) {
    if (!act.init) {
      act.init = true; A.hover = false; A.support = null;
      const rel = act.b.rel;
      act.away = !!B && (rel === "away" || rel === "flee");
      act.track = !!B && (rel === "follow" || rel === "chase" || rel === "with");
      act.d0 = (B ? (act.away ? Math.sign(A.X - B.X) : Math.sign(B.X - A.X)) : 0) || act.b.dir || A.face || 1;
      act.x0 = A.X; act.dist = 100 * A.sf; act.long = !B;
      act.wy = water ? (inWaterRow(A.y) ? clamp(A.y, water.yTop + 2, water.yEnd - 2) : clamp(A.y, water.yTop + 2, water.yEnd - 2)) : A.y;
    }
    let gx, gy = act.wy;
    if (B && !act.away) { gx = B.X + sideOf(act, A, B) * (hwW(A) + hwW(B) + (act.track ? 6 : 2)); if (water) gy = clamp(B.y, water.yTop + 2, water.yEnd - 2); }
    else gx = act.x0 + act.d0 * act.dist;
    const d = Math.sign(gx - A.X) || A.face;
    if (Math.abs(gx - A.X) > 1 && d !== A.face && heading(A, d, t)) return;
    if (water) { A.swim = inWaterRow(A.y); }
    else { A.altCtl = true; A.alt = Math.max(0, A.alt - 2); A.bob = 3 + 2 * Math.sin((2 * Math.PI * el) / 16); }
    setMode(A, A.swim || !water ? "swim" : "walk", act.m0 ?? (act.m0 = t));
    const x0 = A.X, y0 = A.y;
    const arrived = stepTo(A, gx, gy, speedOf(A, "walk") * 1.15);
    A.phase += Math.hypot(A.X - x0, (A.y - y0) * 2) / (STRIDE.walk * A.sf);
    if (water) A.swim = inWaterRow(A.y);
    const out = gx < hwW(A) + 2 || gx > worldW - hwW(A) - 2;
    if (out) { act.leaving = true; if (offFrame(A, camState.x ?? 0) && el > 2) { A.on = false; return finishAct(A, act, t); } }
    if ((arrived && !act.track) || (act.track && Math.abs(gx - A.X) < 2 && el > 8) || el > STORY_FPS * 12) { A.bob = 0; if (!A.swim) setMode(A, "stand", t); finishAct(A, act, t); }
  }

  function driveStep(A, act, t, el, B) {
    if (!act.init) {
      act.init = true; A.hover = false;
      const rel = act.b.rel;
      act.V = (B && (rel === "on" || rel === "with")) ? B : A.attach && A.attach.kind === "ride" ? A.attach.to : B && A.support === B ? B : act.b.vehicle && byId.get(act.b.vehicle) && byId.get(act.b.vehicle).on ? byId.get(act.b.vehicle) : null;
      act.D = act.tg.find((X) => X !== act.V && X.on) || null;
      act.ph = act.V && !(A.attach && A.attach.to === act.V) ? "board" : "go";
      if (!act.lead && act.V && act.members[0] && act.members[0] !== A) act.ph = act.V && A.attach && A.attach.to === act.V ? "ride" : "board";
    }
    const V = act.V, D = act.D;
    if (act.ph === "board") {
      if (!act.lp && !act.near) { if (approach(A, act, V, t, { x: V.X - sideOf(act, A, V) * hwW(V) * 0.2, y: V.y + 0.4 })) act.near = true; return; }
      if (leapTo(A, act, t, V, 6, V.X, topOf(V) * 0.5)) {
        A.attach = { to: V, dx: 0, dy: 0.4, alt: Math.max(0, topOf(V) * 0.5 - V.alt), kind: "ride", faceRel: false };
        act.ph = act.lead ? "go" : "ride";
      }
      return;
    }
    if (act.ph === "ride") { if (GAIT_POSES.includes(A.mode)) setMode(A, "stand", t); if (el > 6) finishAct(A, act, t); return; }
    const Mv = V || A;
    if (act.mx0 == null) { act.mx0 = Mv.X; act.d0 = D ? Math.sign(D.X - Mv.X) || Mv.face : act.b.dir || A.face || 1; act.long = !D; }
    const gx = D ? D.X - act.d0 * (hwW(Mv) + hwW(D) + 3) : act.mx0 + act.d0 * MOVE_DIST.drive * Mv.sf;
    const d = Math.sign(gx - Mv.X) || Mv.face;
    if (Math.abs(gx - Mv.X) > 1 && d !== Mv.face) { if (!Mv.turn) Mv.turn = { t0: t, from: Mv.face }; if (Mv !== A) setMode(A, "stand", t); return; }
    if (Mv.turn) return;
    const g = Mv.rigid || V ? (Mv.rigid ? "drive" : "trot") : A.rigid ? "drive" : "glide";
    setMode(Mv, g, act.m0 ?? (act.m0 = t));
    if (Mv !== A) setMode(A, "stand", t);
    const x0 = Mv.X;
    const arrived = stepTo(Mv, gx, D ? yFor(Mv, D.y) : Mv.y, speedOf(Mv, "drive") * (Mv.rigid ? 1 : 0.8));
    advanceGait(Mv, g === "drive" ? "drive" : g, Math.abs(Mv.X - x0));
    if (Mv !== A) Mv.driven = true;
    const out = gx < hwW(Mv) + 2 || gx > worldW - hwW(Mv) - 2;
    if (out) { act.leaving = true; if (offFrame(Mv, camState.x ?? 0) && el > 2) { Mv.on = false; if (Mv !== A) A.on = false; return finishAct(A, act, t); } }
    if (arrived || el > STORY_FPS * 14) { setMode(Mv, "stand", t); finishAct(A, act, t); }
  }

  // after every actor stepped: carried / riding actors follow their carrier, sitters stay on top of their support, everything else that is
  // up in the air without a reason comes down; dithered fades ease toward their goal
  function settle(t) {
    for (let pass = 0; pass < 3; pass++) for (const A of actors) {
      if (!A.attach) continue;
      const k = A.attach, B = k.to;
      if (!B.on) { A.on = false; continue; }
      A.X = B.X + (k.faceRel ? B.face : 1) * k.dx; A.y = B.y + k.dy; A.alt = B.alt + B.bob + k.alt;
      if (k.kind === "ride" && !A.turn) A.face = B.face;
      A.depth = Math.min(3, (B.depth || 0) + 1);
    }
    for (const A of actors) {
      if (A.attach) continue;
      A.depth = 0;
      if (A.support) {
        const S = A.support;
        if (!S.on || Math.abs(A.X - S.X) > hwW(S) + hwW(A) * 0.25 || S.support === A || (S.attach && S.attach.to === A)) A.support = null;
        else if (!A.altCtl) { A.alt = topOf(S); A.y = S.y + 0.4; A.depth = 1; }
      }
      if (!A.support && !A.hover && !A.flight && !A.jump && !A.altCtl && A.alt > 0) A.alt = Math.max(0, A.alt - 3);
      if (A.swim && !inWaterRow(A.y)) A.swim = false;
    }
    for (const A of actors) {
      if (A.vis !== A.visGoal) A.vis = A.vis < A.visGoal ? Math.min(A.visGoal, A.vis + 0.1) : Math.max(A.visGoal, A.vis - 0.1);
      if (A.goneAfterFade && A.vis <= 0) { A.on = false; A.gone = true; A.goneAfterFade = false; }
    }
  }

  // ---- camera: follow the running beats' actors (subject + targets), the subject kept inside the frame
  function camGoal(t) {
    const running = [];
    for (const b of beats) { const r = beatRun[b.i]; if (r.start != null && r.start <= t && (r.end == null || r.end >= t - 2)) running.push(b); }
    // before the first beat: frame the first beat group (the establishing shot shows who the story starts with)
    if (!running.length && camState.x == null && groups.length) running.push(...groups[0]);
    running.sort((p, q) => (beatRun[q.i].start ?? 0) - (beatRun[p.i].start ?? 0) || q.i - p.i);    // newest first: it has priority
    let focus = [];
    const leaving = (A) => A.act && ((A.act.kind === "move" && A.act.rel === "exit") || A.act.leaving);
    const add = (A, wgt, prio) => { if (A && (A.on || camState.x == null) && !leaving(A) && !focus.some((x) => x.A === A)) focus.push({ A, wgt, prio }); };
    running.forEach((b, r) => { for (const id of b.who) add(byId.get(id), 1, r); });
    running.forEach((b, r) => { for (const id of b.target) add(byId.get(id), 0.6, null); for (const id of b.patient || []) add(byId.get(id), 0.6, null); });
    // soft focus: actors of beats that ended in the last 3 s stay framed when they fit (smooth hand-over between beats)
    for (const b of beats) {
      const r = beatRun[b.i];
      if (r.end == null || t - r.end > 3 * STORY_FPS || running.includes(b)) continue;
      for (const id of [...b.who, ...b.target]) add(byId.get(id), 0.3, 100 + (t - r.end));
    }
    // an actor still walking in is framed only once it is inside the picture
    focus = focus.filter(({ A }) => A.on && (!(A.act && A.act.kind === "enter") || !offFrame(A, camState.x ?? 0)));
    if (!focus.length) focus = camState.focus.filter(({ A }) => A.on && !leaving(A));
    if (!focus.length && camState.x == null) focus = actors.filter((A) => A.on).map((A) => ({ A, wgt: 1, prio: 0 }));
    camState.focus = focus;
    if (!focus.length) return camState.goal ?? M / 2;
    const want = ({ A }) => ((A.X + A.vx * 5) / worldW * LW(A.y) - VIEW_W / 2) / f(A.y);
    let s = 0, w = 0;
    for (const e of focus) { s += e.wgt * want(e); w += e.wgt; }
    let goal = s / w;
    // keep the subjects inside a 20px margin, newest beat first; a subject that no longer fits with the others is dropped from the
    // constraint (it may leave the frame), so the newest beat's subject is always framed
    let lo = -Infinity, hi = Infinity;
    for (const { A, prio } of focus.filter((e) => e.prio != null).sort((p, q) => p.prio - q.prio)) {
      const L = (A.X / worldW) * LW(A.y), fy = f(A.y);
      const l2 = Math.max(lo, (L + A.w / 2 + 20 - VIEW_W) / fy), h2 = Math.min(hi, (L - A.w / 2 - 20) / fy);
      if (l2 <= h2) { lo = l2; hi = h2; }
    }
    if (lo <= hi) goal = clamp(goal, lo, hi);
    camState.goal = clamp(goal, 0, M);
    return camState.goal;
  }
  function stepCamera(t) {
    const goal = camGoal(t);
    if (camState.x == null) { camState.x = goal; camState.v = 0; }
    const w = 0.22;
    camState.v += w * w * (goal - camState.x) - 2 * w * camState.v;
    camState.x = clamp(camState.x + camState.v, 0, M);
    if (camState.x === 0 || camState.x === M) camState.v = 0;
    camX.push(camState.x);
  }

  // ---- main loop
  const actDone = (act) => act.done;
  for (t = 0; t < MAX_SCENE_TICKS; t++) {
    // start the next beat group when the previous one has released
    if (gNext < groups.length) {
      let ready;
      if (gNext === 0) ready = t >= INTRO;
      else {
        const prev = groups[gNext - 1];
        ready = prev.every((b) => {
          const r = beatRun[b.i];
          if (r.start == null) return false;
          if (r.end != null && t >= r.end + GAP) return true;
          const long = r.acts.some((x) => (x.kind === "move" && (LONG_RELS.has(x.rel) || x.rel === null)) || x.long);
          return long && t >= r.start + LEAD;
        });
      }
      if (ready) {
        for (const b of groups[gNext]) {
          beatRun[b.i].start = t;
          const members = b.who.map((id) => byId.get(id));
          for (const A of members) {
            const act = makeAct(A, b, members);
            if (interruptible(A)) beginAct(A, act, t);
            else A.queue.push(act);
          }
        }
        gNext++;
      }
    }
    // the camera of the previous tick decides who left the frame
    for (const A of actors) { A.bob = 0; A.altCtl = false; A.driven = false; A.dragged = false; A.sX = A.X; A.sY = A.y; }
    for (const A of actors) {
      const x0 = A.X, y0 = A.y;
      stepActor(A, t);
      A.vx = A.X - x0; A.vy = A.y - y0;
    }
    if (isV5) {
      settle(t);
      for (const A of actors) if (A.attach || A.driven || A.dragged || A.flight) { A.vx = A.X - A.sX; A.vy = A.y - A.sY; }
    }
    // beat bookkeeping: a beat ends when all its actions did
    for (const b of beats) {
      const r = beatRun[b.i];
      if (r.start == null || r.end != null || !r.acts.length) continue;
      const pending = b.who.some((id) => { const A = byId.get(id); return A.queue.some((q) => q.beat === b.i) || (A.act && A.act.beat === b.i && !A.act.done); });
      if (!pending && r.acts.every(actDone)) r.end = Math.max(...r.acts.map((a) => a.end ?? t));
    }
    stepCamera(t);
    for (const A of actors) {
      const R = A.rec;
      R.x.push(A.X); R.y.push(A.y); R.face.push(A.face); R.on.push(A.on ? 1 : 0); R.mode.push(POSES.indexOf(A.mode)); R.modeT0.push(A.modeT0);
      R.prev.push(A.prev ? POSES.indexOf(A.prev) : -1); R.phase.push(A.mode === "bound" ? A.boundT / BOUND_CYCLE : A.phase);
      R.turnU.push(A.turn ? (t - A.turn.t0) / TURN_TICKS : -1);
      R.jumpT.push(A.jump ? t - A.jump.t0 : -1); R.jumpH.push(A.jump ? A.jump.H : 0);
      const altNow = Math.max(0, A.alt + A.bob);
      R.alt.push(altNow); R.scale.push(A.scaleK); R.vis.push(A.vis);
      R.icon.push(A.iconUntil >= t ? A.icon : -1); R.iconT.push(A.iconUntil >= t ? t - A.iconT0 : 0);
      R.sink.push(A.swim && inWaterRow(A.y) && altNow < 1 && !A.attach ? 1 : 0); R.depth.push(A.depth);
      R.shake.push(t < A.shakeUntil ? (t % 2 ? 1 : -1) : 0);
    }
    // finished: every group started and every action done (and no turns running) -> a tail, then stop
    if (gNext >= groups.length && endTick == null) {
      const busy = actors.some((A) => A.act || A.queue.length || A.turn || A.jump || A.flight || A.vis !== A.visGoal);
      if (!busy) endTick = Math.max(t + TAIL, holdUntil);
    } else if (endTick != null && actors.some((A) => A.act)) endTick = null;
    if (endTick != null && t >= endTick) break;
  }
  const ticks = camX.length;
  for (const l of speech) if (l.t1 == null) l.t1 = ticks;
  const pack = (A) => ({
    id: A.id, species: A.species, w: A.w, h: A.h,
    x: Float32Array.from(A.rec.x), y: Float32Array.from(A.rec.y), face: Int8Array.from(A.rec.face), on: Uint8Array.from(A.rec.on),
    mode: Int8Array.from(A.rec.mode), modeT0: Int32Array.from(A.rec.modeT0), prev: Int8Array.from(A.rec.prev), phase: Float32Array.from(A.rec.phase),
    turnU: Float32Array.from(A.rec.turnU), jumpT: Int16Array.from(A.rec.jumpT), jumpH: Int16Array.from(A.rec.jumpH),
    alt: Float32Array.from(A.rec.alt), scale: Float32Array.from(A.rec.scale), vis: Float32Array.from(A.rec.vis), icon: Int8Array.from(A.rec.icon),
    iconT: Int16Array.from(A.rec.iconT), sink: Uint8Array.from(A.rec.sink), depth: Int8Array.from(A.rec.depth), shake: Int8Array.from(A.rec.shake),
    rigid: A.rigid, fixed: A.fixed
  });
  return {
    ticks, worldW, fps: STORY_FPS,
    actors: actors.map(pack),
    cam: Float32Array.from(camX),
    speech,
    beats: beats.map((b) => ({ i: b.i, who: b.who, do: b.do, rel: b.rel, target: b.target, s: b.s, text: b.text, sync: b.sync, start: beatRun[b.i].start, end: beatRun[b.i].end,
      ...(b.motion ? { motion: b.motion, patient: b.patient || [], verb: b.verb || "", src: b.src } : {}) })),
    lines, caption: scene.caption || null
  };
}

// ------------------------------------------------------------------------------------------------ sampling
// State of the scene at tick t (fractional t interpolates positions and the camera; poses use floor(t)).
export function frameState(tl, t, sentences = []) {
  const n = tl.ticks;
  const tc = clamp(t, 0, n - 1);
  const k = Math.floor(tc), k1 = Math.min(n - 1, k + 1), u = tc - k;
  const camX = tl.cam[k] + (tl.cam[k1] - tl.cam[k]) * u;
  const actors = [];
  for (const a of tl.actors) {
    if (!a.on[k]) continue;
    const jump = Math.abs(a.x[k1] - a.x[k]) > 12 || !a.on[k1];
    const X = jump ? a.x[k] : a.x[k] + (a.x[k1] - a.x[k]) * u;
    const y = jump ? a.y[k] : a.y[k] + (a.y[k1] - a.y[k]) * u;
    const mode = POSES[a.mode[k]] || "stand";
    const st = {
      id: a.id, X, y, face: a.face[k], mode, t: k - a.modeT0[k], prev: a.prev[k] >= 0 ? POSES[a.prev[k]] : null, phase: a.phase[k],
      turnU: a.turnU[k] >= 0 ? a.turnU[k] : null, jumpT: a.jumpT[k] >= 0 ? a.jumpT[k] : null, jumpH: a.jumpH[k], breathT: k, w: a.w, h: a.h
    };
    if (a.alt) {   // v5 fields (compileTimeline always records them; older packed timelines may not have them)
      st.alt = jump ? a.alt[k] : a.alt[k] + (a.alt[k1] - a.alt[k]) * u;
      st.scale = a.scale[k]; st.vis = a.vis[k]; st.icon = a.icon[k] >= 0 ? ICONS[a.icon[k]] : null; st.iconT = a.iconT[k];
      st.sink = a.sink[k]; st.depth = a.depth[k]; st.shake = a.shake[k]; st.rigid = a.rigid; st.fixed = a.fixed;
    }
    actors.push(st);
  }
  const speech = tl.speech.filter((l) => l.t0 <= k && k < l.t1);
  // subtitle: the sentence of the latest beat that has started (the first one while the scene opens)
  let beat = null;
  for (const b of tl.beats) if (b.start != null && b.start <= k && (!beat || b.start >= beat.start)) beat = b;
  const shown = beat || tl.beats[0] || null;
  let subtitle = shown ? (shown.s != null && sentences[shown.s] != null ? sentences[shown.s] : shown.text || "") : "";
  if (!shown && tl.lines && tl.lines.length) { const l = tl.lines.find((x) => k < x.t1) || tl.lines[tl.lines.length - 1]; subtitle = l.text; }
  else if (!shown && tl.caption) subtitle = tl.caption;
  return { camX, actors, speech, subtitle, beat: beat ? beat.i : -1 };
}

// screen x of an actor's centre for camera x camX (same mapping as the renderer)
export function actorScreenX(par, worldW, X, y, camX) {
  const f = par.rowFactor(y);
  return (X / worldW) * par.layerW(f) - Math.round(camX * f);
}

// ------------------------------------------------------------------------------------------------ parser output (animal-rigs parse_story.py IR)
// POST /api/parse (tools/serve.py --parser) returns the parser's raw IR:
//   { scenes:[{place, time, caption, cast:[{id, species, pose?}], beats:[{who, do, rel?, target?, text?, sync?, s, verb?, prop?, dest?, ...}]}],
//     sentences:[{i, text, beats, animals}], declined:[nouns], unknown:[verb phrases], trace:[lines], classified?:[...], unseen?:[{s, word}] }
// storyFromParser(ir, text) -> a story JSON for normalizeStory: sentences as strings (quotes put back), per scene a generated `setup`
// (world width by cast size, actors spread over it facing the middle, an animal first seen doing something in a later sentence walks
// in from off stage) and `lines` (the scene's sentences, shown as subtitles when it has no beats). Never throws.
const QUOTE_RE = /["“”]([^"“”]+)["“”]/g;
export function storyFromParser(ir, text = "") {
  ir = isObj(ir) ? ir : {};
  text = String(text || "");
  const quotes = [...text.matchAll(QUOTE_RE)].map((m) => m[1].trim());
  const unq = (s) => String(s ?? "").replace(/zq(\d+)qz/g, (m, k) => (quotes[+k] != null ? `"${quotes[+k]}"` : "\"...\"")).replace(/\s+([.!?,])/g, "$1").replace(/([.!?]")\./g, "$1").trim();
  const sentences = [];
  for (const se of Array.isArray(ir.sentences) ? ir.sentences : []) {
    if (!isObj(se)) continue;
    const i = Number.isInteger(se.i) && se.i >= 0 && se.i < 10000 ? se.i : sentences.length;
    sentences[i] = unq(se.text);
  }
  for (let i = 0; i < sentences.length; i++) if (sentences[i] == null) sentences[i] = "";
  const scenes = (Array.isArray(ir.scenes) ? ir.scenes : []).filter(isObj);
  const sOf = (sc) => (Array.isArray(sc.beats) ? sc.beats : []).filter(isObj).map((b) => b.s).filter(Number.isFinite);
  const firstS = scenes.map((sc) => (sOf(sc).length ? Math.min(...sOf(sc)) : null));
  const lastS = scenes.map((sc) => (sOf(sc).length ? Math.max(...sOf(sc)) : null));
  const out = scenes.map((sc, k) => {
    const cast = (Array.isArray(sc.cast) ? sc.cast : []).filter((c) => isObj(c) || typeof c === "string");
    const ids = cast.map((c) => String(isObj(c) ? c.id ?? c.species ?? "" : c));
    const beats = (Array.isArray(sc.beats) ? sc.beats : []).filter(isObj);
    const n = ids.length;
    const world = Math.min(4, Math.max(2, 2 + (n - 4) * 0.25));
    const s0 = firstS[k];
    const setupCast = {};
    ids.forEach((id, j) => {
      const xn = 5 + (j - (n - 1) / 2) * (n > 1 ? Math.min(1.2, 8.4 / (n - 1)) : 0);
      const first = beats.find((b) => asList(b.who).includes(id) || asList(b.target).includes(id));
      // off stage until its first beat when that comes in a later sentence than the scene's start and it is the one acting
      const off = !!(first && s0 != null && Number.isFinite(first.s) && first.s > s0 && asList(first.who).includes(id));
      setupCast[id] = { x: xn, d: 5 + ((j % 3) - 1) * 1.5, face: xn <= 5 ? "right" : "left", off };
    });
    // the scene's sentences: from just after the previous scene's last beat up to its own last beat (or the next scene's first)
    const lo = k === 0 ? 0 : (lastS[k - 1] ?? firstS[k] ?? 0) + 1;
    const nextFirst = firstS.slice(k + 1).find((x) => x != null);
    const hi = lastS[k] ?? (nextFirst != null ? nextFirst - 1 : sentences.length - 1);
    const lines = sentences.slice(lo, hi + 1).filter(Boolean);
    return { place: sc.place ?? null, time: sc.time ?? null, caption: sc.caption ?? null, cast: sc.cast, beats: sc.beats, lines, setup: { world, cast: setupCast } };
  });
  const first = sentences.find(Boolean) || text.trim() || "Your story";
  return { title: first.length > 60 ? first.slice(0, 57) + "..." : first, text, source: "typed story, parsed by animal-rigs parse_story.py", sentences, scenes: out };
}

// The "what the parser understood" report: scenes, cast, one line per beat (sentence -> who / do / rel / target) and every miss, from
// the raw IR and its normalised story (normalizeStory(storyFromParser(ir, text), opts)). opts.vocab / opts.priors mark declined or
// unused nouns the sprite model could have drawn. Pure data; simple.html renders it. Never throws.
export function explainParse(ir, story, opts = {}) {
  ir = isObj(ir) ? ir : {};
  const vocab = opts.vocab instanceof Set ? opts.vocab : null, priors = opts.priors || null;
  // a word the sprite model can draw as a creature (needs the vocab or the priors to say so)
  const drawable = (w) => {
    for (const x of singulars(String(w || "").toLowerCase())) {
      if (Object.prototype.hasOwnProperty.call(SPECIES, x)) return x;
      if ((vocab || priors) && isCreature(x, vocab, priors) && (!priors || !priors.anim || priors.anim[x] === "breathe")) return x;
    }
    return null;
  };
  const sents = story.sentences || [];
  const rawScenes = (Array.isArray(ir.scenes) ? ir.scenes : []).filter(isObj);
  const sentInfo = new Map((Array.isArray(ir.sentences) ? ir.sentences : []).filter(isObj).map((se) => [se.i, se]));
  const declined = asList(ir.declined), unknown = asList(ir.unknown);
  const unseen = (Array.isArray(ir.unseen) ? ir.unseen : []).filter(isObj);
  const classified = (Array.isArray(ir.classified) ? ir.classified : []).filter(isObj);
  const used = new Set();
  const misses = [];
  const miss = (kind, msg) => { misses.push({ kind, msg }); return { kind, msg }; };
  const wordsIn = (s) => new Set(String(sents[s] || "").toLowerCase().split(/[^a-z]+/).filter(Boolean));
  const scenes = story.scenes.map((sc, k) => {
    const raw = rawScenes[k] || {};
    const pk = resolvePlace(sc.place);
    const flags = [];
    if (sc.place && pk !== String(sc.place).toLowerCase() && PLACE_ALIAS[String(sc.place).toLowerCase()] !== pk) flags.push(miss("place", `place "${sc.place}" is not a backdrop here: shown as ${pk}`));
    for (const nt of story.notes.filter((x) => x.scene === k && x.beat == null && x.kind === "scene")) flags.push({ kind: "scene", msg: nt.msg });
    const cast = sc.cast.map((c) => {
      const f = c.speciesStatus !== "known" ? miss("species", story.notes.find((x) => x.scene === k && x.kind === "species" && x.msg.startsWith(c.id + ":"))?.msg || `${c.id}: ${c.asked} -> ${c.species}`) : null;
      return { id: c.id, species: c.asked || c.species, shown: c.species, caption: c.caption, status: c.speciesStatus, flag: f };
    });
    const rawBeats = (Array.isArray(raw.beats) ? raw.beats : []).filter(isObj);
    const beatRows = sc.beats.map((b) => {
      const rb = rawBeats[b.src] || {};
      const fl = [];
      if (b.fallback) fl.push(miss("verb", `no action for "${b.fallback.from}": ${b.fallback.why}, so ${b.fallback.to}`));
      for (const nt of story.notes.filter((x) => x.scene === k && x.beat === b.src && (x.kind === "rel" || x.kind === "who" || x.kind === "target"))) fl.push(miss(nt.kind, nt.msg));
      if (isObj(rb.prop)) fl.push(miss("ignored", `prop not drawn: ${rb.prop.kind || "?"} (${rb.prop.rel || "?"})`));
      if (rb.dest) fl.push(miss("ignored", `destination not shown: ${rb.dest}`));
      if (rb.voice) fl.push({ kind: "info", msg: `voice: ${rb.voice}` });
      if (rb.spread) fl.push({ kind: "info", msg: "spread out" });
      return { s: b.s, who: b.who, do: b.orig.do === "none" ? `none ("${b.orig.verb || "?"}")` : b.orig.do, rel: b.orig.rel, target: b.target, text: b.text, plays: b.fallback ? b.do : null, sync: b.sync, flags: fl };
    });
    for (const nt of story.notes.filter((x) => x.scene === k && x.beat != null && x.kind === "who" && !sc.beats.some((b) => b.src === x.beat))) beatRows.push({ s: rawBeats[nt.beat]?.s ?? null, who: [], do: String(rawBeats[nt.beat]?.do ?? "?"), rel: null, target: [], text: "", plays: "skipped", flags: [] });
    return { i: k, place: sc.place, placeShown: pk, time: sc.time, caption: sc.caption, cast, flags, beats: beatRows };
  });
  // sentences in order, each with its beats; a sentence that produced no beat is a miss
  const lines = [];
  for (let s = 0; s < sents.length; s++) {
    const where = scenes.findIndex((sc) => sc.beats.some((b) => b.s === s));
    const beats = where >= 0 ? scenes[where].beats.filter((b) => b.s === s) : [];
    const fl = [];
    const words = wordsIn(s);
    const dec = declined.filter((w) => words.has(w) || words.has(w + "s") || words.has(w + "es"));
    for (const w of dec) { used.add(w); const d = drawable(w); fl.push(miss("declined", d ? `"${w}": no species in the parser's lexicon (the sprite model could draw a ${d})` : `"${w}": not a character the parser knows`)); }
    for (const u of unseen.filter((x) => x.s === s && !dec.includes(String(x.lemma || "").toLowerCase()))) {
      const w = String(u.lemma || u.word || "").toLowerCase();
      const d = drawable(w);
      fl.push(d ? miss("species", `"${u.word}" ignored: not an animal the parser knows (the sprite model could draw a ${d})`) : { kind: "unused", msg: `"${u.word}" not used` });
    }
    if (!beats.length) fl.unshift(miss("dropped", sentInfo.get(s)?.animals ? "no beat: the parser found animals but no action it could stage" : "no beat: no animal the parser knows"));
    lines.push({ s, sentence: sents[s], scene: where, beats, flags: fl });
  }
  // beats without a sentence index (hand-written IR)
  scenes.forEach((sc, k) => { const loose = sc.beats.filter((b) => b.s == null || b.s >= sents.length); if (loose.length) lines.push({ s: null, sentence: "", scene: k, beats: loose, flags: [] }); });
  const leftover = declined.filter((w) => !used.has(w));
  for (const w of leftover) { const d = drawable(w); miss("declined", d ? `"${w}": no species in the parser's lexicon (the sprite model could draw a ${d})` : `"${w}": declined`); }
  for (const p of unknown) miss("verb", `unknown verb phrase "${p}"`);
  const totals = { sentences: sents.length, beats: story.scenes.reduce((a, sc) => a + sc.beats.length, 0), scenes: story.scenes.length,
    dropped: lines.filter((l) => l.s != null && !l.beats.length).length, fallbacks: misses.filter((m) => m.kind === "verb").length, misses: misses.length };
  return { totals, scenes, lines, declined, leftoverDeclined: leftover, unknown, classified, trace: asList(ir.trace), misses };
}
