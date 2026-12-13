// scene_v5.js -- scene-graph v5 model text (training/SPEC_v5.md) -> what the story runtime plays.
//
// ES module, no DOM. Depends on scene_compiler.js (repair / parse of the v4 lines) and scene_camera.js (constants only).
//
//   splitSentences(text)              JS port of training/v5_common.py split_sentences (defines the s<N> indices of beats)
//   parseV5(text, { sentences })      v5 text (one or more scenes) -> { kind: none|scene|story, scenes: [{ i, graphText, beats, objIds, ... }],
//                                     dropped: [{ scene, line, text, reason }], notes: [...] }. Never throws: malformed lines are
//                                     dropped and recorded; ids that are not objs of the scene and self-targets / self-patients are
//                                     removed from beats, s<N> past the story is clamped, beats past 12 a scene are dropped (all recorded).
//   prepareV5(parsed, { vocab, sideView })
//                                     repairs every scene's v4 + surround lines (scene_compiler.repairSceneGraph: OOV words, bad ids ...;
//                                     never sees the beat lines), drops surround captions repeating an obj / another role, keeps one caption per
//                                     obj id across scenes (ids persist: a character looks the same in every scene) and gives creatures
//                                     that move a side-view caption ("side-view fox walking"). -> { scenes: [{ graph, beats, ... }], cast }
//   v5SceneSetup(scene, layout)       one prepared scene + its solved layout (scene_render.solveSceneLayout items, bands, parallax) ->
//                                     the scene object scene_story.compileTimeline plays: every obj instance is an actor; the ones no
//                                     beat moves are `fixed` (drawn as ordinary props) but still targets / covers / supports.
//   explainV5(story, timelines)       the "What the model understood" report: sentence -> beats (verb -> motion, who, rel / target,
//                                     patient) with flags for `other`, fallbacks, dropped lines and ids.
//   v5Prompt(text)                    the planner input for a story vs a scene prompt (see V5_PLANNER below).
import { repairSceneGraph, parseSceneGraph } from "./scene_compiler.js";
import { resolveBandGeometry, solveSceneLayout } from "./scene_render.js";
import { makeParallax, VIEW_W } from "./scene_camera.js";
import { seatFarObjects } from "./scene_anim.js";

const VEHICLE_RE = /\b(boat|raft|canoe|kayak|ship|yacht|ferry|sailboat|rowboat|car|truck|van|bus|cart|wagon|carriage|sled|sleigh|bike|bicycle|tricycle|scooter|skateboard|tractor|train|tram|trolley|wheelbarrow|buggy|jeep|taxi|motorcycle|go-kart|kart|surfboard|balloon|plane|airplane|helicopter|rocket|ufo|spaceship|broom|carpet|toboggan|chariot|stroller)s?$/i;
export const MOTIONS = Object.freeze(["stand", "walk", "run", "sneak", "hop", "jump", "fly", "swim", "climb", "roll", "drive", "float", "fall", "enter", "exit",
  "sit", "lie", "sleep", "crouch", "rear", "alert", "wait", "hide", "look", "turn", "eat", "carry", "give", "push", "pull", "throw", "touch", "fight", "work",
  "dance", "say", "think", "emote", "appear", "vanish", "grow", "shrink", "other"]);
export const RELS = Object.freeze(["chase", "follow", "flee", "toward", "away", "to", "at", "with", "on"]);
export const PATIENT_MOTIONS = new Set(["carry", "give", "push", "pull", "throw", "eat", "work", "touch", "fight", "other"]);
const LOCOMOTION = new Set(["walk", "run", "sneak", "hop", "jump", "fly", "swim", "climb", "roll", "enter", "exit"]);
const REL_ALIAS = { towards: "toward", near: "to", beside: "to", into: "to", in: "to", inside: "to", behind: "to", under: "to", onto: "on", over: "on", from: "away", past: "away", around: "with", after: "chase", by: "to" };
const MOTION_ALIAS = { idle: "stand", stay: "wait", go: "walk", crawl: "sneak", leap: "jump", ride: "drive", sail: "drive", drift: "float", tumble: "fall",
  watch: "look", grab: "carry", take: "carry", hold: "carry", hug: "touch", attack: "fight", build: "work", laugh: "emote", wave: "emote", disappear: "vanish" };

// Planner integration (simple.html playTextV5, bundle web/models/smollm2-scene-v5-fast): the system line is the v4 one; the user turn is the raw prompt or the raw story
// (the model numbers sentences itself, by split_sentences). Stories need max_new 600 (p95 of story outputs is 406 tokens, max 730) and
// max_seq 768; scene prompts stay within v4 budgets.
export const V5_PLANNER = Object.freeze({ system: "Convert the scene description into a scene graph.", maxNewStory: 600, maxNewScene: 300, maxSeq: 768 });
export function v5Prompt(text) {
  const t = String(text ?? "").trim();
  const n = splitSentences(t).length;
  return { system: V5_PLANNER.system, user: t, kind: n >= 2 ? "story" : "scene", maxNew: n >= 2 ? V5_PLANNER.maxNewStory : V5_PLANNER.maxNewScene, maxSeq: V5_PLANNER.maxSeq };
}

// ------------------------------------------------------------------------------------------------ sentences (v5_common.split_sentences)
export const SPEECH_VERBS = ("said|says|asked|asks|shouted|shouts|cried|cries|yelled|yells|whispered|whispers|called|calls|replied|replies|answered|" +
  "answers|exclaimed|exclaims|squeaked|squeaks|laughed|laughs|giggled|giggles|added|adds|sang|sings|roared|roars|barked|barks|" +
  "chirped|chirps|beeped|beeps|muttered|mutters|grumbled|grumbles|announced|announces|screamed|screams|gasped|gasps|boomed|booms|" +
  "squealed|squeals|growled|growls|hissed|hisses|told|tells|begged|begs|wondered|wonders|thought|thinks");
// Python's str regexes are Unicode-aware (\b, \s); the u flag + explicit word-char classes reproduce them
const W = "[\\p{L}\\p{N}_]";
const TAG_RE = new RegExp(`^(?:[A-Za-z'-]+ ){0,4}(?:${SPEECH_VERBS})(?!${W})`, "u");
const BOUNDARY_RE = /[.!?]+["”’)]*\s+(?=["“‘(]?[A-Z0-9])/gu;
const ABBREV_RE = new RegExp(`(?<!${W})(?:Mr|Mrs|Ms|Dr|St|Prof|Mt)\\.$`, "u");
const QUOTE_END_RE = /[.!?]["”’]$/u;
export function splitSentences(text) {
  const t = String(text ?? "").trim().replace(/\s+/gu, " ");
  const out = [];
  let start = 0;
  for (const m of t.matchAll(BOUNDARY_RE)) {
    const end = m.index + m[0].length;
    if (ABBREV_RE.test(t.slice(0, end).trimEnd())) continue;
    if (QUOTE_END_RE.test(m[0].trimEnd()) && TAG_RE.test(t.slice(end))) continue;
    out.push(t.slice(start, end).trim());
    start = end;
  }
  if (t.slice(start).trim()) out.push(t.slice(start).trim());
  return out;
}

// ------------------------------------------------------------------------------------------------ parse
const ID_LIST_RE = /^[a-z0-9_]+(?:,[a-z0-9_]+)*$/;
const idList = (s) => String(s || "").toLowerCase().split(",").map((x) => x.trim()).filter(Boolean);
// `beat <who>: <motion>[ <patient>][ <rel> <target>] "<verb>" s<N>[ &][ "<text>"]` -> beat | { error }
export function parseBeatLine(line) {
  const m = /^beat\s+([^:]+?)\s*:\s*(.*)$/i.exec(String(line ?? "").trim());
  if (!m) return { error: "not a beat line" };
  const whoRaw = m[1].replace(/\s+/g, "").toLowerCase();
  if (!ID_LIST_RE.test(whoRaw)) return { error: `bad who "${m[1]}"` };
  const body = /^([a-z_]+)((?:\s+[^\s"]+)*?)\s+["“]([^"”]*)["”]\s+s(\d+)\s*(&)?\s*(?:["“]([^"”]*)["”]?)?\s*$/i.exec(m[2].trim());
  if (!body) return { error: /"/.test(m[2]) ? "malformed beat (fields out of order or unterminated)" : "malformed beat (no \"verb\" s<N>)" };
  const notes = [];
  let motion = body[1].toLowerCase();
  const toks = body[2].trim() ? body[2].trim().toLowerCase().split(/\s+/) : [];
  let patient = [], rel = null, target = [];
  const relOf = (w) => (RELS.includes(w) ? w : REL_ALIAS[w] || null);
  let i = 0;
  if (toks.length && !relOf(toks[0])) { if (ID_LIST_RE.test(toks[0])) patient = idList(toks[0]); else notes.push(`bad patient "${toks[0]}" dropped`); i = 1; }
  if (i < toks.length) {
    const r = relOf(toks[i]);
    if (r && toks[i + 1] && ID_LIST_RE.test(toks[i + 1])) {
      if (r !== toks[i]) notes.push(`rel "${toks[i]}" read as "${r}"`);
      rel = r; target = idList(toks[i + 1]); i += 2;
    } else if (!r && toks[i]) { notes.push(`unknown rel "${toks[i]}" dropped`); i += toks[i + 1] ? 2 : 1; }
    else { notes.push(`rel "${toks[i]}" without a target dropped`); i += 1; }
  }
  if (i < toks.length) notes.push(`extra words "${toks.slice(i).join(" ")}" ignored`);
  let fallback = null;
  if (!MOTIONS.includes(motion)) {
    const to = MOTION_ALIAS[motion] || "other";
    fallback = { from: motion, to };
    notes.push(`motion "${motion}" is not in the set: played as ${to}`);
    motion = to;
  }
  const verb = body[3].trim().toLowerCase() || motion;
  let text = body[6] != null ? body[6].trim() : "";
  if (text && motion !== "say" && motion !== "think") { notes.push(`text on a ${motion} beat ignored`); text = ""; }
  if (patient.length && !PATIENT_MOTIONS.has(motion)) {
    if (!target.length) { rel = LOCOMOTION.has(motion) ? "to" : "at"; target = patient; notes.push(`patient on "${motion}" read as its target (${rel})`); }
    else notes.push(`patient on "${motion}" dropped`);
    patient = [];
  }
  return { who: idList(whoRaw), motion, patient, rel, target, verb, s: Number(body[4]), sync: !!body[5], text, notes, fallback };
}

// v5 text -> scenes. opts.sentences: the story's sentences (s<N> range check)
export function parseV5(text, opts = {}) {
  const out = { kind: "scene", scenes: [], dropped: [], notes: [] };
  const raw = String(text ?? "").replace(/\r/g, "");
  const nSent = Array.isArray(opts.sentences) ? opts.sentences.length : null;
  let cur = null;
  const newScene = () => { cur = { i: out.scenes.length, lines: [], beatLines: [], beats: [], dropped: [], notes: [] }; out.scenes.push(cur); };
  const drop = (lineNo, line, reason) => { const d = { scene: cur ? cur.i : 0, line: lineNo, text: line, reason }; out.dropped.push(d); if (cur) cur.dropped.push(d); };
  const lines = raw.split("\n");
  lines.forEach((orig, idx) => {
    const n = idx + 1;
    const line = orig.trim();
    if (!line || /^```/.test(line)) return;
    if (/^none$/i.test(line) && !out.scenes.length) { out.kind = "none"; return; }
    if (/^scene\s*$/i.test(line)) { if (cur && (cur.lines.length || cur.beatLines.length)) newScene(); else if (!cur) newScene(); return; }
    if (!cur) newScene();
    if (/^beat\b/i.test(line)) {
      const b = parseBeatLine(line);
      if (b.error) return drop(n, line, b.error);
      cur.beatLines.push({ n, line, b });
      return;
    }
    // a header after the scene already has one (the model forgot the `scene` separator): start a new scene
    if (/^setting\s*:/i.test(line) && cur.lines.some((l) => /^setting\s*:/i.test(l.line))) newScene();
    cur.lines.push({ n, line });
  });
  if (out.kind === "none" && out.scenes.every((sc) => !sc.lines.length && !sc.beatLines.length)) { out.scenes = []; return out; }
  out.kind = out.scenes.some((sc) => sc.beatLines.length) || out.scenes.length > 1 ? "story" : "scene";
  // ids declared per scene (raw obj lines; repair may still rename / drop some: prepareV5 re-checks)
  for (const sc of out.scenes) {
    sc.graphText = sc.lines.map((l) => l.line).join("\n");
    const g = parseSceneGraph(sc.graphText);
    sc.objIds = new Set(g.objs.map((o) => o.id));
    for (const { n, line, b } of sc.beatLines) cleanBeat(sc, n, line, b, sc.objIds, nSent, out);
  }
  return out;
}

export const MAX_BEATS_PER_SCENE = 12;
function cleanBeat(sc, n, line, b, ids, nSent, out) {
  const notes = [...b.notes];
  const drop = (reason) => { const d = { scene: sc.i, line: n, text: line, reason }; out.dropped.push(d); sc.dropped.push(d); };
  if (sc.beats.length >= MAX_BEATS_PER_SCENE) return drop(`more than ${MAX_BEATS_PER_SCENE} beats in one scene`);
  const keep = (list, what) => list.filter((id) => { if (ids.has(id)) return true; notes.push(`${what} "${id}" is not an obj of this scene: dropped`); return false; });
  const who = keep(b.who, "who");
  // an actor never acts on / moves relative to itself (`beat fox: chase fox`): self-targets and self-patients are dropped
  const notSelf = (list, what) => list.filter((id) => { if (!who.includes(id)) return true; notes.push(`${what} "${id}" is the actor itself: dropped`); return false; });
  const patient = notSelf(keep(b.patient, "patient"), "patient"), target = notSelf(keep(b.target, "target"), "target");
  if (!who.length) return drop(`nobody left to act (${notes.join("; ") || "no who"})`);
  let rel = b.rel;
  if (rel && !target.length) rel = null;
  let sync = b.sync;
  if (sync && !sc.beats.length) { sync = false; notes.push("& on the first beat of a scene ignored"); }
  let s = b.s;
  if (nSent != null && s >= nSent) { notes.push(`s${s} is past the last sentence (s${nSent - 1}): clamped`); s = Math.max(0, nSent - 1); }
  sc.beats.push({ i: sc.beats.length, src: n, line, who, motion: b.motion, patient, rel, target, verb: b.verb, s, sync, text: b.text, notes, fallback: b.fallback });
}

// surround captions that repeat an obj of the scene or a caption of another surround role are dropped (a role left empty loses its line)
export function dedupeSurround(graphText) {
  const lines = String(graphText ?? "").split("\n");
  const objCaps = new Set();
  for (const l of lines) { const m = OBJ_LINE_RE.exec(l); if (m) { objCaps.add(m[2].trim()); objCaps.add(m[2].trim().replace(/^side-view\s+|\s+(walking|flying|swimming)$/g, "")); } }
  const used = new Set(), notes = [];
  const out = [];
  for (const l of lines) {
    const m = /^surround\s+([a-z_]+)\s*:\s*(.*)$/.exec(l);
    if (!m) { out.push(l); continue; }
    const keep = [];
    for (const c of m[2].split(",").map((x) => x.trim()).filter(Boolean)) {
      if (objCaps.has(c)) notes.push(`surround ${m[1]}: "${c}" repeats an obj: dropped`);
      else if (used.has(c)) notes.push(`surround ${m[1]}: "${c}" repeats another surround caption: dropped`);
      else { keep.push(c); used.add(c); }
    }
    if (keep.length) out.push(`surround ${m[1]}: ${keep.join(", ")}`);
    else notes.push(`surround ${m[1]} line dropped (nothing left)`);
  }
  return { text: out.join("\n"), notes };
}

// ------------------------------------------------------------------------------------------------ prepare (repair, persistence, captions)
const CREATURE_ANIM = "breathe";
// side-view caption for a moving creature: walking, or flying / swimming when that is all it does in the story
function sideCaption(caption, motions) {
  const ws = caption.split(" ");
  if (ws.includes("side-view") || ws.length > 3) return caption;
  const loco = [...motions].filter((m) => LOCOMOTION.has(m) || m === "drive" || m === "dance");
  if (!loco.length) return caption;
  const only = (m) => loco.every((x) => x === m);
  return `side-view ${caption} ${only("fly") ? "flying" : only("swim") ? "swimming" : "walking"}`;
}
const OBJ_LINE_RE = /^obj\s+([a-z0-9_]+)\s*:\s*(.*?)((?:\s+x\d+)?(?:\s+\[[a-z0-9]+\])?(?:\s+~[a-z_]+)?)\s*$/;
export function prepareV5(parsed, opts = {}) {
  const vocab = opts.vocab || null, sideView = opts.sideView !== false;
  const cast = new Map();         // id -> { caption (first scene's), shown, anim, scenes:[i], motions:Set }
  const scenes = [];
  // pass 1: repair each scene, collect captions and what every id does across the story
  for (const sc of parsed.scenes) {
    // repairSceneGraph sees only this scene's v4 + surround lines (beat / scene lines were split off by parseV5): run on the whole v5 text
    // it would drop every beat line
    const rep = repairSceneGraph(sc.graphText, { vocab, spec: "v4" });
    const dd = dedupeSurround(rep.text);
    rep.text = dd.text;
    const g = parseSceneGraph(rep.text);
    const idFix = new Map();
    for (const r of rep.repairs) { const m = /^obj id '([^']+)' -> '([^']+)'$/.exec(r.msg); if (m) idFix.set(m[1], m[2]); }
    const ids = new Set(g.objs.map((o) => o.id));
    const notes = [...rep.repairs.filter((r) => r.code !== "lowercase").map((r) => `repair: ${r.msg}`), ...dd.notes.map((x) => `repair: ${x}`)];
    const beats = [];
    for (const b0 of sc.beats) {
      const mapIds = (list, what, bn) => list.map((id) => idFix.get(id) || id).filter((id) => { if (ids.has(id)) return true; bn.push(`${what} "${id}" was dropped by the scene repair`); return false; });
      const bn = [...b0.notes];
      const b = { ...b0, notes: bn, who: mapIds(b0.who, "who", bn), patient: mapIds(b0.patient, "patient", bn), target: mapIds(b0.target, "target", bn) };
      if (!b.who.length) { sc.dropped.push({ scene: sc.i, line: b0.src, text: b0.line, reason: "its actors were dropped by the scene repair" }); continue; }
      if (b.rel && !b.target.length) b.rel = null;
      // drive with no vehicle: board the scene's vehicle if it has one (`paddled toward the ship` after `carry stool on boat`)
      if (b.motion === "drive" && !(b.target.length && (b.rel === "on" || b.rel === "with")) && !g.rels.some((r) => b.who.includes(r.subj) && /^(in|on|ride)$/.test(r.rel))) {
        const cand = g.objs.filter((o) => VEHICLE_RE.test(o.caption) && !b.who.includes(o.id) && !b.target.includes(o.id));
        const used = new Set(beats.flatMap((x) => x.target));
        const v = cand.find((o) => used.has(o.id)) || cand[0];
        if (v) { b.vehicle = v.id; bn.push(`no vehicle given: boards "${v.id}" (${v.caption})`); }
      }
      b.i = beats.length;
      beats.push(b);
    }
    for (const o of g.objs) {
      let c = cast.get(o.id);
      if (!c) cast.set(o.id, (c = { id: o.id, caption: o.caption, anim: o.anim, scenes: [], motions: new Set() }));
      c.scenes.push(sc.i);
    }
    for (const b of beats) for (const id of b.who) cast.get(id)?.motions.add(b.motion);
    scenes.push({ i: sc.i, repaired: rep.text, g, beats, notes, dropped: sc.dropped, idFix });
  }
  for (const c of cast.values()) c.shown = sideView && c.anim === CREATURE_ANIM ? sideCaption(c.caption, c.motions) : c.caption;
  // pass 2: one caption per id in every scene (the first scene's), side-view for movers
  for (const sc of scenes) {
    const lines = sc.repaired.split("\n").map((l) => {
      const m = OBJ_LINE_RE.exec(l);
      if (!m) return l;
      const c = cast.get(m[1]);
      if (!c) return l;
      if (m[2] !== c.caption) sc.notes.push(`${m[1]}: caption "${m[2]}" kept as "${c.caption}" (same id = same character in every scene)`);
      return `obj ${m[1]}: ${c.shown}${m[3]}`;
    });
    sc.graph = lines.join("\n");
    sc.objs = parseSceneGraph(sc.graph).objs;
  }
  return { kind: parsed.kind, scenes, cast, dropped: parsed.dropped };
}

// ------------------------------------------------------------------------------------------------ layout -> timeline scene
// layout: { items (solveSceneLayout result), bands (resolveBandGeometry), par (makeParallax), worldW }
// -> { scene (for compileTimeline), env extras { water, sizes }, dynamic:Set(instance ids), fixedItems:[items drawn as props], groups }
export function v5SceneSetup(psc, layout) {
  const { items, bands, par, worldW } = layout;
  const byId = new Map(items.map((it) => [it.id, it]));
  const objs = psc.objs || [];
  // obj group id -> its instance ids (`ducks x3` -> ducks_1..3)
  const groups = new Map();
  for (const o of objs) groups.set(o.id, items.filter((it) => it.id === o.id || (o.count > 1 && new RegExp(`^${o.id}_\\d+_*$`).test(it.id))).map((it) => it.id));
  const expand = (ids) => [...new Set(ids.flatMap((id) => groups.get(id) || []))];
  const animOf = new Map(objs.map((o) => [o.id, o.anim]));
  const groupOf = (iid) => { for (const [g, l] of groups) if (l.includes(iid)) return g; return iid; };
  // dynamic: anything a beat moves (who, patients, the vehicle of a drive) and whatever rides on them
  const dyn = new Set();
  for (const b of psc.beats) {
    for (const id of expand(b.who)) dyn.add(id);
    for (const id of expand(b.patient)) dyn.add(id);
    if (b.motion === "drive" && (b.rel === "on" || b.rel === "with")) for (const id of expand(b.target)) dyn.add(id);
    if (b.vehicle) for (const id of expand([b.vehicle])) dyn.add(id);
  }
  // a driver sitting in / on something in the layout (`rel mo in boat`) drives that thing
  for (const b of psc.beats) if (b.motion === "drive") for (const id of expand(b.who)) { const it = byId.get(id); if (it && it.isChild && it.parent) dyn.add(it.parent.id); }
  const rootOf = (it) => { let c = it; for (let k = 0; k < 8 && c.isChild && c.parent; k++) c = c.parent; return c; };
  let grew = true;
  while (grew) { grew = false; for (const it of items) if (it.isChild && it.parent && dyn.has(it.parent.id) && !dyn.has(it.id)) { dyn.add(it.id); grew = true; } }
  const gb = bands.find((b) => b.id === "ground" && !b.isOverlay) || bands.find((b) => b.id === "floor" && !b.isOverlay) || [...bands].reverse().find((b) => !b.isOverlay);
  const wb = bands.find((b) => b.id === "water" && !b.isOverlay) || null;
  const yLoRow = gb ? gb.yTopPx + 0.22 * (gb.yEndPx - gb.yTopPx) : 90;
  const lowerOK = (it) => par.isLower(it.band);
  const cast = [], setupCast = {}, sizes = {};
  const centre = worldW / 2;
  const firstBeat = (iid, pred = () => true) => psc.beats.find((b) => expand(b.who).includes(iid) && pred(b));
  for (const it of items) {
    const root = rootOf(it);
    let X, y, alt = 0;
    if (lowerOK(root)) {
      X = ((it.xBox + it.trimW / 2) / root.layerW) * worldW;
      y = root.yFoot;
      alt = it === root ? 0 : Math.max(0, root.yFoot - (it.yBox + it.trimH));
    } else {          // sky / far / wall objects: put on the ground plane at the back, lifted so they show where the layout put them
      X = ((it.xBox + it.trimW / 2) / root.layerW) * worldW;
      y = yLoRow;
      alt = Math.max(0, yLoRow - (it.yBox + it.trimH));
    }
    const g = groupOf(it.id);
    const rigid = (animOf.get(g) || "none") !== CREATURE_ANIM;
    const fb = firstBeat(it.id);
    const s = { X, y, alt, rigid, fixed: !dyn.has(it.id), topK: rigid ? 0.9 : 0.8 };
    if (it.isChild && it.parent) { if (dyn.has(it.parent.id)) s.attachTo = it.parent.id; else if (alt > 0 && it.rel !== "hang") s.supportBy = it.parent.id; }
    if (fb && fb.motion === "enter") s.off = true;
    if (fb && fb.motion === "appear") s.hidden = true;
    // face: toward the first thing it deals with, else toward the middle of the world
    const tgId = fb ? expand([...(fb.patient || []), ...(fb.target || [])])[0] : null;
    const tgIt = tgId ? byId.get(tgId) : null;
    const tx = tgIt ? ((tgIt.xBox + tgIt.trimW / 2) / rootOf(tgIt).layerW) * worldW : centre;
    s.face = (Math.sign(tx - X) || 1) > 0 ? "right" : "left";
    setupCast[it.id] = s;
    sizes[it.id] = { w: it.trimW, h: it.trimH, scale: it.scale || 2 };
    cast.push({ id: it.id, species: it.prompt, caption: it.prompt, pose: "stand" });
  }
  // children are listed after their parents (attachments resolve in order)
  const beats = psc.beats.map((b, i) => ({
    i, src: b.i, who: expand(b.who), do: b.motion, motion: b.motion, rel: b.rel, target: expand(b.target), patient: expand(b.patient),
    vehicle: b.vehicle ? expand([b.vehicle])[0] || null : null, verb: b.verb, text: b.text || "", sync: b.sync ? "with" : null, s: Number.isFinite(b.s) ? b.s : null, for: null, dist: null, stop: null, depth: null, dir: 0, gait: null
  })).filter((b) => b.who.length);
  const scene = { place: null, time: "day", caption: null, cast, beats, lines: [], setup: { cast: setupCast } };
  const water = wb ? { yTop: wb.yTopPx, yEnd: wb.yEndPx - 1 } : null;
  return { scene, water, sizes, dynamic: dyn, fixedItems: items.filter((it) => !dyn.has(it.id)), groups, ground: gb, waterBand: wb };
}

// compiled spec (compileScene(psc.graph).spec) -> layout + timeline input. settings: the page's layout settings (worldW is chosen here:
// 2 views, 2.5 for a crowded scene); variant: sprite model variant for the sprite resolver.
export function layoutV5(psc, spec, settings = {}, variant = "l-p1") {
  const worldW = Math.round(VIEW_W * (settings.worldMult || 2));
  const bands = resolveBandGeometry(spec.bands);
  const items = seatFarObjects(solveSceneLayout(spec, bands, { sMin: 0.65, sMax: 1.25, maxClamp: 3, integerClamp: true, hierarchyScaleCoupling: true, smartAlphaContact: true, repulsion: true, ...settings, worldW }, variant));
  const par = makeParallax(bands, worldW);
  const setup = v5SceneSetup(psc, { items, bands, par, worldW });
  const gb = setup.ground;
  const env = { worldW, par, ground: { yTop: gb.yTopPx, yEnd: gb.yEndPx }, sizes: setup.sizes, water: setup.water };
  return { bands, items, par, worldW, setup, env };
}

// ------------------------------------------------------------------------------------------------ report
// what each motion becomes on screen when something it needs is missing (flags in the panel)
function playNotes(b, psc) {
  const fl = [];
  const has = (l) => l && l.length;
  if (b.motion === "other") fl.push({ kind: "other", msg: `"${b.verb}": no primitive (other), played as idle` });
  if (b.fallback && b.fallback.to !== "other") fl.push({ kind: "fallback", msg: `motion "${b.fallback.from}" played as ${b.fallback.to}` });
  if (b.motion === "drive" && !b.vehicle && !(has(b.target) && (b.rel === "on" || b.rel === "with")) && !(psc.g && psc.g.rels.some((r) => b.who.includes(r.subj) && (r.rel === "in" || r.rel === "on" || r.rel === "ride")))) fl.push({ kind: "info", msg: "no vehicle given: glides" });
  if (b.motion === "climb" && !has(b.target)) fl.push({ kind: "info", msg: "no target: climbs the nearest thing" });
  if (b.motion === "hide" && !has(b.target)) fl.push({ kind: "info", msg: "no cover given: hides behind the nearest thing or fades" });
  if ((b.motion === "give" || b.motion === "throw" || b.motion === "push" || b.motion === "pull" || b.motion === "eat" || b.motion === "carry") && !has(b.patient) && !has(b.target)) fl.push({ kind: "info", msg: `${b.motion} with nothing to handle: a gesture only` });
  if (b.motion === "swim" && psc.g && !psc.g.layers.some((l) => l.role === "water")) fl.push({ kind: "info", msg: "no water layer: low wavy glide" });
  for (const n of b.notes || []) fl.push({ kind: /dropped|not an obj|past the last/.test(n) ? "miss" : "info", msg: n });
  return fl;
}
// story = { sentences, prepared (prepareV5 result) }; timelines (optional) = per scene compileTimeline results (beats that never start are flagged)
export function explainV5(story, timelines = []) {
  const P = story.prepared, sents = story.sentences || [];
  const scenes = P.scenes.map((sc, k) => {
    const tl = timelines[k];
    const beats = sc.beats.map((b, j) => {
      const flags = playNotes(b, sc);
      const tb = tl && tl.beats.find((x) => x.src === b.i);
      if (tl && (!tb || tb.start == null)) flags.push({ kind: "dropped", msg: "never plays (the scene hit its time limit)" });
      return { scene: k, s: b.s, who: b.who, verb: b.verb, motion: b.motion, rel: b.rel, target: b.target, patient: b.patient, text: b.text, sync: b.sync, flags };
    });
    return { i: k, setting: sc.g.setting || "none", time: sc.g.time, weather: sc.g.weather, objs: sc.objs.map((o) => ({ id: o.id, caption: o.caption, count: o.count, anim: o.anim })),
      surround: sc.g.surround, notes: sc.notes, dropped: sc.dropped, beats };
  });
  const lines = [];
  const all = scenes.flatMap((sc) => sc.beats);
  for (let s = 0; s < sents.length; s++) lines.push({ s, sentence: sents[s], beats: all.filter((b) => b.s === s) });
  const loose = all.filter((b) => !(b.s >= 0 && b.s < sents.length));
  if (loose.length) lines.push({ s: null, sentence: "", beats: loose });
  const flagged = all.flatMap((b) => b.flags);
  const totals = { sentences: sents.length, scenes: scenes.length, beats: all.length, other: all.filter((b) => b.motion === "other").length,
    silent: lines.filter((l) => l.s != null && !l.beats.length).length, droppedLines: P.dropped.length + scenes.reduce((a, sc) => a + sc.dropped.filter((d) => !P.dropped.includes(d)).length, 0),
    flags: flagged.filter((f) => f.kind !== "info").length };
  return { totals, scenes, lines, dropped: [...P.dropped, ...scenes.flatMap((sc) => sc.dropped.filter((d) => !P.dropped.includes(d)))],
    cast: [...P.cast.values()].map((c) => ({ id: c.id, caption: c.caption, shown: c.shown, scenes: c.scenes })) };
}
