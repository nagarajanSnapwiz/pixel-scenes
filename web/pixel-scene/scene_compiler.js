// scene_compiler.js — deterministic compiler: planner scene-graph text  ->  pixel-scene renderer spec.
//
// ES module, zero dependencies, runs in the browser and in Node.
//
//   parseSceneGraph(text)            -> { setting, time, weather, none, layers, objs[{id,caption,count,size|null}], rels, errors }   (never throws)
//   compileScene(graph, {seed,...})  -> Promise<{ spec:{bands,objects}, notes, relations, meta }>       (never throws)
//   compileSceneText(text, opts)     -> parse + compile
//   repairSceneGraph(text, {vocab})  -> { text, repairs:[{code,msg}] }   automatic repair of planner output (see section 1b);
//                                       compileScene(string, {repair:true, vocab}) runs it first and lists the repairs as notes
//
// Input format: experiments/scene_graph/SPEC.md (v2).  Output: the spec shape used by
// universal_n_band_pixel_scene_compositor.html (bands[{id,y_end,prim,colors,sink,reflect}],
// objects[{id,prompt,band,x,d,size,seed}] or [{id,prompt,parent,rel,size,seed}]).
//
// ---------------------------------------------------------------------------------------------
// DESIGN DECISIONS (all rules are generic: no per-noun, per-setting or synonym tables)
// ---------------------------------------------------------------------------------------------
// Parsing    Tolerant and line based. Bad lines (unknown keyword/role/relation, undeclared ids, duplicate
//            ids, malformed counts) are skipped and listed in graph.errors; they are also surfaced as
//            warnings by compileScene. Ids are lower-cased. A `rel` line is "rel <id> <relation...> <id|role>".
//
// Bands      Layer roles map to primitives: sky->gradient, far->silhouette (overlay on the horizon),
//            water->ripples (sink 2, reflect 2), ground->speckle (sink 1), wall->gradient,
//            floor->perspective_grid (reflect 1). Stack back-to-front: top region {sky, wall}, far overlay,
//            then lower region {water, ground, floor}. The horizon y_end is 4.4 outdoors / 6.2 indoors
//            (a little higher when several lower bands share the rest). Rain/storm make ground wet (reflect 1).
//            Missing backdrop is inferred from the roles that are present or that objects need through
//            layer relations (rel x on floor => floor exists): no top region -> sky (outdoors) or wall
//            (indoors); no lower region -> ground (outdoors) or floor (indoors). "Indoor" means more
//            wall/floor than sky/far/water/ground roles are present. With no role evidence at all the scene
//            is outdoor unless the optional opts.settingIsIndoor(settingWords) hook says otherwise; the
//            `setting` text is otherwise only a weak colour hint: inferred ground/wall/floor layers use
//            "<setting> <role>" as their colour caption.
//
// Colours    Pluggable async hook getLayerColors(words, role, time, weather) -> [hexA, hexB] | {colors, tinted}.
//            The hook returns UNTINTED base colours; the compiler orders them for the primitive (darker first
//            for gradient/silhouette/ripples, dominant first for speckle/grid), guarantees a minimum contrast
//            and applies a generic time/weather tint (night darkens+blues, dusk/dawn warm, fog desaturates
//            and greys, rain/storm desaturate+darken, snow whitens). makeSpriteLayerColors(engine) builds the
//            default hook: it diffuses a 16x16 sprite of the layer words with the page's mini-pixel-art
//            pipeline and returns its 2 dominant opaque colours (near-black outline colours are skipped).
//            fallbackLayerColors (pure JS, used when no model is loaded or the hook fails) starts from a
//            neutral per-ROLE palette and bends it with generic colour-name / dark / light words in the
//            layer text, plus a tiny hash-seeded jitter.
//
// Horizon    The `far` band (silhouette primitive) takes its outline from the same layer sprite that gave the
//            colours: the hook may return {colors, sprite:rgba}. extractTopProfile() keeps the biggest opaque
//            blobs (tiny stray specks and 1-pixel columns are dropped), and records per column of the trimmed
//            sprite the first opaque row as a height 0..1. buildHorizonHeightfield() tiles that profile over the
//            canvas width with seeded variation (stretch 1.5-4x, amplitude 0.6-1, random mirror, overlapping
//            tiles joined by max). Neighbour columns that differ by <=2 sprite rows are interpolated (smooth
//            profiles stay smooth), larger jumps stay hard steps (flat-topped blocks stay blocky). The band gets
//            `shape:{mode:'sprite',profile,rows,palette,seed}` (palette = the sprite's dominant colours, used by
//            the renderer for fill texture). No sprite model, a failed hook or a degenerate profile (fewer than 3
//            columns, completely flat) -> no `shape`, the renderer draws its noise ridge; a note says which.
//            Fully generic: the outline comes from pixels, there are no word lists.
// Objects    xN expands to N instances (id_1..id_N), each with its own seed so sprites differ.
//            Relations: on/hang(obj) -> parent/rel; in(obj) -> parent with centred "inside" contact (rx,ry,px,py);
//            hold(A,B) -> B is a child of A at a hand-height side anchor; ride(A,B) -> A is a child of B (on).
//            A child that is already attached elsewhere keeps its first parent; later attachments become
//            proximity constraints. Several children on one parent are spread across the parent's support span by
//            the renderer's solver (it knows the real sprite widths); the optional child field `rxo` (x offset of
//            the contact point, 0..10 units like rx) remains a manual override. `in`/`hold` children get explicit
//            rx/ry/px/py anchors.
//            Layer relations pick the band: on/in -> that band, near -> that band (or the standing band if
//            the target is water/sky/far), above -> the top band (same band, small d, if already on top),
//            under -> next band below (same band, large d, if already last). Objects with no stated band
//            inherit it from a partner via near/next_to/left_of/right_of/behind/in_front_of/under, and
//            otherwise stand on ground/floor (else the last band). A child's layer relation is satisfied via
//            its root ancestor.
//            Solver (deterministic, seeded): roots of each band are laid out centre-out by importance (listing
//            order), crowds in 1..n staggered rows; then a relaxation loop applies left_of/right_of ordering,
//            near/next_to attraction, behind/in_front_of depth ordering (d, with a partial-overlap x pull),
//            under/above alignment, while a separation pass removes unexplained overlap of estimated sprite
//            boxes (pairs related by behind/in_front_of/under/above/on/in/hold/hang/ride may overlap).
//            Leftovers are fixed by depth shifts, then by shrinking a compiler-chosen size by one (planner-given
//            size classes are never changed); anything still overlapping is reported as a "crowded" warning.
//            Contradictions (left/right, behind/in_front, above/under cycles, attachment cycles) drop the
//            later relation with a warning. Every relation ends up with a status in `relations`:
//            satisfied | dropped | unsatisfied (always accompanied by a warning note).
//            Group semantics for xN: ordering/proximity relations compare group centroids.
// Sizes      SPEC v3: every obj line ends with a size class [tiny|small|medium|large|huge] = size 1..5, passed
//            straight through to the spec (the renderer's connected-hierarchy solver uses the gaps between
//            parent and child sizes). A missing/unknown size (v2 lines) falls back, with one note, to a generic
//            rule: base 2; +1 if it supports children or the scene has <=2 root objects; count>=4 -> -1;
//            children are parent-2 (hold: parent-1), at least 1. opts.sizeHint(caption) -> 1..5 may override that
//            fallback for roots.
// Output     Parents are emitted before children. Seeds derive from opts.seed + id + caption. y/x estimates use
//            the renderer defaults (sMin .65, sMax 1.25, integer clamp 3, ~13px sprites).
// Limits     Sprite widths are estimated at compile time, so overlap guarantees are approximate; the
//            renderer's own repulsion pass still runs afterwards.

import { SHAPES, horizonTopRows } from './scene_horizon.js';
import { gradeLayerColors, gradePalette, harmonizeBands } from './scene_aesthetics.js';
import { isSurroundLine, parseSurroundLine, formatSurroundLines, resolveSurround, isEnclosed } from './scene_surround.js';
export { SHAPES };

export const ROLES = ['sky', 'far', 'water', 'ground', 'wall', 'floor'];
// every relation the parser ACCEPTS (v4 set + the v3 spellings right_of / in_front_of, which are canonicalised by swapping)
export const RELATIONS = ['on', 'in', 'hang', 'under', 'above', 'next_to', 'left_of', 'right_of', 'behind', 'in_front_of', 'near', 'hold', 'ride', 'faces'];
export const RELATIONS_V4 = ['on', 'in', 'hang', 'under', 'above', 'next_to', 'left_of', 'behind', 'near', 'hold', 'ride', 'faces'];
export const ANIMS = ['none', 'breathe', 'sway', 'bob', 'flicker', 'patrol'];
const CANON_SWAP = { right_of: 'left_of', in_front_of: 'behind' };
const LAYER_RELS = new Set(['on', 'in', 'above', 'under', 'near']);
const TIMES = new Set(['day', 'night', 'dawn', 'dusk']);
const WEATHERS = new Set(['clear', 'rain', 'snow', 'fog', 'storm']);
const MAX_OBJ_LINES = 12;

export const CANVAS_W = 192;
export const CANVAS_H = 128;
const UNIT_PX = CANVAS_W / 10;
const SPRITE_PX = 13;
const BASE_SCALE = { 1: 1.0, 2: 1.45, 3: 2.0, 4: 2.75, 5: 3.3 };
export const SIZE_CLASSES = { tiny: 1, small: 2, medium: 3, large: 4, huge: 5 };

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const round1 = (v) => Math.round(v * 10) / 10;

function hashString(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}
function mulberry32(seed) {
  let a = (seed >>> 0) || 1;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// =============================================================================================
// 1. PARSER
// =============================================================================================
export function parseSceneGraph(text) {
  const g = { setting: '', time: 'day', weather: 'clear', none: false, layers: [], objs: [], rels: [], errors: [], surround: [] };
  const err = (n, line, reason) => g.errors.push({ line: n, text: line, reason });
  let raw = '';
  try { raw = String(text ?? ''); } catch { raw = ''; }
  const lines = raw.replace(/\r/g, '').split('\n');
  const relationSet = new Set(RELATIONS);
  const objIds = new Set();
  const seenRoles = new Set();

  lines.forEach((orig, idx) => {
    const n = idx + 1;
    let line = orig.replace(/#.*$/, '').trim();
    if (!line || /^```/.test(line)) return;
    try {
      if (/^none$/i.test(line)) { g.none = true; return; }
      if (/^(setting|time|weather)\s*:/i.test(line) || (line.includes('|') && /\b(setting|time|weather)\s*:/i.test(line))) {
        for (const part of line.split('|')) {
          const m = /^\s*(setting|time|weather)\s*:\s*(.*?)\s*$/i.exec(part);
          if (!m) { if (part.trim()) err(n, orig, `unrecognised header field "${part.trim()}"`); continue; }
          const key = m[1].toLowerCase();
          const val = m[2].toLowerCase().replace(/\s+/g, ' ');
          if (key === 'setting') g.setting = val === 'none' ? '' : val;
          else if (key === 'time') { if (TIMES.has(val)) g.time = val; else if (val !== 'none') err(n, orig, `unknown time "${val}"`); }
          else if (key === 'weather') { if (WEATHERS.has(val)) g.weather = val; else if (val !== 'none') err(n, orig, `unknown weather "${val}"`); }
        }
        return;
      }
      // optional `surround <role>: <caption>[, <caption>]{0,2}` (scene_surround.js); malformed / unknown-role / repeated-role lines are
      // dropped silently (the surround is optional decoration, never an error)
      if (isSurroundLine(line)) {
        const sl = parseSurroundLine(line);
        if (sl && !g.surround.some((x) => x.role === sl.role)) g.surround.push(sl);
        return;
      }
      let m;
      if ((m = /^layer\s+([A-Za-z_]+)\s*:?\s*(.*)$/i.exec(line))) {
        const role = m[1].toLowerCase();
        if (!ROLES.includes(role)) return err(n, orig, `unknown layer role "${role}"`);
        if (seenRoles.has(role)) return err(n, orig, `duplicate layer role "${role}"`);
        seenRoles.add(role);
        let rest = m[2].toLowerCase(), shape = null;
        const shm = /\s*~\s*([a-z_]+)\s*$/.exec(rest);              // v4: trailing "~shape" (far only)
        if (shm) {
          rest = rest.slice(0, shm.index);
          if (role !== 'far') err(n, orig, `~shape is only valid on the far layer; ignored on "${role}"`);
          else if (SHAPES.includes(shm[1])) shape = shm[1];
          else err(n, orig, `unknown shape "${shm[1]}"; using the fallback`);
        }
        const words = rest.replace(/\s+x\d+\s*$/, '').replace(/[^a-z0-9' -]+/g, ' ').replace(/\s+/g, ' ').trim() || role;
        g.layers.push({ role, words, shape });
        return;
      }
      if ((m = /^obj\s+([A-Za-z0-9_]+)\s*:\s*(.+)$/i.exec(line))) {
        const id = m[1].toLowerCase();
        let caption = m[2].trim();
        let count = 1;
        let size = null;
        let anim = null, animSeen = false;
        // trailing "~anim" (v4), "[size]" and "xN" tokens, in either order (v4: "... x2 [tiny] ~breathe"; v3: "... x2 [tiny]"; v2 lines have neither/only xN)
        for (let k = 0; k < 3; k++) {
          const am = /\s*~\s*([A-Za-z_]+)\s*$/.exec(caption);
          if (am && !animSeen) {
            const w = am[1].toLowerCase();
            animSeen = true;
            if (ANIMS.includes(w)) anim = w; else err(n, orig, `unknown anim "${w}"; using the fallback`);
            caption = caption.slice(0, am.index).trim();
            continue;
          }
          const sm = /\s*\[\s*([A-Za-z0-9]+)\s*\]\s*$/.exec(caption);
          if (sm && size === null) {
            const w = sm[1].toLowerCase();
            if (SIZE_CLASSES[w]) size = SIZE_CLASSES[w];
            else if (/^[1-5]$/.test(w)) size = parseInt(w, 10);
            else err(n, orig, `unknown size class "${w}"; using the fallback`);
            caption = caption.slice(0, sm.index).trim();
            continue;
          }
          const cm = /\s+x\s*(\d+)\s*$/i.exec(caption);
          if (cm && count === 1) {
            count = parseInt(cm[1], 10);
            caption = caption.slice(0, cm.index).trim();
            if (count < 1) { err(n, orig, `bad count x${cm[1]}; using 1`); count = 1; }
            if (count > 9) { err(n, orig, `count x${cm[1]} clamped to 9`); count = 9; }
            continue;
          }
          break;
        }
        caption = caption.replace(/\s+/g, ' ');
        if (!caption) return err(n, orig, 'empty caption');
        if (objIds.has(id)) return err(n, orig, `duplicate object id "${id}"`);
        if (g.objs.length >= MAX_OBJ_LINES) return err(n, orig, `more than ${MAX_OBJ_LINES} obj lines; ignored`);
        objIds.add(id);
        g.objs.push({ id, caption, count, size, anim });
        return;
      }
      if (/^rel\b/i.test(line)) {
        const t = line.split(/\s+/);
        if (t.length < 4) return err(n, orig, 'rel line must be "rel <id> <relation> <id|layer-role>"');
        const subj = t[1].toLowerCase();
        const target = t[t.length - 1].toLowerCase();
        const rel = t.slice(2, -1).join('_').toLowerCase().replace(/-/g, '_');
        if (!relationSet.has(rel)) return err(n, orig, `unknown relation "${rel}"`);
        g.rels.push({ subj, rel, target, line: n });
        return;
      }
      err(n, orig, 'unrecognised line');
    } catch (e) {
      err(n, orig, `parse error: ${e && e.message}`);
    }
  });

  // second pass: references must resolve
  const roleOK = (r) => ROLES.includes(r);
  g.rels = g.rels.filter((r) => {
    if (!objIds.has(r.subj)) { err(r.line, `rel ${r.subj} ${r.rel} ${r.target}`, `unknown subject "${r.subj}"`); return false; }
    if (objIds.has(r.target)) {
      if (CANON_SWAP[r.rel]) { const t = r.subj; r.from = r.rel; r.rel = CANON_SWAP[r.rel]; r.subj = r.target; r.target = t; }   // a right_of b  ->  b left_of a
      return true;
    }
    if (roleOK(r.target)) {
      if (LAYER_RELS.has(r.rel)) return true;
      err(r.line, `rel ${r.subj} ${r.rel} ${r.target}`, `relation "${r.rel}" is not allowed with a layer target`);
      return false;
    }
    err(r.line, `rel ${r.subj} ${r.rel} ${r.target}`, `unknown target "${r.target}"`);
    return false;
  });
  return g;
}

// =============================================================================================
// 1a. v4 FALLBACK PRIORS  (animation + far-layer shape when the planner left them out)
// =============================================================================================
// The ONLY word lookup in the compiler is the optional table `vocab_priors.json` next to the page:
//   {"version":1,"anim":{"<word>":"<none|breathe|sway|bob|flicker|patrol>"...},"shape":{"<word>":"<jagged|rolling|blocky|spiky|flat>"...}}
// (produced offline for the closed mini-pixel-art vocabulary). Everything else is generic context logic (guide section 2, layer 3):
//   anim   head noun of the caption (modifiers after with/in/on ignored) -> table; a table `bob` only counts on a liquid band
//          (buoyant vessels on water), otherwise none; a hanging object that is rigid/unknown pendulum-sways; else none.
//   shape  far-layer words, last word first -> table; else 'rolling'.
let PRIORS = null;
export function validPriors(p) {
  if (!p || typeof p !== 'object' || p.version !== 1) return null;
  const pick = (t, allowed) => { const o = {}; if (t && typeof t === 'object') for (const [k, v] of Object.entries(t)) if (allowed.includes(v)) o[String(k).toLowerCase()] = v; return o; };
  return { version: 1, anim: pick(p.anim, ANIMS), shape: pick(p.shape, SHAPES) };
}
export function setVocabPriors(p) { PRIORS = validPriors(p); return PRIORS; }
export function getVocabPriors() { return PRIORS; }
export async function loadVocabPriors(url) {          // absent / malformed file -> null (the context rules still work)
  try {
    const r = await fetch(url, { cache: 'no-cache' });
    if (!r.ok) return setVocabPriors(null);
    return setVocabPriors(await r.json());
  } catch { return setVocabPriors(null); }
}
export const isV4Spec = (s) => /^\s*(spec\s*)?v4\b/i.test(String(s ?? ''));
const priorWords = (text) => String(text || '').toLowerCase().split(/\s+/).map((w) => w.replace(/[^a-z0-9'-]/g, '').replace(/^-+|-+$/g, '')).filter(Boolean);
export function fallbackAnim(caption, { hang = false, onWater = false, priors = PRIORS } = {}) {
  const table = priors && priors.anim;
  let a = null;
  if (table) {
    const ws = priorWords(caption);
    const head = ws.slice(0, repairHeadIndex(ws) + 1).filter((w) => !REPAIR_VIEWS.has(w)).reverse();   // head noun first, then its modifiers
    for (const w of head) if (ANIMS.includes(table[w])) { a = table[w]; break; }
  }
  if (a === 'bob' && !onWater) a = 'none';
  if (hang && (a === null || a === 'none')) a = 'sway';
  return a || 'none';
}
export function fallbackShape(words, priors = PRIORS) {
  const table = priors && priors.shape;
  if (table) for (const w of priorWords(words).reverse()) if (SHAPES.includes(table[w])) return table[w];
  return 'rolling';
}

// =============================================================================================
// 1b. REPAIR PASS  (mirror of experiments/scene_graph/repair.py -- keep in sync; shared cases: repair_cases.json)
// =============================================================================================
// repairSceneGraph(text, { vocab, defaultSize }) -> { text, repairs: [{code, msg}] }
// General rules only (closed sets of the SPEC + the mini-pixel-art vocab when opts.vocab is a Set/array is given):
//   lowercase; header defaults; closed-set time/weather; layer roles once each, layer words in vocab (last 3, empty -> role word);
//   obj lines tolerant of spacing slips ("objurn: urn"), id normalised ([a-z][a-z0-9_]{0,11}, not a relation / none / declared role / duplicate),
//   caption words lowercased, OOV dropped, <= 5 words keeping the head noun, count clamped 2..9, missing size -> default;
//   surface objs (sea, grass, wall ... as head noun) dropped (turned into a layer when that role is not declared); an obj restating an
//   enclosed setting (`setting: tunnel` + `obj tunnel: stone tunnel`) dropped likewise;
//   rels: spelling normalised ("inurn" -> "in urn"), undefined ids / unknown relation / non-layer relation with a layer target /
//   self / duplicate dropped, rels onto a dropped surface obj re-targeted to its layer; lines re-ordered; no obj left -> "none".
const REPAIR_DEFAULT_SIZE = 'small';
const REPAIR_ID_MAX = 12;
const REPAIR_VIEWS = new Set(['front-view', 'side-view', 'top-down', 'three-quarter-view']);
const REPAIR_HEAD_STOP = new Set(['with', 'in', 'on', 'of', 'and', 'wearing', 'holding', 'at', 'by', 'from', 'for']);
const REPAIR_SURFACE_ROLE = {
  sky: 'sky', sea: 'water', ocean: 'water', lake: 'water', water: 'water', river: 'water',
  grass: 'ground', field: 'ground', road: 'ground', sand: 'ground', snow: 'ground', ground: 'ground',
  floor: 'floor', wall: 'wall',
};
const REPAIR_SIZES = ['tiny', 'small', 'medium', 'large', 'huge'];
const REPAIR_REL_BY_LEN = RELATIONS.slice().sort((a, b) => b.length - a.length);
const REPAIR_ID_RE = /^[a-z][a-z0-9_]{0,11}$/;

function repairCleanWord(w) { return w.replace(/[^a-z0-9'-]/g, '').replace(/^-+|-+$/g, ''); }
function repairHeadIndex(ws) {
  const nv = [];
  ws.forEach((w, i) => { if (!REPAIR_VIEWS.has(w)) nv.push(i); });
  for (let j = 1; j < nv.length; j++) if (REPAIR_HEAD_STOP.has(ws[nv[j]])) return nv[j - 1];
  return nv.length ? nv[nv.length - 1] : ws.length - 1;
}
const repairHead = (ws) => (ws.length ? ws[repairHeadIndex(ws)] : '');
const repairSplit = (s) => s.split(/\s+/).filter(Boolean);

function repairFit(words, vocab, limit, note, ctx) {
  let ws = words.map(repairCleanWord).filter(Boolean);
  if (vocab) {
    const kept = ws.filter((w) => vocab.has(w));
    for (const w of ws) if (!vocab.has(w)) note('oov_word', `dropped out-of-vocab word '${w}' (${ctx})`);
    ws = kept;
  }
  if (ws.length > limit) {
    const h = repairHeadIndex(ws);
    let cut = h < limit ? ws.slice(0, limit) : ws.slice(h - limit + 1, h + 1);
    while (cut.length > 1 && REPAIR_HEAD_STOP.has(cut[cut.length - 1])) cut = cut.slice(0, -1);
    note('trim_caption', `trimmed ${ctx} to ${cut.length} words ('${cut.join(' ')}')`);
    ws = cut;
  }
  return ws;
}

function repairMakeId(raw, captionWords, taken, bad) {
  let s = raw.toLowerCase().replace(/[^a-z0-9_]/g, '').slice(0, REPAIR_ID_MAX);
  if (!s || !/^[a-z]/.test(s)) {
    s = repairHead(captionWords).replace(/-/g, '_').replace(/[^a-z0-9_]/g, '').slice(0, REPAIR_ID_MAX);
    if (!s || !/^[a-z]/.test(s)) s = 'obj';
  }
  const base = s;
  let n = 1;
  while (taken.has(s) || bad.has(s)) {
    const suf = String(n);
    s = base.slice(0, REPAIR_ID_MAX - suf.length) + suf;
    n++;
  }
  return s;
}

export function repairSceneGraph(text, opts = {}) {
  let vocab = opts.vocab || null;
  if (vocab && !(vocab instanceof Set)) vocab = new Set(Array.isArray(vocab) ? vocab : Object.keys(vocab));
  const defaultSize = opts.defaultSize || REPAIR_DEFAULT_SIZE;
  const repairs = [];
  const note = (code, msg) => repairs.push({ code, msg });
  let raw = '';
  try { raw = String(text ?? ''); } catch { raw = ''; }
  raw = raw.replace(/\r/g, '');

  const lines = [];
  for (const l of raw.split('\n')) {
    let t = l.trim();
    if (!t || t.startsWith('```')) continue;
    if (t !== t.toLowerCase()) { note('lowercase', `lowercased '${t.slice(0, 40)}'`); t = t.toLowerCase(); }
    lines.push(t);
  }

  let setting = null, time = null, weather = null, headerSeen = false, sawNone = false;
  const layersRaw = [], objsRaw = [], relsRaw = [], orderSeen = [], surroundRaw = [];
  for (const t of lines) {
    if (t === 'none') { sawNone = true; continue; }
    if (/^(setting|time|weather)\s*:/.test(t) || (t.includes('|') && /\b(setting|time|weather)\s*:/.test(t))) {
      headerSeen = true;
      for (const part of t.split('|')) {
        const m = /^\s*(setting|time|weather)\s*:\s*(.*?)\s*$/.exec(part);
        if (!m) { if (part.trim()) note('drop_line', `dropped unrecognised header field '${part.trim()}'`); continue; }
        const k = m[1], v = m[2].replace(/\s+/g, ' ');
        if (k === 'setting' && setting === null) setting = v;
        else if (k === 'time' && time === null) time = v;
        else if (k === 'weather' && weather === null) weather = v;
      }
      continue;
    }
    let m = /^layer\s*([a-z_-]+)\s*:\s*(.*)$/.exec(t) || /^layer\s+([a-z_-]+)\s+(.*)$/.exec(t);
    if (m) { layersRaw.push([m[1], m[2]]); orderSeen.push(0); continue; }
    m = /^obj\s*([^\s:]*)\s*:\s*(.*)$/.exec(t);
    if (m) { objsRaw.push([m[1], m[2]]); orderSeen.push(1); continue; }
    if (/^rel\b/.test(t)) { relsRaw.push(repairSplit(t).slice(1)); orderSeen.push(2); continue; }
    if (isSurroundLine(t)) {   // optional surround line: captions vocab-repaired, <= 3 of <= 4 words; malformed / unknown role / repeated role dropped
      const sl = parseSurroundLine(t, vocab);
      if (!sl) note('drop_line', `dropped malformed surround line '${t.slice(0, 40)}'`);
      else if (surroundRaw.some((x) => x.role === sl.role)) note('drop_line', `dropped repeated surround ${sl.role} line`);
      else surroundRaw.push(sl);
      continue;
    }
    note('drop_line', `dropped unrecognised line '${t.slice(0, 40)}'`);
  }
  const v4 = opts.spec != null ? isV4Spec(opts.spec) : lines.some((t) => /~[a-z]/.test(t) || /^rel\s+\S+\s+faces\s/.test(t));
  const priors = opts.priors !== undefined ? opts.priors : PRIORS;
  if (sawNone && !headerSeen && !orderSeen.length) return { text: 'none', repairs };
  if (orderSeen.some((v, i) => i > 0 && v < orderSeen[i - 1])) note('reorder', 're-ordered lines (header, layers, objs, rels)');

  // ---- header
  if (!headerSeen) note('header_default', 'added default header line');
  const sw = repairSplit(setting === null ? 'none' : setting).map((w) => w.replace(/[^a-z'-]/g, '')).filter(Boolean);
  if (sw.length > 3) { note('setting_trim', 'trimmed setting to 3 words'); sw.length = 3; }
  const settingText = sw.length ? sw.join(' ') : 'none';
  if (!TIMES.has(time)) { if (time !== null) note('time_default', `time '${time}' -> day`); time = 'day'; }
  if (!WEATHERS.has(weather)) { if (weather !== null) note('weather_default', `weather '${weather}' -> clear`); weather = 'clear'; }

  // ---- layers
  let outLayers = [];
  for (let [role, rest] of layersRaw) {
    role = role.replace(/-/g, '_');
    if (!ROLES.includes(role)) { note('layer_role', `dropped layer with unknown role '${role}'`); continue; }
    if (outLayers.some(([r]) => r === role)) { note('layer_dup', `dropped duplicate layer '${role}'`); continue; }
    let shapeTok = null;
    const toks = repairSplit(rest).filter((x) => { if (x.startsWith('~')) { shapeTok = x.slice(1) || shapeTok; return false; } return !/^(\[.*\]|x\d+)$/.test(x); });
    let ws = repairFit(toks, vocab, 3, note, `layer ${role}`);
    if (!ws.length) {
      if (!vocab || vocab.has(role)) { ws = [role]; note('layer_words', `layer ${role} had no usable words; using '${role}'`); }
      else { note('layer_role', `dropped layer '${role}' (no usable words)`); continue; }
    }
    outLayers.push([role, ws, shapeTok]);
  }
  const declared = new Set(outLayers.map(([r]) => r));

  // ---- objs
  let objs = [];
  for (const [oidRaw, rest] of objsRaw) {
    const toks = repairSplit(rest);
    let size = null, count = null, anim = null, animSeen = false;
    for (let k = 0; k < 3; k++) {
      if (toks.length && toks[toks.length - 1].startsWith('~') && !animSeen) { anim = toks.pop().slice(1); animSeen = true; continue; }
      if (toks.length && /^\[.*\]$/.test(toks[toks.length - 1]) && size === null) { const s = toks.pop(); size = s.slice(1, -1).trim(); continue; }
      if (toks.length && /^x\d+$/.test(toks[toks.length - 1]) && count === null) { count = parseInt(toks.pop().slice(1), 10); continue; }
      break;
    }
    const words = repairFit(toks, vocab, 5, note, `obj ${oidRaw || '?'}`);
    if (!words.length) { note('drop_obj', `dropped obj '${oidRaw}' (no in-vocab caption words)`); continue; }
    if (count !== null) {
      const c2 = Math.min(Math.max(count, 0), 9);
      if (c2 !== count) note('count_fix', `count x${count} -> ${c2 >= 2 ? 'x' + c2 : 'none'} on obj ${oidRaw}`);
      count = c2 >= 2 ? c2 : null;
    }
    if (size === null) { note('size_default', `obj ${oidRaw} had no size; using [${defaultSize}]`); size = defaultSize; }
    else if (!REPAIR_SIZES.includes(size)) { note('size_default', `obj ${oidRaw} had size [${size}]; using [${defaultSize}]`); size = defaultSize; }
    objs.push({ orig: oidRaw, words, count, size, anim, animSeen });
  }

  // surfaces -> layers / dropped
  const surfaceRole = (o) => REPAIR_SURFACE_ROLE[repairHead(o.words)];
  const surf = objs.filter((o) => surfaceRole(o));
  let keepOne = null;
  if (surf.length && surf.length === objs.length) {
    keepOne = surf[0];
    const r = surfaceRole(keepOne);
    if (declared.has(r)) {
      outLayers = outLayers.filter(([a]) => a !== r);
      declared.delete(r);
      note('layer_dup', `removed layer '${r}' (backdrop-only scene keeps it as the single obj)`);
    }
  }
  const droppedSurface = new Map();
  const newObjs = [];
  for (const o of objs) {
    const r = surfaceRole(o);
    if (r && o !== keepOne) {
      droppedSurface.set(o.orig, r);
      if (!declared.has(r)) {
        outLayers.push([r, o.words.slice(-3)]);
        declared.add(r);
        note('surface_to_layer', `obj '${o.orig}' (${o.words.join(' ')}) is a surface; turned into layer ${r}`);
      } else {
        note('drop_surface_obj', `dropped obj '${o.orig}' (${o.words.join(' ')}): surface already a layer (${r})`);
      }
      continue;
    }
    newObjs.push(o);
  }
  objs = newObjs;
  // an obj restating an ENCLOSED setting (`setting: tunnel` + `obj tunnel: stone tunnel [large]`) is the place itself, which the
  // wall / floor / ceiling already draw: as a prop it becomes one giant sprite in the middle of the floor and `rel man on tunnel`
  // lifts the man onto it. Dropped like a surface obj (rels re-targeted to the standing layer). Narrow on purpose: id or caption head
  // noun equal to the setting's head noun, and only when the scene is drawn as the inside of that place (scene_surround.isEnclosed,
  // or wall / floor layers outnumbering outdoor ones) -- a castle in a `castle courtyard` or a castle under a sky stays a prop.
  const sing = (w) => (w.length > 3 && w.endsWith('s') && !w.endsWith('ss') ? w.slice(0, -1) : w);
  const setHead = sw.length ? sing(repairHead(sw)) : '';
  const indoorRoles = ['wall', 'floor'].filter((r) => declared.has(r)).length, outdoorRoles = ['sky', 'far', 'water', 'ground'].filter((r) => declared.has(r)).length;
  if (setHead && setHead !== 'none' && (indoorRoles > outdoorRoles || isEnclosed(settingText, outLayers.map(([role, w]) => ({ role, words: w.join(' ') }))))) {
    const stand = ['floor', 'ground', 'water'].find((r) => declared.has(r)) || null;
    const isPlace = (o) => sing(o.orig) === setHead || sing(repairHead(o.words)) === setHead;
    const rest = objs.filter((o) => !isPlace(o));
    if (rest.length < objs.length && (rest.length || v4)) {   // v3 has no layers-only scenes: a lone restatement stays rather than 'none'
      for (const o of objs) if (isPlace(o)) { droppedSurface.set(o.orig, stand); note('drop_setting_obj', `dropped obj '${o.orig}' (${o.words.join(' ')}): restates the enclosed setting '${settingText}'`); }
      objs = rest;
    }
  }
  if (objs.length > 8) {
    for (const o of objs.slice(8)) note('max_objs', `dropped obj '${o.orig}' (more than 8)`);
    objs = objs.slice(0, 8);
  }
  if (!objs.length && !(v4 && outLayers.length)) { note('to_none', "no drawable obj left; output 'none'"); return { text: 'none', repairs }; }   // v4: layers-only (landscape) scenes are valid

  // ids
  const taken = new Set();
  const bad = new Set([...RELATIONS, 'none', ...declared]);
  const idmap = new Map();
  for (const o of objs) {
    const nw = (!REPAIR_ID_RE.test(o.orig) || taken.has(o.orig) || bad.has(o.orig)) ? repairMakeId(o.orig, o.words, taken, bad) : o.orig;
    if (nw !== o.orig) note('id_fix', `obj id '${o.orig}' -> '${nw}'`);
    o.id = nw;
    taken.add(nw);
    if (!idmap.has(o.orig)) idmap.set(o.orig, nw);
  }

  if (v4 && !declared.has('far') && relsRaw.some((t) => t.length >= 3 && t[t.length - 1] === 'far' && LAYER_RELS.has(t.slice(1, -1).join('_')))) {
    const w = ['hill'].filter((x) => !vocab || vocab.has(x));
    if (w.length) { outLayers.push(['far', w, null]); declared.add('far'); note('layer_far', "added layer far (hill) for a relation to the far layer"); }
  }

  // ---- rels
  const outRels = [], seen = new Set();
  for (let toks of relsRaw) {
    const shown = 'rel ' + toks.join(' ');
    if (toks.length === 2) {
      const [a, rb] = toks;
      let fixed = null;
      for (const r of REPAIR_REL_BY_LEN) {
        if (rb.startsWith(r) && (idmap.has(rb.slice(r.length)) || declared.has(rb.slice(r.length)))) { fixed = [a, r, rb.slice(r.length)]; break; }
      }
      if (!fixed) {
        for (const r of REPAIR_REL_BY_LEN) {
          if (a.endsWith(r) && idmap.has(a.slice(0, a.length - r.length))) { fixed = [a.slice(0, a.length - r.length), r, rb]; break; }
        }
      }
      if (fixed) { note('rel_spacing', `'${shown}' -> 'rel ${fixed.join(' ')}'`); toks = fixed; }
    }
    if (toks.length < 3) { note('rel_drop', `dropped '${shown}' (malformed)`); continue; }
    let a = toks[0];
    const b = toks[toks.length - 1];
    const r = toks.slice(1, -1).join('_').replace(/-/g, '_');
    if (!RELATIONS.includes(r)) { note('rel_drop', `dropped '${shown}' (unknown relation '${r}')`); continue; }
    if (droppedSurface.has(a) || !idmap.has(a)) { note('rel_drop', `dropped '${shown}' (subject '${a}' is not an obj)`); continue; }
    a = idmap.get(a);
    let tgt;
    if (declared.has(b)) {
      if (!LAYER_RELS.has(r)) { note('rel_drop', `dropped '${shown}' (relation '${r}' not allowed with a layer target)`); continue; }
      tgt = b;
    } else if (droppedSurface.has(b)) {
      const role = droppedSurface.get(b);
      if (declared.has(role) && LAYER_RELS.has(r)) { note('rel_retarget', `'${shown}' -> target layer '${role}'`); tgt = role; }
      else { note('rel_drop', `dropped '${shown}' (target was a dropped surface obj)`); continue; }
    } else if (idmap.has(b)) {
      tgt = idmap.get(b);
    } else { note('rel_drop', `dropped '${shown}' (undefined target '${b}')`); continue; }
    if (a === tgt) { note('rel_drop', `dropped '${shown}' (self relation)`); continue; }
    let rr = r;
    if (v4 && CANON_SWAP[rr]) {                       // canonical direction: a right_of b -> b left_of a ; a in_front_of b -> b behind a
      note('rel_canon', `'${shown}' -> 'rel ${tgt} ${CANON_SWAP[rr]} ${a}'`);
      [a, tgt, rr] = [tgt, a, CANON_SWAP[rr]];
    }
    const key = `${a}\u0000${rr}\u0000${tgt}`;
    if (seen.has(key)) { note('rel_drop', `dropped duplicate '${shown}'`); continue; }
    seen.add(key);
    outRels.push([a, rr, tgt]);
  }

  const out = [`setting: ${settingText} | time: ${time} | weather: ${weather}`];
  for (const [r, w, sh] of outLayers) {
    let tail = '';
    if (r === 'far' && v4) {
      let shape = sh;
      if (!SHAPES.includes(shape)) { shape = fallbackShape(w.join(' '), priors); note('shape_default', `layer far had ${sh ? `invalid ~${sh}` : 'no ~shape'}; using ~${shape}`); }
      tail = ` ~${shape}`;
    } else if (sh) note('shape_strip', `removed ~${sh} from layer ${r} (only the far layer takes a shape)`);
    out.push(`layer ${r}: ${w.join(' ')}${tail}`);
  }
  const hangSet = new Set(outRels.filter(([, r]) => r === 'hang').map(([a]) => a));
  const waterSet = new Set(outRels.filter(([, r, b]) => (r === 'on' || r === 'in') && b === 'water').map(([a]) => a));
  for (const o of objs) {
    let tail = '';
    if (v4) {
      let anim = o.anim;
      if (!ANIMS.includes(anim)) {
        anim = fallbackAnim(o.words.join(' '), { hang: hangSet.has(o.id), onWater: waterSet.has(o.id), priors });
        note('anim_default', `obj ${o.id} had ${o.animSeen ? `invalid ~${o.anim}` : 'no ~anim'}; using ~${anim}`);
      }
      tail = ` ~${anim}`;
    } else if (o.animSeen) note('anim_strip', `removed ~${o.anim} from obj ${o.id} (v3 mode)`);
    out.push(`obj ${o.id}: ${o.words.join(' ')}${o.count ? ' x' + o.count : ''} [${o.size}]${tail}`);
  }
  for (const [a, r, b] of outRels) out.push(`rel ${a} ${r} ${b}`);
  out.push(...formatSurroundLines(surroundRaw));   // optional surround lines: after the rels, roles in canonical order
  return { text: out.join('\n'), repairs };
}

// =============================================================================================
// 2. COLOUR HELPERS, FALLBACK PALETTES, TINTING
// =============================================================================================
const hex2rgb = (h) => {
  const s = String(h || '#888888').replace('#', '');
  const f = s.length === 3 ? s.split('').map((c) => c + c).join('') : s.padEnd(6, '8');
  return [0, 2, 4].map((i) => parseInt(f.slice(i, i + 2), 16) || 0);
};
const rgb2hex = (c) => '#' + c.map((v) => clamp(Math.round(v), 0, 255).toString(16).padStart(2, '0')).join('');
const lum = (c) => (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255;
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
const mul = (a, k) => a.map((v) => v * k);
const desat = (a, amt) => mix(a, [lum(a) * 255, lum(a) * 255, lum(a) * 255], amt);

function rgb2hsl([r, g, b]) {
  r /= 255; g /= 255; b /= 255;
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), l = (mx + mn) / 2;
  let h = 0, s = 0;
  if (mx !== mn) {
    const d = mx - mn;
    s = l > 0.5 ? d / (2 - mx - mn) : d / (mx + mn);
    if (mx === r) h = (g - b) / d + (g < b ? 6 : 0);
    else if (mx === g) h = (b - r) / d + 2;
    else h = (r - g) / d + 4;
    h *= 60;
  }
  return [h, s, l];
}
function hsl2rgb([h, s, l]) {
  h = ((h % 360) + 360) % 360;
  const c = (1 - Math.abs(2 * l - 1)) * s, x = c * (1 - Math.abs(((h / 60) % 2) - 1)), m = l - c / 2;
  let r = 0, g = 0, b = 0;
  if (h < 60) [r, g, b] = [c, x, 0]; else if (h < 120) [r, g, b] = [x, c, 0]; else if (h < 180) [r, g, b] = [0, c, x];
  else if (h < 240) [r, g, b] = [0, x, c]; else if (h < 300) [r, g, b] = [x, 0, c]; else [r, g, b] = [c, 0, x];
  return [(r + m) * 255, (g + m) * 255, (b + m) * 255];
}

const PRIM_BY_ROLE = { sky: 'gradient', far: 'silhouette', water: 'ripples', ground: 'speckle', wall: 'gradient', floor: 'perspective_grid' };
const ROLE_BASE = {
  sky: ['#4fa8ff', '#c7f2ff'], far: ['#4a5d7e', '#f8fafc'], water: ['#19679c', '#74d0f1'],
  ground: ['#7bb661', '#5a9443'], wall: ['#46566e', '#6a7b94'], floor: ['#8c583a', '#693f26'],
};
// closed set of basic colour names (hue, saturation); generic vocabulary, not nouns
const COLOR_NAMES = {
  red: [2, 0.6], orange: [26, 0.75], yellow: [50, 0.75], gold: [44, 0.65], golden: [44, 0.65], green: [112, 0.45], teal: [174, 0.5],
  cyan: [190, 0.6], blue: [212, 0.6], purple: [275, 0.45], violet: [275, 0.45], pink: [335, 0.55], brown: [26, 0.4],
  black: [0, 0.03], white: [0, 0.03], gray: [0, 0.04], grey: [0, 0.04],
};
const DARK_WORDS = new Set(['dark', 'deep', 'black', 'night', 'dim', 'gloomy']);
const LIGHT_WORDS = new Set(['light', 'pale', 'bright', 'white', 'pastel']);

export function fallbackLayerColors(words, role /*, time, weather */) {
  const base = ROLE_BASE[role] || ROLE_BASE.ground;
  const toks = String(words || '').toLowerCase().match(/[a-z]+/g) || [];
  const rng = mulberry32(hashString(`${role}|${toks.join(' ')}`));
  const hsl = base.map((h) => rgb2hsl(hex2rgb(h)));
  const cname = toks.find((t) => COLOR_NAMES[t]);
  let dl = 0;
  if (toks.some((t) => DARK_WORDS.has(t))) dl -= 0.14;
  if (toks.some((t) => LIGHT_WORDS.has(t))) dl += 0.12;
  const jitter = (rng() - 0.5) * 24, ljit = (rng() - 0.5) * 0.06;
  return hsl.map(([h, s, l]) => {
    if (cname) {
      const [ch, cs] = COLOR_NAMES[cname];
      h = ch; s = cname === 'black' || cname === 'white' || cname === 'gray' || cname === 'grey' ? cs : Math.max(s * 0.5, cs);
      if (cname === 'black') l = l * 0.3;
      if (cname === 'white') l = 0.55 + l * 0.45;
    } else {
      h += jitter;
    }
    return rgb2hex(hsl2rgb([h, s, clamp(l + dl + ljit, 0.04, 0.96)]));
  });
}

export function tintColor(hex, time = 'day', weather = 'clear') {
  let c = hex2rgb(hex);
  if (time === 'night') c = mix(mul(c, 0.42), [18, 28, 78], 0.3);
  else if (time === 'dusk') c = mul(mix(c, [255, 128, 72], 0.2), 0.92);
  else if (time === 'dawn') c = mix(c, [255, 176, 150], 0.16);
  if (weather === 'fog') c = mix(desat(c, 0.5), [185, 190, 196], 0.3);
  else if (weather === 'rain') c = mul(desat(c, 0.3), 0.85);
  else if (weather === 'storm') c = mix(mul(desat(c, 0.4), 0.7), [40, 50, 70], 0.15);
  else if (weather === 'snow') c = mix(desat(c, 0.2), [235, 242, 250], 0.12);
  return rgb2hex(c);
}

function orderAndSeparate(role, colors) {
  let [a, b] = colors.map((c) => hex2rgb(c));
  const prim = PRIM_BY_ROLE[role];
  if ((prim === 'gradient' || prim === 'silhouette' || prim === 'ripples') && lum(a) > lum(b)) [a, b] = [b, a];
  return [a, b];
}
function ensureContrast(a, b, minDL = 0.06) {
  if (Math.abs(lum(a) - lum(b)) >= minDL) return [a, b];
  const [h, s, l] = rgb2hsl(b);
  return [a, hsl2rgb([h, s, l + (l < 0.5 ? 0.1 : -0.1)])];
}

// Two dominant opaque colours of a 16x16 RGBA sprite (skips near-black outline colours when possible).
export function dominantColorsFromRgba(rgba) {
  const bins = new Map();
  let opaque = 0;
  for (let i = 0; i + 3 < rgba.length; i += 4) {
    if (rgba[i + 3] < 128) continue;
    opaque++;
    const key = ((rgba[i] >> 3) << 10) | ((rgba[i + 1] >> 3) << 5) | (rgba[i + 2] >> 3);
    const e = bins.get(key) || { n: 0, r: 0, g: 0, b: 0 };
    e.n++; e.r += rgba[i]; e.g += rgba[i + 1]; e.b += rgba[i + 2];
    bins.set(key, e);
  }
  if (opaque < 12) return null;
  let list = [...bins.values()].map((e) => ({ n: e.n, c: [e.r / e.n, e.g / e.n, e.b / e.n] })).sort((x, y) => y.n - x.n);
  const lit = list.filter((e) => lum(e.c) > 0.1);
  if (lit.length >= 2) list = lit;
  const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
  const first = list[0].c;
  const second = (list.find((e) => dist(e.c, first) >= 48) || {}).c || mix(first, lum(first) > 0.5 ? [0, 0, 0] : [255, 255, 255], 0.25);
  return [rgb2hex(first), rgb2hex(second)];
}

// Up to n distinct dominant opaque colours of a 16x16 RGBA sprite (near-black outline colours skipped when possible).
export function dominantPalette(rgba, n = 4, minDist = 40) {
  const bins = new Map();
  let opaque = 0;
  for (let i = 0; i + 3 < rgba.length; i += 4) {
    if (rgba[i + 3] < 128) continue;
    opaque++;
    const key = ((rgba[i] >> 3) << 10) | ((rgba[i + 1] >> 3) << 5) | (rgba[i + 2] >> 3);
    const e = bins.get(key) || { n: 0, r: 0, g: 0, b: 0 };
    e.n++; e.r += rgba[i]; e.g += rgba[i + 1]; e.b += rgba[i + 2];
    bins.set(key, e);
  }
  if (opaque < 12) return [];
  let list = [...bins.values()].map((e) => ({ n: e.n, c: [e.r / e.n, e.g / e.n, e.b / e.n] })).sort((x, y) => y.n - x.n);
  const lit = list.filter((e) => lum(e.c) > 0.1);
  if (lit.length >= 2) list = lit;
  const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
  const out = [];
  for (const e of list) {
    if (out.length >= n) break;
    if (out.every((o) => dist(o, e.c) >= minDist)) out.push(e.c);
  }
  return out.map(rgb2hex);
}

// Top-contour profile of a sprite (RGBA, size x size). Opaque = alpha >= 128. 8-connected blobs smaller than
// max(3 px, 5% of all opaque pixels) are stray noise and dropped, as are columns with fewer than 2 opaque pixels.
// The sprite is trimmed to its remaining columns; per column the first opaque row gives a height
// (bottom - top + 1) / (bottom - highestTop + 1) in (0, 1] (1 = the tallest column; internal empty columns = 0).
// Returns { ok, profile, rows, cols, reason }; ok=false when degenerate (fewer than minCols columns or flat).
export function extractTopProfile(rgba, { size = 16, minCols = 3 } = {}) {
  const N = size * size;
  const mask = new Uint8Array(N);
  let total = 0;
  for (let i = 0; i < N; i++) if (rgba[i * 4 + 3] >= 128) { mask[i] = 1; total++; }
  if (total < 6) return { ok: false, reason: 'empty sprite', profile: [], rows: 0, cols: 0 };
  // connected components (8-neighbourhood); drop the small ones
  const label = new Int32Array(N).fill(-1);
  const sizes = [];
  for (let i = 0; i < N; i++) {
    if (!mask[i] || label[i] >= 0) continue;
    const id = sizes.length;
    let cnt = 0;
    const stack = [i];
    label[i] = id;
    while (stack.length) {
      const p = stack.pop(); cnt++;
      const px = p % size, py = (p / size) | 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const x = px + dx, y = py + dy;
        if (x < 0 || y < 0 || x >= size || y >= size) continue;
        const q = y * size + x;
        if (mask[q] && label[q] < 0) { label[q] = id; stack.push(q); }
      }
    }
    sizes.push(cnt);
  }
  const minBlob = Math.max(3, 0.05 * total);
  const keep = (i) => mask[i] && sizes[label[i]] >= minBlob;
  const tops = new Array(size).fill(-1), counts = new Array(size).fill(0);
  let bottom = -1;
  for (let x = 0; x < size; x++) {
    for (let y = 0; y < size; y++) {
      if (!keep(y * size + x)) continue;
      if (tops[x] < 0) tops[x] = y;
      counts[x]++;
      if (y > bottom) bottom = y;
    }
    if (counts[x] < 2) tops[x] = -1;
  }
  const valid = [];
  for (let x = 0; x < size; x++) if (tops[x] >= 0) valid.push(x);
  if (!valid.length) return { ok: false, reason: 'no solid columns', profile: [], rows: 0, cols: 0 };
  const x0 = valid[0], x1 = valid[valid.length - 1];
  const cols = x1 - x0 + 1;
  const minTop = Math.min(...valid.map((x) => tops[x]));
  const rows = bottom - minTop + 1;
  const profile = [];
  for (let x = x0; x <= x1; x++) profile.push(tops[x] < 0 ? 0 : Math.round(((bottom - tops[x] + 1) / rows) * 1000) / 1000);
  if (cols < minCols) return { ok: false, reason: `only ${cols} column(s)`, profile, rows, cols };
  if (Math.max(...profile) - Math.min(...profile) < 1e-9) return { ok: false, reason: 'flat profile', profile, rows, cols };
  return { ok: true, profile, rows, cols };
}

// Sample a profile at continuous column position u (0..cols). Neighbours that differ by <= `smoothRows` sprite rows
// are interpolated between column centres (smooth stays smooth); a larger jump is kept as a hard step (blocky stays blocky).
export function sampleProfile(profile, u, rows = 16, smoothRows = 2) {
  const n = profile.length;
  const i = clamp(Math.floor(u), 0, n - 1);
  const f = u - (i + 0.5);
  const j = i + (f >= 0 ? 1 : -1);
  if (j < 0 || j >= n) return profile[i];
  const d = Math.abs(profile[j] - profile[i]);
  if (d > (smoothRows + 1e-6) / Math.max(1, rows)) return profile[i];
  return profile[i] + (profile[j] - profile[i]) * Math.abs(f);
}

// Horizon heightfield (Float32Array(width), 0..1): the profile tiled across the width with seeded variation:
// per-tile horizontal stretch 1.5-4x, amplitude 0.6-1, random mirror, 5-20% overlap with the previous tile (max-blend).
export function buildHorizonHeightfield(profile, width, seed, { rows = 16 } = {}) {
  const hf = new Float32Array(width);
  const cols = profile.length;
  if (!cols || !(width > 0)) return hf;
  const rng = mulberry32((seed >>> 0) ^ 0x9e3779b9);
  let x = -Math.floor(rng() * cols * 2);       // start part-way into a tile so the canvas edge is not a tile edge
  let guard = 0;
  while (x < width && guard++ < 2000) {
    const s = 1.5 + rng() * 2.5;
    const flip = rng() < 0.5;
    const amp = 0.6 + rng() * 0.4;
    const tw = Math.max(3, Math.round(cols * s));
    const overlap = Math.floor(tw * (0.05 + 0.15 * rng()));
    for (let px = 0; px < tw; px++) {
      const gx = x + px;
      if (gx < 0 || gx >= width) continue;
      let u = (px + 0.5) / s;
      if (flip) u = cols - u;
      const v = sampleProfile(profile, u, rows) * amp;
      if (v > hf[gx]) hf[gx] = v;
    }
    x += tw - overlap;
  }
  return hf;
}

// Shape descriptor stored on a silhouette band (or null + reason when the sprite is unusable).
export function silhouetteShapeFromSprite(rgba, seed) {
  const p = extractTopProfile(rgba);
  if (!p.ok) return { shape: null, reason: p.reason };
  return { shape: { mode: 'sprite', profile: p.profile, rows: p.rows, palette: dominantPalette(rgba, 4), seed: seed >>> 0 }, reason: null };
}

// Default hook factory: generate a mini-pixel-art sprite of the layer words with the page's engine
// (pixelArtEngine.generateSprite(variant, prompt, seed) -> {rgba,...}) and take its 2 dominant colours.
export function makeSpriteLayerColors(engine, { variant = 'm-p1', fallback = fallbackLayerColors } = {}) {
  return async function getLayerColors(words, role, time, weather) {
    try {
      if (!engine || !engine.session) throw new Error('sprite model not loaded');
      const sprite = await engine.generateSprite(variant, words, 7 + (hashString(role) % 97));
      const dom = sprite && sprite.rgba ? dominantColorsFromRgba(sprite.rgba) : null;
      // the silhouette band also gets the sprite itself (its outline becomes the horizon, see buildHorizonHeightfield)
      if (dom) return PRIM_BY_ROLE[role] === 'silhouette' ? { colors: dom, sprite: sprite.rgba } : dom;
    } catch { /* fall through */ }
    return fallback(words, role, time, weather);
  };
}

// =============================================================================================
// 3. BAND GEOMETRY (mirrors resolveBandGeometry in the renderer)
// =============================================================================================
export function resolveBands(bands) {
  let cursor = 0, prevSpanTop = 0;
  return bands.map((b, index) => {
    const yEnd = clamp(Number(b.y_end ?? 10), 0.5, 10);
    let yTop = cursor;
    const isOverlay = yEnd <= cursor + 0.001;
    if (isOverlay) yTop = prevSpanTop; else { prevSpanTop = cursor; cursor = yEnd; }
    return { ...b, index, isOverlay, yTop, yEnd, sink: clamp(Math.round(Number(b.sink ?? 0)), 0, 4) };
  });
}

const FAR_D = 0.6;   // depth value of objects on the far band: smallest perspective scale (the "in the distance" rule)
function scaleFor(size, d) {
  return clamp(Math.round((BASE_SCALE[size] || 1.45) * (0.65 + (d / 10) * 0.6)), 1, 3);
}

function geom(r) {
  // hosts (objects carrying children) may be inflated by the renderer's hierarchy solver: reserve one extra scale step
  const sc = Math.min(r.host ? 4 : 3, scaleFor(r.size, r.d) + (r.host ? 1 : 0));
  const b = r.band;
  r.w = SPRITE_PX * sc; r.h = SPRITE_PX * sc;
  r.yFoot = CANVAS_H * (b.yTop / 10 + (r.d / 10) * ((b.yEnd - b.yTop) / 10)) + b.sink;
  r.x0 = r.x * UNIT_PX - r.w / 2; r.x1 = r.x0 + r.w;
  if (r.far) {   // `X on far`: the base sits on the horizon outline (ridge rows come from the far band's shape)
    r.yFoot = r.ridge ? r.ridge(r.x0, r.x1) : r.footPx != null ? r.footPx : r.yFoot;
    r.yFoot = Math.max(r.yFoot, r.h + 1);
  }
  r.y0 = r.yFoot - r.h; r.y1 = r.yFoot;
}
function clampRoot(r) {
  if (r.far) {   // far objects: x clamped, depth fixed (smallest perspective scale), foot follows the outline
    r.d = FAR_D;
    for (let pass = 0; pass < 2; pass++) {
      geom(r);
      const halfU = (r.w / 2 + 2) / UNIT_PX;
      r.x = clamp(r.x, halfU, 10 - halfU);
    }
    r.oversize = false;
    geom(r);
    return;
  }
  for (let pass = 0; pass < 3; pass++) {
    geom(r);
    const halfU = (r.w / 2 + 2) / UNIT_PX;
    r.x = clamp(r.x, halfU, 10 - halfU);
    const b = r.band;
    const topPx = (CANVAS_H * b.yTop) / 10, spanPx = Math.max(1, (CANVAS_H * (b.yEnd - b.yTop)) / 10);
    const dLoGeom = ((r.h + 2 - b.sink - topPx) / spanPx) * 10;
    const dHiGeom = ((CANVAS_H - 3 - b.sink - topPx) / spanPx) * 10;
    let lo = Math.max(0.6, dLoGeom, r.dRange ? r.dRange[0] : 0), hi = Math.min(9.4, dHiGeom, r.dRange ? r.dRange[1] : 10);
    if (lo > hi) { r.oversize = true; lo = hi = clamp((lo + hi) / 2, 0.6, 9.4); } else r.oversize = false;
    r.d = clamp(r.d, lo, hi);
  }
  geom(r);
}

// Estimated boxes of root objects in a compiled spec (used by tests and by the solver's final check).
export function estimateRootBoxes(spec) {
  const bands = resolveBands(spec.bands || []);
  const byId = new Map(bands.map((b) => [b.id, b]));
  const out = [];
  const parentOf = new Map((spec.objects || []).map((o) => [o.id, o.parent]));
  const rootOfId = (id) => { let c = id, n = 0; while (parentOf.get(c) && n++ < 50) c = parentOf.get(c); return c; };
  const rootHosts = new Set((spec.objects || []).filter((o) => o.parent).map((o) => rootOfId(o.parent)));
  for (const o of spec.objects || []) {
    if (o.parent) continue;
    const r = { id: o.id, band: byId.get(o.band) || bands[bands.length - 1], size: o.size, x: o.x, d: o.d, host: rootHosts.has(o.id) };
    if (Number.isFinite(o.yFoot)) { r.far = true; r.footPx = o.yFoot; }
    geom(r);
    out.push(r);
  }
  return out;
}
export function boxOverlapFraction(a, b) {
  const ox = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
  const oy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
  if (ox <= 0 || oy <= 0) return 0;
  return (ox * oy) / Math.max(1, Math.min(a.w * a.h, b.w * b.h));
}

// =============================================================================================
// 4. COMPILER
// =============================================================================================
const STACK_TOP = ['sky', 'wall'];
const STACK_LOWER = ['water', 'ground', 'floor'];
const ALLOWED_OVERLAP = 0.15;
const ALLOWED_OVERLAP_CROWD = 0.3;
const EXPLAINED = new Set(['behind', 'in_front_of', 'under', 'above', 'on', 'in', 'hang', 'hold', 'ride']);

export async function compileScene(graphIn, opts = {}) {
  const notes = [];
  const note = (level, text) => notes.push({ level, text });
  let graph;
  try {
    let repairedText = null;
    if (typeof graphIn === 'string' && opts.repair) {   // automatic repair pass; the repairs are shown as notes
      const rep = repairSceneGraph(graphIn, { vocab: opts.vocab, defaultSize: opts.defaultSize });
      for (const r of rep.repairs) note('info', `repair: ${r.msg}`);
      graphIn = rep.text;
      repairedText = rep.text;
    }
    graph = graphIn && typeof graphIn === 'object' && Array.isArray(graphIn.objs) ? graphIn : parseSceneGraph(typeof graphIn === 'string' ? graphIn : '');
    for (const e of graph.errors || []) note('warn', `line ${e.line}: ${e.reason}`);
    const res = await compileInner(graph, opts, notes);
    if (repairedText !== null) res.meta.repairedText = repairedText;
    return res;
  } catch (e) {
    note('warn', `internal error: ${e && e.message ? e.message : e}`);
    const spec = { bands: defaultBands(), objects: [] };
    return { spec, notes, relations: [], meta: { setting: graph?.setting || '', time: graph?.time || 'day', weather: graph?.weather || 'clear', indoor: false, failed: true } };
  }
}

export async function compileSceneText(text, opts = {}) {
  return compileScene(opts.repair ? String(text ?? '') : parseSceneGraph(text), opts);
}

function defaultBands() {
  return [
    { id: 'sky', y_end: 4.4, prim: 'gradient', colors: ROLE_BASE.sky.slice(), sink: 0, reflect: 0 },
    { id: 'ground', y_end: 10, prim: 'speckle', colors: ROLE_BASE.ground.slice(), sink: 1, reflect: 0 },
  ];
}

async function compileInner(graph, opts, notes) {
  const note = (level, text) => notes.push({ level, text });
  const seed = Number.isFinite(Number(opts.seed)) ? Number(opts.seed) : 1;
  const rng = mulberry32(hashString(`scene|${seed}`));
  const time = graph.time || 'day';
  const weather = graph.weather || 'clear';
  const settingWords = /^(none|unknown|n\/a)?$/i.test(String(graph.setting || '').trim()) ? '' : graph.setting;   // `setting: none` is not a word for the ground

  // ------------------------------------------------------------------ instances & groups
  const groups = new Map(); // id -> group
  const order = [];
  const usedIds = new Set(graph.objs.map((o) => o.id));
  for (const o of graph.objs) {
    const g = { id: o.id, caption: o.caption, count: o.count, given: Number.isFinite(o.size) ? clamp(Math.round(o.size), 1, 5) : null, insts: [], parent: null, kind: null, parentRel: -1, children: [], size: 2, role: null, band: null, idx: order.length, anim: ANIMS.includes(o.anim) ? o.anim : null, far: false };
    for (let k = 0; k < o.count; k++) {
      let iid = o.count === 1 ? o.id : `${o.id}_${k + 1}`;
      while (o.count > 1 && usedIds.has(iid) && iid !== `${o.id}_${k + 1}`) iid += '_';
      usedIds.add(iid);
      g.insts.push({ id: iid, g, k, parent: null, rel: null });
    }
    groups.set(o.id, g);
    order.push(g);
  }

  // ------------------------------------------------------------------ relations bookkeeping
  const rels = graph.rels.map((r, i) => ({ i, subj: r.subj, rel: r.rel, target: r.target, status: null, why: '' }));
  const dropRel = (r, why) => { r.status = 'dropped'; r.why = why; note('warn', `dropped "rel ${r.subj} ${r.rel} ${r.target}": ${why}`); };
  for (const r of rels) {
    r.layerTarget = !groups.has(r.target) && ROLES.includes(r.target);
    if (!groups.has(r.subj) || (!groups.has(r.target) && !r.layerTarget)) dropRel(r, 'unknown id');
    else if (r.subj === r.target) dropRel(r, 'self relation');
    else if (r.layerTarget && !LAYER_RELS.has(r.rel)) dropRel(r, 'relation not allowed with a layer target');
  }
  const live = () => rels.filter((r) => !r.status);

  // attachments (group level)
  const proximity = []; // extra {a,b,type,rel} constraints produced by demoted attachments
  const isAncestor = (anc, g) => { for (let c = g; c; c = c.parent) if (c === anc) return true; return false; };
  for (const r of live()) {
    if (r.layerTarget) continue;
    let child, parent, kind;
    if (r.rel === 'on' || r.rel === 'hang') { child = groups.get(r.subj); parent = groups.get(r.target); kind = r.rel; }
    else if (r.rel === 'in') { child = groups.get(r.subj); parent = groups.get(r.target); kind = 'in'; }
    else if (r.rel === 'hold') { child = groups.get(r.target); parent = groups.get(r.subj); kind = 'hold'; }
    else if (r.rel === 'ride') { child = groups.get(r.subj); parent = groups.get(r.target); kind = 'on'; }
    else continue;
    if (isAncestor(child, parent)) { dropRel(r, 'attachment cycle'); continue; }
    r.attachChild = child; r.attachParent = parent;
    if (child.parent) {
      if (child.parent === parent) { r.attach = true; continue; }
      note('info', `"${child.id}" is already attached to "${child.parent.id}"; "${r.rel}" ${parent.id} treated as proximity`);
      proximity.push({ a: child, b: parent, type: 'near', relIdx: r.i });
      r.approx = true;
      continue;
    }
    child.parent = parent; child.kind = kind; child.parentRel = r.i;
    parent.children.push(child);
    r.attach = true;
  }
  // instance-level attachment (child k -> parent k mod M)
  for (const g of order) {
    if (!g.parent) continue;
    g.insts.forEach((ci, k) => { ci.parent = g.parent.insts[k % g.parent.insts.length]; ci.rel = g.kind; });
  }
  const rootGroupOf = (g) => { let c = g; while (c.parent) c = c.parent; return c; };
  const rootInstOf = (i) => { let c = i; while (c.parent) c = c.parent; return c; };
  const rootGroups = order.filter((g) => !g.parent);

  // ------------------------------------------------------------------ constraints between roots (with cycle checks)
  const cons = []; // {type,a,b (root groups),rel}
  const edgeGraphs = { x: new Map(), depth: new Map(), vert: new Map() };
  const reaches = (graphMap, from, to, seen = new Set()) => {
    if (from === to) return true;
    if (seen.has(from)) return false;
    seen.add(from);
    for (const nx of graphMap.get(from) || []) if (reaches(graphMap, nx, to, seen)) return true;
    return false;
  };
  const addEdge = (kind, a, b) => {
    const gm = edgeGraphs[kind];
    if (reaches(gm, b, a)) return false;
    if (!gm.has(a)) gm.set(a, new Set());
    gm.get(a).add(b);
    return true;
  };
  const facing = [];   // `A faces B`: no placement constraint; the renderer flips A toward B once the layout is solved
  for (const r of live()) {
    if (r.layerTarget || r.attach || r.approx) continue;
    if (r.rel === 'faces') { r.status = 'satisfied'; r.why = 'resolved at render time (sprite flipped toward the target)'; facing.push(r); continue; }
    const A = rootGroupOf(groups.get(r.subj)), B = rootGroupOf(groups.get(r.target));
    if (A === B) { r.status = 'satisfied'; r.why = 'attached to the same object'; continue; }
    let ok = true;
    let type = r.rel, a = A, b = B;
    if (r.rel === 'next_to') type = 'near';
    if (r.rel === 'right_of') { type = 'left_of'; a = B; b = A; }
    if (r.rel === 'in_front_of') { type = 'behind'; a = B; b = A; }
    if (r.rel === 'under') { type = 'above'; a = B; b = A; }
    if (type === 'left_of') ok = addEdge('x', a, b);
    else if (type === 'behind') ok = addEdge('depth', a, b);
    else if (type === 'above') ok = addEdge('vert', a, b);
    if (!ok) { dropRel(r, `contradicts an earlier ${r.rel.replace('_', ' ')} chain (cycle)`); continue; }
    cons.push({ type, a, b, rel: r.rel, relIdx: r.i, underOrig: r.rel === 'under' });
  }
  for (const p of proximity) {
    const A = rootGroupOf(p.a), B = rootGroupOf(p.b);
    if (A !== B) cons.push({ type: 'near', a: A, b: B, rel: 'near', relIdx: p.relIdx });
  }

  // ------------------------------------------------------------------ layers & bands
  const declared = new Map(graph.layers.map((l) => [l.role, l.words]));
  const have = new Set(declared.keys());
  for (const r of live()) if (r.layerTarget && !have.has(r.target)) { have.add(r.target); note('info', `inferred layer "${r.target}" needed by "rel ${r.subj} ${r.rel} ${r.target}"`); }
  const indoorScore = (have.has('wall') ? 1 : 0) + (have.has('floor') ? 1 : 0);
  const outdoorScore = ['sky', 'far', 'water', 'ground'].filter((r) => have.has(r)).length;
  let indoor;
  if (indoorScore + outdoorScore > 0) indoor = indoorScore > outdoorScore;
  else indoor = typeof opts.settingIsIndoor === 'function' ? !!opts.settingIsIndoor(settingWords) : false;
  const addRole = (role, why) => { have.add(role); note('info', `inferred layer "${role}" (${why})`); };
  if (!STACK_TOP.some((r) => have.has(r))) addRole(indoor ? 'wall' : 'sky', `no backdrop top; ${indoor ? 'indoor' : 'outdoor'}`);
  if (!STACK_LOWER.some((r) => have.has(r))) addRole(indoor ? 'floor' : 'ground', `no standing surface; ${indoor ? 'indoor' : 'outdoor'}`);
  const topRoles = STACK_TOP.filter((r) => have.has(r));
  const lowerRoles = STACK_LOWER.filter((r) => have.has(r));
  const hasFar = have.has('far');
  const topIsWallOnly = topRoles.length === 1 && topRoles[0] === 'wall';
  let horizon = topIsWallOnly ? 6.2 : topRoles.length === 2 ? 5.2 : 4.4;
  horizon -= 0.3 * Math.max(0, lowerRoles.length - 1);
  horizon = round1(clamp(horizon, 3.6, 6.4));

  const roleList = [];
  topRoles.forEach((r, i) => roleList.push({ role: r, y_end: topRoles.length === 2 && i === 0 ? round1(horizon * 0.5) : horizon }));
  if (hasFar) roleList.push({ role: 'far', y_end: horizon });
  const weights = { water: 0.8, ground: 1, floor: 1 };
  const wsum = lowerRoles.reduce((s, r) => s + weights[r], 0);
  let acc = horizon;
  lowerRoles.forEach((r, i) => {
    acc += ((10 - horizon) * weights[r]) / wsum;
    roleList.push({ role: r, y_end: i === lowerRoles.length - 1 ? 10 : round1(acc) });
  });

  const v4Mode = isV4Spec(opts.spec);
  const priors = opts.priors !== undefined ? opts.priors : PRIORS;
  const hook = typeof opts.getLayerColors === 'function' ? opts.getLayerColors : async (w, role, t, wx) => fallbackLayerColors(w, role, t, wx);
  const bands = [];
  for (const { role, y_end } of roleList) {
    const words = declared.get(role) || (settingWords && (role === 'ground' || role === 'floor' || role === 'wall') ? `${settingWords} ${role}` : role);
    let res, tinted = false, spriteRgba = null;
    try {
      res = await hook(words, role, time, weather);
      if (res && !Array.isArray(res) && res.colors) { tinted = !!res.tinted; spriteRgba = res.sprite || null; res = res.colors; }
      if (!Array.isArray(res) || res.length < 2) throw new Error('bad colour result');
    } catch (e) {
      note('warn', `colour hook failed for layer "${role}" (${e && e.message}); using fallback`);
      res = fallbackLayerColors(words, role, time, weather);
    }
    // opts.aesthetics: the layer sprite's colours only nudge the word/time prior (scene_aesthetics.js), so the repaint is small
    const prior = opts.aesthetics ? fallbackLayerColors(words, role, time, weather) : null;
    if (prior) res = gradeLayerColors(prior, res, role, { declared: declared.has(role) });
    let [a, b] = orderAndSeparate(role, res);
    [a, b] = ensureContrast(a, b);
    let ca = rgb2hex(a), cb = rgb2hex(b);
    if (!tinted) { ca = tintColor(ca, time, weather); cb = tintColor(cb, time, weather); }
    const wet = (role === 'ground' || role === 'floor') && (weather === 'rain' || weather === 'storm');
    const band = {
      id: role, y_end, prim: PRIM_BY_ROLE[role], colors: [ca, cb],
      sink: role === 'water' ? 2 : role === 'ground' ? 1 : 0,
      reflect: role === 'water' ? 2 : role === 'floor' ? 1 : wet ? 1 : 0,
      // the layer's words (= the key of its layer sprite) and whether the plan named them: scene_floor.js textures declared
      // ground / floor / wall bands with that sprite
      words, declared: declared.has(role),
    };
    if (band.prim === 'silhouette') {
      // v4: outline from the declared ~shape (default whenever a shape is present or the spec is v4; missing shape -> priors -> rolling);
      // otherwise (v3) from the layer sprite, else the renderer's noise ridge. opts.horizon === 'sprite' keeps the sprite path even with a shape.
      const decl = (graph.layers.find((l) => l.role === 'far') || {}).shape || null;
      const wantShape = (decl || v4Mode) && opts.horizon !== 'sprite';
      if (wantShape) {
        const kind = decl || fallbackShape(words, priors);
        let palette = spriteRgba ? dominantPalette(spriteRgba, 4) : [];
        if (prior) palette = gradePalette(palette, prior);
        palette = palette.map((c) => (tinted ? c : tintColor(c, time, weather)));
        band.shape = { mode: 'shape', kind, seed: hashString(`${seed}|${role}|${words}|${kind}`), palette, time };
        note('info', `${role} horizon: ${kind} outline${decl ? '' : ' (fallback shape)'}`);
        bands.push(band);
        continue;
      }
      let why = 'no sprite from the colour hook';
      if (spriteRgba) {
        const r = silhouetteShapeFromSprite(spriteRgba, hashString(`${seed}|${role}|${words}`));
        if (r.shape) {
          if (prior) r.shape.palette = gradePalette(r.shape.palette, prior);
          if (!tinted) r.shape.palette = r.shape.palette.map((c) => tintColor(c, time, weather));
          band.shape = r.shape;
          note('info', `${role} horizon: sprite profile (${r.shape.profile.length} columns)`);
          why = null;
        } else why = `degenerate sprite profile: ${r.reason}`;
      }
      if (why) note('info', `${role} horizon: noise ridge (${why})`);
    }
    bands.push(band);
  }
  if (opts.aesthetics) {   // aerial perspective (far / water toward the sky) + minimum lightness step between adjacent layers
    const ov = resolveBands(bands).map((b) => b.isOverlay);
    harmonizeBands(bands.map((b, i) => Object.assign(b, { isOverlay: ov[i] })), { time });
    for (const b of bands) delete b.isOverlay;
  }
  const rb = resolveBands(bands);
  const bandById = new Map(rb.map((b) => [b.id, b]));
  const solid = rb.filter((b) => !b.isOverlay); // non-overlay stack order
  const topBand = solid[0];
  const standRole = ['ground', 'floor', 'water'].find((r) => bandById.has(r));
  const standBand = bandById.get(standRole) || solid[solid.length - 1];

  // ------------------------------------------------------------------ band assignment for root groups
  const layerRels = (g) => {
    const mine = live().filter((r) => r.layerTarget && groups.get(r.subj) === g);
    const kids = g.children.flatMap(layerRels);
    return mine.concat(kids);
  };
  const bandForLayerRel = (r) => {
    const tb = bandById.get(r.target);
    if (!tb) return null;
    const si = solid.indexOf(tb);
    switch (r.rel) {
      case 'on': case 'in': return { band: tb };
      case 'near': return ['ground', 'floor', 'wall'].includes(r.target) ? { band: tb } : { band: standBand };
      case 'above': return si <= 0 ? { band: tb, dRange: [0.6, 4.2] } : { band: topBand };
      case 'under': return si >= 0 && si < solid.length - 1 ? { band: solid[si + 1] } : { band: tb, dRange: [6.0, 9.4] };
      default: return null;
    }
  };
  for (const g of rootGroups) {
    const lr = layerRels(g);
    if (lr.length) {
      const res = bandForLayerRel(lr[0]);
      if (res) { g.band = res.band; g.dRange = res.dRange || null; g.explicit = true; }
      if (lr[0].target === 'far' && (lr[0].rel === 'on' || lr[0].rel === 'in') && res && res.band.id === 'far') g.far = true;   // "in the distance"
    }
  }
  for (let it = 0; it < 6; it++) {
    let changed = false;
    for (const c of cons) {
      if (c.type === 'above') {
        if (!c.a.band && c.b.band) { c.a.band = solid.indexOf(c.b.band) > 0 ? topBand : c.b.band; changed = true; }
        continue;
      }
      if (c.a.band && !c.b.band) { c.b.band = c.a.band; changed = true; }
      else if (c.b.band && !c.a.band) { c.a.band = c.b.band; changed = true; }
    }
    if (!changed) break;
  }
  for (const g of rootGroups) if (!g.band) g.band = standBand;
  // "A above B" with no explicit band for A: A floats in the top band (sky/wall) unless B is already there
  for (const c of cons) {
    if (c.type === 'above' && !c.a.explicit && c.a.band === c.b.band && solid.indexOf(c.b.band) > 0) c.a.band = topBand;
  }

  // ------------------------------------------------------------------ animation (planner ~anim, else the fallback priors)
  const animFallbackIds = [];
  const animOf = new Map();
  for (const g of order) {
    const isRootG = !g.parent;
    const onWater = isRootG && !!g.band && g.band.prim === 'ripples';
    let a = g.anim;
    if (a === null) { a = fallbackAnim(g.caption, { hang: g.kind === 'hang', onWater, priors }); animFallbackIds.push(g.id); }
    else if (a === 'bob' && !onWater) { note('info', `"${g.id}": ~bob needs a water band; using none`); a = 'none'; }
    animOf.set(g, a);
  }
  if (animFallbackIds.length) note('info', `no ~anim on ${animFallbackIds.length} object(s) (${animFallbackIds.slice(0, 6).join(', ')}${animFallbackIds.length > 6 ? ', ...' : ''}); used the ${priors ? 'priors table + ' : ''}context fallback`);

  // ------------------------------------------------------------------ sizes
  const soloBonus = rootGroups.length <= 2 ? 1 : 0;
  const missingSize = [];
  for (const g of rootGroups) {
    if (g.given != null) { g.size = g.given; continue; }
    missingSize.push(g.id);
    let s = 2 + Math.min(1, (g.children.length ? 1 : 0) + soloBonus);
    if (g.count >= 4) s -= 1;
    g.size = clamp(s, 1, 4);
    if (typeof opts.sizeHint === 'function') {
      const h = Number(opts.sizeHint(g.caption));
      if (Number.isFinite(h)) g.size = clamp(Math.round(h), 1, 5);
    }
  }
  const sizeChildren = (g) => {
    for (const c of g.children) {
      if (c.given != null) c.size = c.given;
      else {
        c.size = clamp(c.kind === 'hold' ? g.size - 1 : g.size - 2, 1, 3);
        if (c.count >= 4) c.size = 1;
        missingSize.push(c.id);
      }
      sizeChildren(c);
    }
  };
  rootGroups.forEach(sizeChildren);
  if (missingSize.length) note('info', `no size class on ${missingSize.length} object(s) (${missingSize.slice(0, 6).join(', ')}${missingSize.length > 6 ? ', ...' : ''}); used the generic fallback size rule`);

  // `X on far` ("in the distance"): the object stands on the horizon ground line = the far band's bottom edge (top of the ground / water
  // band below), planted 1px into it; it is drawn in front of the far outline and scaled by the perspective rule (d = FAR_D).
  const farBand = bandById.get('far');
  const farLine = farBand ? Math.round((farBand.yEnd / 10) * CANVAS_H) + 1 : Math.round(CANVAS_H * 0.45);
  function farRidge() { return farLine; }

  // ------------------------------------------------------------------ root instance placement
  const roots = [];
  const rootsOfGroup = new Map();
  for (const g of rootGroups) {
    const rs = g.insts.map((inst) => ({ inst, g, key: inst.id, band: g.band, size: g.size, host: g.children.length > 0, x: 5, d: g.far ? FAR_D : 5, dRange: g.dRange || null, x0: 0, x1: 0, y0: 0, y1: 0, w: 0, h: 0, far: !!g.far, ridge: g.far ? farRidge : null }));
    rootsOfGroup.set(g, rs);
    roots.push(...rs);
  }
  const D_PATTERN = [5.6, 7.2, 4.4, 6.4, 5.0, 7.8, 4.0, 6.0];
  const flip = Math.floor(rng() * 2);
  const byBand = new Map();
  for (const g of rootGroups) {
    if (!byBand.has(g.band)) byBand.set(g.band, []);
    byBand.get(g.band).push(g);
  }
  for (const [, gl] of byBand) {
    const blocks = gl.map((g, bi) => {
      const rs = rootsOfGroup.get(g);
      const d0 = D_PATTERN[bi % D_PATTERN.length] + (rng() - 0.5) * 0.6;
      rs.forEach((r) => { r.d = d0; geom(r); });
      const pitch = rs[0].w / UNIT_PX + 0.14;
      const R = Math.max(1, Math.ceil((rs.length * pitch) / 7.0));
      const cols = Math.ceil(rs.length / R);
      rs.forEach((r, i) => {
        const row = i % R, col = Math.floor(i / R);
        r.dOff = (row - (R - 1) / 2) * 1.5;
        r.xOff = (col - (cols - 1) / 2) * pitch + (row % 2 ? pitch / 2 : 0);
        r.d = d0 + r.dOff;
      });
      return { g, rs, d0, width: cols * pitch };
    });
    // centre-out by importance (listing order)
    let arr = [];
    blocks.forEach((b, k) => { if (k === 0) arr = [b]; else if ((k + flip) % 2 === 1) arr.push(b); else arr.unshift(b); });
    const wsumB = arr.reduce((s, b) => s + b.width, 0);
    const free = 8.4 - wsumB;
    const gap = clamp(free / (arr.length + 1), 0.05, 2.0);
    const total = wsumB + gap * (arr.length - 1);
    let cursor = 5 - total / 2;
    for (const b of arr) {
      const cx = cursor + b.width / 2;
      b.rs.forEach((r) => { r.x = cx + r.xOff; });
      cursor += b.width + gap;
    }
  }
  roots.forEach(clampRoot);

  // constraints at instance level
  const centroid = (g, f) => { const rs = rootsOfGroup.get(g); return rs.reduce((s, r) => s + r[f], 0) / rs.length; };
  const explained = new Set();
  const pairKey = (p, q) => (p.key < q.key ? `${p.key}|${q.key}` : `${q.key}|${p.key}`);
  for (const c of cons) if (EXPLAINED.has(c.rel)) for (const p of rootsOfGroup.get(c.a)) for (const q of rootsOfGroup.get(c.b)) explained.add(pairKey(p, q));
  // attachments of descendants to other roots count as explained too (root pair already related through rel mapping)
  for (const r of rels) {
    if (r.status || r.layerTarget) continue;
    if (!EXPLAINED.has(r.rel)) continue;
    const A = rootGroupOf(groups.get(r.subj)), B = rootGroupOf(groups.get(r.target));
    if (A === B) continue;
    for (const p of rootsOfGroup.get(A)) for (const q of rootsOfGroup.get(B)) explained.add(pairKey(p, q));
  }

  const halfWU = (r) => r.w / 2 / UNIT_PX;
  const applyConstraint = (c) => {
    const As = rootsOfGroup.get(c.a), Bs = rootsOfGroup.get(c.b);
    for (const a of As) for (const b of Bs) {
      const sepU = halfWU(a) + halfWU(b);
      switch (c.type) {
        case 'left_of': {
          const need = Math.max(0.3, sepU * 0.6);
          const v = need - (b.x - a.x);
          if (v > 0) { a.x -= v / 2; b.x += v / 2; }
          break;
        }
        case 'near': {
          const maxDist = c.rel === 'next_to' ? sepU + 0.35 : sepU + 1.0;
          const dist = Math.abs(a.x - b.x);
          if (dist > maxDist) { const v = (dist - maxDist) / 2, s = a.x < b.x ? 1 : -1; a.x += s * v; b.x -= s * v; }
          if (c.rel === 'next_to' && a.band === b.band && Math.abs(a.d - b.d) > 0.8) { const v = (Math.abs(a.d - b.d) - 0.8) / 2, s = a.d < b.d ? 1 : -1; a.d += s * v; b.d -= s * v; }
          break;
        }
        case 'next_to': break;
        case 'behind': {
          if (a.band === b.band) { const v = 1.0 - (b.d - a.d); if (v > 0) { a.d -= v / 2; b.d += v / 2; } }
          const target = sepU * 0.6, dist = Math.abs(a.x - b.x);
          if (dist > target + 0.6) { const v = (dist - target - 0.6) / 2, s = a.x < b.x ? 1 : -1; a.x += s * v; b.x -= s * v; }
          break;
        }
        case 'above': { // a above b  (under(a,b) arrives swapped)
          const tight = halfWU(b) * 0.5;
          const dx = a.x - b.x;
          if (Math.abs(dx) > tight) { const v = (Math.abs(dx) - tight) / 2, s = dx > 0 ? -1 : 1; a.x += s * v; b.x -= s * v; }
          if (a.band === b.band) { const v = 2.4 - (b.d - a.d); if (v > 0) { a.d -= v / 2; b.d += v / 2; } }
          break;
        }
        default: break;
      }
    }
  };
  const isExplained = (p, q) => explained.has(pairKey(p, q));
  const SAFETY = 0.8; // solve to 80% of the allowed overlap so 0.1-unit rounding cannot push a pair over the limit
  const allowedFor = (p, q) => (p.g === q.g ? ALLOWED_OVERLAP_CROWD : ALLOWED_OVERLAP) * SAFETY;
  const separate = (grid = false) => {
    let moved = false;
    for (let i = 0; i < roots.length; i++) for (let j = i + 1; j < roots.length; j++) {
      const p = roots[i], q = roots[j];
      if (isExplained(p, q)) continue;
      const ov = boxOverlapFraction(p, q);
      if (ov <= allowedFor(p, q)) continue;
      const ox = Math.min(p.x1, q.x1) - Math.max(p.x0, q.x0);
      let push = (ox / 2 + 0.8) / UNIT_PX;
      if (grid) push = Math.ceil(push * 10) / 10;
      const dir = p.x < q.x || (p.x === q.x && i < j) ? -1 : 1;
      p.x += dir * push; q.x -= dir * push;
      moved = true;
    }
    return moved;
  };
  for (let it = 0; it < 80; it++) {
    for (const c of cons) applyConstraint(c);
    roots.forEach(clampRoot);
    separate();
    roots.forEach(clampRoot);
  }
  for (let it = 0; it < 60; it++) { if (!separate()) break; roots.forEach(clampRoot); }
  // residual overlaps: depth shift, then shrink
  const residual = () => {
    const bad = [];
    for (let i = 0; i < roots.length; i++) for (let j = i + 1; j < roots.length; j++) {
      const p = roots[i], q = roots[j];
      if (!isExplained(p, q) && boxOverlapFraction(p, q) > allowedFor(p, q)) bad.push([p, q]);
    }
    return bad;
  };
  for (let attempt = 0; attempt < 6; attempt++) {
    const bad = residual();
    if (!bad.length) break;
    for (const [p, q] of bad) {
      const mover = q; // later object moves
      const cands = [1.4, -1.4, 2.8, -2.8];
      let best = null;
      for (const dd of cands) {
        const save = mover.d;
        mover.d = save + dd; clampRoot(mover);
        const score = roots.reduce((s, o) => (o === mover || isExplained(o, mover) ? s : s + boxOverlapFraction(o, mover)), 0);
        if (!best || score < best.score) best = { d: mover.d, score };
        mover.d = save; clampRoot(mover);
      }
      if (best && best.score < roots.reduce((s, o) => (o === mover || isExplained(o, mover) ? s : s + boxOverlapFraction(o, mover)), 0)) { mover.d = best.d; clampRoot(mover); }
    }
    for (let it = 0; it < 30; it++) { if (!separate()) break; roots.forEach(clampRoot); }
    const left = residual();
    if (left.length && attempt >= 3) {
      for (const [p, q] of left) {
        // only sizes the compiler invented may be shrunk; planner-given size classes are kept as written
        const pick = [p, q].filter((r) => r.g.given == null && r.size > 1).sort((a, b) => b.size - a.size)[0];
        if (pick) { pick.size -= 1; clampRoot(pick); note('info', `shrunk "${pick.key}" to size ${pick.size} to fit the crowd`); }
      }
      for (let it = 0; it < 30; it++) { if (!separate()) break; roots.forEach(clampRoot); }
    }
  }
  // snap to the 0.1 output grid, then make sure no pair crosses the limit after rounding
  roots.forEach((r) => { r.x = round1(r.x); r.d = round1(r.d); clampRoot(r); r.x = round1(r.x); r.d = round1(r.d); geom(r); });
  for (let it = 0; it < 40; it++) { if (!separate(true)) break; roots.forEach((r) => { clampRoot(r); r.x = round1(r.x); r.d = round1(r.d); geom(r); }); }
  for (const [p, q] of residual()) note('warn', `crowded: "${p.key}" and "${q.key}" still overlap ${Math.round(boxOverlapFraction(p, q) * 100)}% (given sizes kept)`);
  for (const r of roots) if (r.oversize) note('info', `"${r.key}" is taller than its band; clamped to the canvas`);

  // ------------------------------------------------------------------ children
  const childSpread = new Map(); // parent inst id|kind -> list of child insts
  for (const g of order) {
    if (!g.parent) continue;
    for (const ci of g.insts) {
      const key = `${ci.parent.id}|${g.kind}`;
      if (!childSpread.has(key)) childSpread.set(key, []);
      childSpread.get(key).push(ci);
    }
  }
  const estWidthTenths = (inst) => {
    // relative width of child to parent in 0..10 units, from size classes
    const ps = inst.parent.g.size, cs = inst.g.size;
    return clamp((BASE_SCALE[cs] / BASE_SCALE[ps]) * 10, 2, 10);
  };
  const childField = new Map();
  for (const [key, list] of childSpread) {
    const kind = key.split('|')[1];
    const n = list.length;
    list.forEach((ci, k) => {
      const f = {};
      if (kind === 'hold') {
        f.rx = round1(k % 2 === 0 ? 8.8 : 1.2); f.ry = round1(6.2 + Math.floor(k / 2) * 0.8); f.px = 5; f.py = 4;
      } else if (kind === 'in') {
        const step = Math.min(estWidthTenths(ci) * 1.05, 6 / Math.max(1, n - 1));
        f.rx = round1(5 + (k - (n - 1) / 2) * (n > 1 ? step : 0)); f.ry = 6.5; f.px = 5; f.py = 10;
      } // on/hang siblings: the renderer's solver spreads them over the parent's support span
      childField.set(ci.id, f);
    });
  }

  // ------------------------------------------------------------------ emit objects (parents before children)
  const instSeed = (inst) => 10 + (hashString(`${seed}|${inst.id}|${inst.g.caption}`) % 989);
  const objects = [];
  const rootByInst = new Map(roots.map((r) => [r.inst, r]));
  for (const g of order) {
    if (g.parent) continue;
    for (const inst of g.insts) {
      const r = rootByInst.get(inst);
      const o = { id: inst.id, prompt: g.caption, band: r.band.id, x: round1(r.x), d: round1(r.d), size: r.size, seed: instSeed(inst), anim: animOf.get(g) };
      if (r.far) o.yFoot = Math.round(r.yFoot);
      objects.push(o);
    }
  }
  const emitted = new Set(objects.map((o) => o.id));
  let progress = true;
  while (progress) {
    progress = false;
    for (const g of order) {
      if (!g.parent) continue;
      for (const inst of g.insts) {
        if (emitted.has(inst.id) || !emitted.has(inst.parent.id)) continue;
        objects.push({ id: inst.id, prompt: g.caption, parent: inst.parent.id, rel: g.kind === 'hang' ? 'hang' : 'on', size: g.size, seed: instSeed(inst), anim: animOf.get(g), ...childField.get(inst.id) });
        emitted.add(inst.id);
        progress = true;
      }
    }
  }

  // `A faces B`: every instance of A gets the ids of all instances of B (the renderer picks the nearest after the layout is solved)
  const byObjId = new Map(objects.map((o) => [o.id, o]));
  for (const r of facing) {
    const targets = groups.get(r.target).insts.map((i) => i.id);
    for (const inst of groups.get(r.subj).insts) { const o = byObjId.get(inst.id); if (o) o.faces = (o.faces || []).concat(targets.filter((t) => t !== inst.id)); }
  }

  const spec = { bands, objects };

  // ------------------------------------------------------------------ verification / relation report
  const instRoot = (g) => [...new Set(g.insts.map((i) => rootByInst.get(rootInstOf(i))))];
  const mean = (arr, f) => arr.reduce((s, r) => s + r[f], 0) / arr.length;
  const bandIdx = (b) => solid.indexOf(b);
  const markUnsat = (r, why) => { r.status = 'unsatisfied'; r.why = why; note('warn', `could not satisfy "rel ${r.subj} ${r.rel} ${r.target}": ${why}`); };
  for (const r of rels) {
    if (r.status) continue;
    const A = groups.get(r.subj), B = groups.get(r.target);
    if (r.layerTarget) {
      const rr = instRoot(A);
      const tb = bandById.get(r.target);
      const okAll = rr.every((x) => {
        const si = bandIdx(tb), xi = bandIdx(x.band);
        switch (r.rel) {
          case 'on': case 'in': return x.band === tb;
          case 'near': return x.band === tb || Math.abs(xi - si) <= 1 || x.band === standBand;
          case 'above': return xi < si || (si <= 0 && x.band === tb && x.d <= 4.5);
          case 'under': return xi > si || (si === solid.length - 1 && x.band === tb && x.d >= 5.5);
          default: return true;
        }
      });
      if (okAll) r.status = 'satisfied'; else markUnsat(r, 'conflicting placement constraints');
      continue;
    }
    if (r.attach) {
      const ok = r.attachChild.insts.every((i) => i.parent && i.parent.g === r.attachParent);
      if (ok) r.status = 'satisfied'; else markUnsat(r, 'attachment missing');
      continue;
    }
    if (r.approx) { r.status = 'satisfied'; r.why = 'treated as proximity'; continue; }
    const ra = instRoot(A), rb2 = instRoot(B);
    let ok = true;
    switch (r.rel) {
      case 'left_of': ok = mean(ra, 'x') < mean(rb2, 'x'); break;
      case 'right_of': ok = mean(ra, 'x') > mean(rb2, 'x'); break;
      case 'behind': ok = ra.every((a) => rb2.every((b) => (a.band === b.band ? a.d < b.d : bandIdx(a.band) < bandIdx(b.band)))); break;
      case 'in_front_of': ok = ra.every((a) => rb2.every((b) => (a.band === b.band ? a.d > b.d : bandIdx(a.band) > bandIdx(b.band)))); break;
      case 'near': case 'next_to': {
        const lim = r.rel === 'next_to' ? 0.6 : 1.5;
        ok = Math.abs(mean(ra, 'x') - mean(rb2, 'x')) <= halfWU(ra[0]) + halfWU(rb2[0]) + lim + (Math.max(ra.length, rb2.length) - 1) * 0.8;
        break;
      }
      case 'above': ok = ra.every((a) => rb2.every((b) => (a.band === b.band ? a.d < b.d : bandIdx(a.band) < bandIdx(b.band)))); break;
      case 'under': ok = ra.every((a) => rb2.every((b) => (a.band === b.band ? a.d > b.d : bandIdx(a.band) > bandIdx(b.band)))); break;
      default: ok = true;
    }
    if (ok) r.status = 'satisfied'; else markUnsat(r, 'conflicting placement constraints');
  }

  const relations = rels.map((r) => ({ line: `rel ${r.subj} ${r.rel} ${r.target}`, status: r.status || 'dropped', why: r.why || '' }));
  if (graph.none && !graph.objs.length) note('info', 'planner said "none": nothing drawable; rendering the backdrop only');
  else if (!graph.objs.length) note('info', 'no objects in the scene graph');
  // opts.surround: sprite-based surroundings (scene_surround.js) -- the scene's explicit `surround` lines, else the keyword rules
  if (opts.surround) spec.surround = resolveSurround(graph, { vocab: opts.vocab, indoor });
  const meta = { setting: graph.setting, time, weather, indoor, horizon, roles: roleList.map((x) => x.role), v4: v4Mode, priors: !!priors };
  return { spec, notes, relations, meta };
}
