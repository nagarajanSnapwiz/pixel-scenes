// simple_app.js -- the app behind simple.html (scene from a prompt + story mode) and story.html (story -> animation, v5 planner only).
// Moved verbatim out of simple.html's inline script so both pages share ONE implementation. The page picks the mode with
// <body data-mode="story">: story-only boots the v5 planner instead of v4, has no free-prompt form / camera row / bundled-story list /
// developer v5 box (every lookup of those elements is guarded), and shows the parser engine only when /api/parse answers.
import { parseSceneGraph, compileScene, makeSpriteLayerColors, repairSceneGraph, loadVocabPriors } from "./scene_compiler.js";
import { computeFrame, seatFarObjects, FPS } from "./scene_anim.js";
import { requestPersistentStorage } from "./model_cache.js";
import { separateFigureGround } from "./scene_aesthetics.js";
import { NATIVE_W, NATIVE_H, hashString, analyzeSpriteAffordances, resolveBandGeometry, solveSceneLayout, drawSceneBuffer, setSpriteResolver, attachSceneDrag, hitTestSprite, clientToNative, screenBox } from "./scene_render.js";
import { cameraAt, makeParallax, viewKey, resolveCameraTarget, DEFAULT_WORLD_MULT, CAMERA_MODES } from "./scene_camera.js";
import { normalizeStory, storySceneGraph, storyProps, compileTimeline, frameState, actorScreenX, castCaption, castScale, STORY_FPS, storyFromParser, explainParse } from "./scene_story.js";
import { poseFrame, headPoint, iconBitmap } from "./scene_pose.js";
import { parseV5, prepareV5, layoutV5, explainV5, splitSentences, v5Prompt, V5_PLANNER } from "./scene_v5.js";
import { drawBubble } from "./pixel_font.js";
import { surroundKeys, buildSurroundPlan, resolveSurround, laneFromItems, avoidFromItems } from "./scene_surround.js";
import { buildFloorTex } from "./scene_floor.js";
import { buildBitmap, spriteFacing } from "./scene_anim.js";

// ------------------------------------------------------------------------------------------------ configuration
const VARIANT = "l-p1";
const HF_PIXEL_BASE = "https://huggingface.co/AnticPan/mini-pixel-art/resolve/bd954d7888f863e37a6af8846bb523bf6aec214f";   // pinned commit: immutable files, cached with no revalidation
const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.all.min.mjs";
const ORT_WASM_DIR = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const PLANNER_BASE = new URL("../models/", location.href).href;
// planners: v4 plans free prompts, v5 (lazy: loaded on the first typed story) plans stories. Only ONE planner is in memory at a time
// (ensurePlanner terminates the other worker: each holds ~0.5 GB of fp32-folded weights in its wasm heap).
// ?planner=v5 plans free prompts with v5 too (its `surround` lines show in the scene graphs); ?planner=<bundle id> as before.
const V4_ID = "smollm2-scene-v4-fast", V5_ID = "smollm2-scene-v5-fast";
const PLANNER_Q = (new URLSearchParams(location.search).get("planner") || "").replace(/[^a-z0-9_-]/gi, "");
// story.html (<body data-mode="story">): story -> animation only. The v5 planner is the one loaded at boot (no v4), the free-prompt UI is absent.
const STORY_ONLY = document.body.dataset.mode === "story";
const PLANNER_ID = STORY_ONLY ? V5_ID : ({ v4: V4_ID, v5: V5_ID })[PLANNER_Q] || PLANNER_Q || V4_ID;   // the free-prompt planner (story-only: v5)
const STORY_PLANNER_ID = V5_ID;                                                       // the "Write a story" planner (engine "v5")
const EST_PLANNER_BYTES = PLANNER_ID.endsWith("-fast") ? 146.3e6 : 140.5e6, EST_DIFFUSER_BYTES = 35.7e6;   // used for the bar until the servers report real sizes
const ROWS = [   // row 0 greedy, the others sampled; N samples use the first N rows
  { greedy: true },
  { temperature: 0.8, topP: 0.95, seed: 1111 },
  { temperature: 0.8, topP: 0.95, seed: 3333 },
  { temperature: 0.8, topP: 0.95, seed: 31337 }
];
const AESTHETICS = new URLSearchParams(location.search).get("grade") !== "0";   // colour grading (scene_aesthetics.js); ?grade=0 = old colours
const QS = new URLSearchParams(location.search);
// world wider than the view: ?world=<multiple of the 192px view> (1 = the old single screen), ?cam=static|pan|follow, ?fg=0 hides the
// procedural foreground strip (grass tufts / reeds, nearer than the ground; only drawn when the camera can move)
const WORLD_W = Math.round(NATIVE_W * Math.max(1, Math.min(4, Number(QS.get("world")) || DEFAULT_WORLD_MULT)));
// sprite-based surroundings (scene_surround.js: rocks / trees / crystals ... scattered as parallax layers); ?surround=0 = the old backdrop
const SURROUND = QS.get("surround") !== "0";
// sprite-textured ground / floor / wall (scene_floor.js: the declared layer's material sprite tiled in perspective); ?tex=0 = the old flat
// bands. The plan is rebuilt whenever the scene is (a layer sprite arriving triggers that), so it fills in as the sprites come.
const FLOOR_TEX = QS.get("tex") !== "0";
const floorTexOf = (bands) => (FLOOR_TEX ? buildFloorTex(bands, { getSprite: (k) => sprites.get(k) || null }) : null);
const LAYOUT = { sMin: 0.65, sMax: 1.25, maxClamp: 3, integerClamp: true, hierarchyScaleCoupling: true, smartAlphaContact: true, repulsion: true, animateShimmer: true, worldW: WORLD_W, foreground: QS.get("fg") !== "0" };
const hc = navigator.hardwareConcurrency || 4;
const THREADS = self.crossOriginIsolated
  ? { planner: Math.max(1, Number(QS.get("pt")) || Math.min(4, Math.floor(hc / 2))), diffuser: Math.max(1, Number(QS.get("dt")) || Math.min(8, hc - Math.min(4, Math.floor(hc / 2)))) }
  : { planner: 1, diffuser: 1 };   // ?pt= / ?dt= override the split (default: planner = half the cores capped at 4 - single-token decode is memory-bound and gains nothing from more threads; diffuser = the rest, capped at 8)
const $ = (id) => document.getElementById(id);
const setHTML = (id, h) => { const el = $(id); if (el) el.innerHTML = h; };            // (elements a page may not have: story.html has no stats / prompt form)
const clearSel = (id) => { const el = $(id); if (el && el.value) el.value = ""; };
const norm = (s) => String(s || "").trim().toLowerCase();
const now = () => performance.now();
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// number of samples: remembered choice, else 4 on desktop / 1 on phones (coarse pointer or narrow viewport)
const LS_KEY = "pixelScenes.samples";
const isPhone = () => { try { return matchMedia("(pointer: coarse)").matches || innerWidth <= 640; } catch (_) { return innerWidth <= 640; } };
function loadSamples() {
  try { const v = Number(localStorage.getItem(LS_KEY)); if (v >= 1 && v <= 4) return v; } catch (_) { /* storage blocked */ }
  return isPhone() ? 1 : 4;
}
let sampleCount = loadSamples();

// ------------------------------------------------------------------------------------------------ sprites (global, keyed by caption)
const sprites = new Map();      // caption -> analysed sprite (shared by all scenes and all runs)
const inflight = new Map();     // caption -> t requested
setSpriteResolver((obj, variant, key) => sprites.get(key) || null);
// engine facade for makeSpriteLayerColors: a layer sprite is just another caption of the shared set
const layerEngine = {
  session: true,
  async generateSprite(_variant, words) {
    const s = sprites.get(norm(words));
    if (!s) throw new Error("layer sprite pending");
    return s;
  }
};
let vocabSet = null, priors = null;
const run = { id: 0, t0: 0, phase: "idle", rowsDone: 0, requested: 0, newlyDiffused: 0, reused: 0, prefetchOnly: 0, plannerMsg: null, scenes: [], gen: null, barMax: 0, diffusedKeys: new Set(), pre: new Set() };   // (diffusedKeys / pre: sprites may arrive outside a prompt run, in story mode)
let diffuser = null, planner = null;
const ready = { planner: false, diffuser: false };
let priorTokens = 70;           // running mean of tokens per finished plan (estimates the total for the progress bar)

// ------------------------------------------------------------------------------------------------ scene cards
const grid = $("grid");
let scenes = [];
let expanded = null;            // the scene currently shown large (grid takeover)

// Integer pixel scaling: each canvas is shown at a whole multiple of the 192x128 native size in DEVICE pixels, so every scene pixel
// is the same k x k block of screen pixels (non-integer CSS scaling makes some pixels 1 device pixel wider than others, which reads
// as blur / shimmer). The canvas takes the largest multiple that fits the space CSS gives it, centred.
const fitObserver = typeof ResizeObserver !== "undefined" ? new ResizeObserver((entries) => { for (const e of entries) fitCanvas(e.target.querySelector("canvas.scene")); }) : null;
function fitCanvas(c) {
  if (!c) return;
  c.style.width = "";
  const avail = c.getBoundingClientRect().width;
  if (!avail) return;
  const dpr = window.devicePixelRatio || 1;
  const k = Math.max(1, Math.floor((avail * dpr + 0.01) / NATIVE_W));
  c.style.width = `${(k * NATIVE_W) / dpr}px`;
}
window.addEventListener("resize", () => { for (const sc of scenes) fitCanvas(sc.canvas); });

function createScene(i) {
  const card = document.createElement("div");
  card.className = "card";
  const title = i === 0 ? "Plan 1 - greedy" : `Plan ${i + 1} - sampled (seed ${ROWS[i].seed})`;
  card.innerHTML = `<div class="hd"><h2></h2><div class="acts"><button type="button" class="sec small bEdit">Edit</button><button type="button" class="sec small bExp">Expand</button></div></div>` +
    `<canvas class="scene" width="${NATIVE_W}" height="${NATIVE_H}"></canvas>` +
    `<div class="status"></div><div class="bar"><i></i></div><pre class="live"></pre>` +
    `<div class="edit"><textarea spellcheck="false" autocapitalize="off" autocomplete="off" aria-label="Scene graph"></textarea>` +
    `<div class="btns"><button type="button" class="small bApply">Apply</button><button type="button" class="sec small bReset">Reset</button><button type="button" class="sec small bDone">Done</button><span class="hint">Ctrl/Cmd+Enter applies. Drag objects on the picture to move them.</span></div>` +
    `<div class="msgs"></div></div>` +
    `<details><summary>scene graph</summary><pre class="graph">-</pre></details>`;
  card.querySelector("h2").textContent = title;
  grid.appendChild(card);
  const q = (sel) => card.querySelector(sel);
  const canvas = q("canvas");
  const sc = {
    i, title, card, canvas, ctx: canvas.getContext("2d"), imageData: new ImageData(NATIVE_W, NATIVE_H),
    h2: q("h2"), statusEl: q(".status"), barEl: q(".bar"), liveEl: q(".live"), preEl: q(".graph"), detailsEl: q("details"), taEl: q("textarea"), msgEl: q(".msgs"),
    bExp: q(".bExp"), bEdit: q(".bEdit"),
    raw: "", genRaw: "", repaired: "", planMs: null, planDone: false, tokens: 0, need: new Set(), refs: 0, spritesMs: null, resolvedBands: [], sortedObjects: [], meta: { time: "day", weather: "clear" },
    spec: null, compileSeq: 0, dirty: true, lastTick: -1, frame: null, frameFor: null, notes: [], shown: false,
    editing: false, taDirty: false, overrides: new Map(), hoverId: null, dead: false
  };
  if (fitObserver) fitObserver.observe(card);
  sc.drag = attachSceneDrag(canvas, {
    enabled: () => sc.editing,
    getObjects: () => sc.sortedObjects,
    getRaw: (id) => (sc.spec && sc.spec.objects.find((o) => String(o.id) === id)) || null,
    getWorld: () => ({ worldW: WORLD_W, camX: sc.camX || 0, resolvedBands: sc.resolvedBands }),
    onStart: (it) => { sc.hoverId = it.id; sc.dirty = true; },
    onMove: (it, raw, fields) => {    // remember the move by object id so it survives re-compiles of the same scene graph
      const ov = sc.overrides.get(raw.id) || { prompt: raw.prompt, f: {} };
      for (const k of fields) ov.f[k] = raw[k];
      sc.overrides.set(raw.id, ov);
      layoutScene(sc); updateTitle(sc);
    },
    onHover: (it) => { sc.hoverId = it ? it.id : null; sc.dirty = true; },
    onEnd: () => { sc.hoverId = null; sc.dirty = true; }
  });
  attachCameraPan(sc);
  sc.bExp.onclick = () => (expanded === sc ? closeCard() : openCard(sc, false));
  sc.bEdit.onclick = () => openCard(sc, true);
  q(".bApply").onclick = () => applyEdit(sc);
  q(".bReset").onclick = () => resetEdit(sc);
  q(".bDone").onclick = () => closeCard();
  sc.taEl.addEventListener("input", () => { sc.taDirty = true; });
  sc.taEl.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); applyEdit(sc); } });
  updateTitle(sc);
  return sc;
}

function updateTitle(sc) {
  const edited = sc.overrides.size > 0 || (sc.genRaw && sc.raw !== sc.genRaw);
  sc.h2.textContent = sc.title + (edited ? " - edited" : "");
}

function setStatus(sc) {
  const have = [...sc.need].filter((k) => sprites.has(k)).length;
  const f = (ms) => (ms == null ? "-" : (ms / 1000).toFixed(2) + "s");
  const g = run.gen;
  let head, frac = null;
  if (!sc.planDone) {
    const E = estTokens();
    head = sc.tokens ? `Planning… ${sc.tokens}/~${E} tokens` : "Planning… reading the prompt";
    frac = Math.min(0.97, sc.tokens / E);
  } else if (have < sc.need.size) { head = `Diffusing sprites ${have}/${sc.need.size}`; frac = have / sc.need.size; }
  else head = "complete";
  const total = sc.planDone && have === sc.need.size ? f(Math.max(sc.planMs || 0, sc.spritesMs || 0)) : "-";
  sc.statusEl.innerHTML = frac == null ? `<b>${head}</b><br>plan ${f(sc.planMs)} - sprites ${f(sc.spritesMs)} - total ${total} - ${have}/${sc.need.size} sprites`
    : `<b>${head}</b>`;
  sc.barEl.classList.toggle("off", frac == null);
  if (frac != null) sc.barEl.firstElementChild.style.width = Math.round(frac * 100) + "%";
  if (sc.editing) renderEditMsgs(sc);
}

function showSummary(final) {
  const refs = scenes.reduce((a, s) => a + s.refs, 0);
  const uniq = new Set(scenes.flatMap((s) => [...s.need])).size;
  const m = run.plannerMsg;
  const t = (ms) => (ms / 1000).toFixed(2) + "s";
  const planTxt = (m ? `planner: ONE batched generate (${scenes.length} row${scenes.length > 1 ? "s" : ""}) ${t(m.ms)} (${m.steps} steps, prefill ${m.msPrefill} ms, decode ${m.msDecode} ms)` : "planner: running") +
    (run.firstEnqueueMs != null ? `; first caption queued at ${t(run.firstEnqueueMs)}` : "") + (run.firstSpriteMs != null ? `, first sprite back at ${t(run.firstSpriteMs)}` : "");
  setHTML("summary", `<b>${uniq}</b> unique sprites for <b>${refs}</b> sprite references (${refs ? Math.round((1 - uniq / refs) * 100) : 0}% shared); ` +
    `diffused this run: <b>${run.newlyDiffused}</b> (reused from cache: ${run.reused}; prefetched but unused: ${run.prefetchOnly})<br>${planTxt}` +
    (final ? `<br>all done in <b>${t(final)}</b>` : "") + `<br>${cacheTxt()}`);
}
// model files: how many came from the browser cache on this page load, and whether the browser promised not to evict them
let storageInfo = null;
requestPersistentStorage().then((x) => { storageInfo = x; }).catch(() => {});
function cacheTxt() {
  const cs = [load.plan.info && load.plan.info.cache, load.diff.info && load.diff.info.cache].filter(Boolean);
  if (!cs.length) return "";
  const hits = cs.reduce((a, c) => a + c.hits, 0), n = cs.reduce((a, c) => a + c.hits + c.misses, 0), mb = cs.reduce((a, c) => a + c.netBytes, 0) / 1e6;
  const errs = cs.flatMap((c) => c.errors || []);
  return `model files: <b>${hits}/${n}</b> from browser cache, ${mb.toFixed(1)} MB downloaded` +
    (storageInfo ? `; storage ${storageInfo.persisted ? "persistent" : "best-effort (browser may evict)"}, ${storageInfo.usageMB} / ${storageInfo.quotaMB} MB` : "") +
    (errs.length ? `; <span style="color:var(--err)">cache: ${esc(errs.join("; "))}</span>` : "");
}

// ------------------------------------------------------------------------------------------------ overall progress (planning + diffusion in one bar)
function estTokens() {
  const g = run.gen;
  if (!g) return Math.round(priorTokens);
  const fin = g.tokens.filter((_, i) => g.done[i]);
  let E = fin.length ? fin.reduce((a, b) => a + b, 0) / fin.length : priorTokens;
  E = Math.max(E, Math.max(...g.tokens) + 5);
  return Math.min(Math.max(g.max, 1), Math.ceil(E / 5) * 5);
}
function paintProgress() {
  const el = $("progress");
  if (!el) return;
  if (run.phase === "idle") { el.hidden = true; return; }
  el.hidden = false;
  const req = run.requested, dn = Math.min(run.newlyDiffused, req || run.newlyDiffused);
  let text, pct;
  if (run.phase === "done") {
    text = `Done in ${(run.totalMs / 1000).toFixed(1)}s · ${run.newlyDiffused} sprite${run.newlyDiffused === 1 ? "" : "s"} diffused`;
    pct = 100;
  } else {
    const g = run.gen, E = estTokens();
    const planFrac = run.phase === "planning" ? (g ? g.tokens.reduce((a, t, i) => a + (g.done[i] ? 1 : Math.min(0.97, t / E)), 0) / g.tokens.length : 0) : 1;
    const diffFrac = req ? dn / req : run.phase === "planned" ? 1 : 0;
    if (run.phase === "planning" && run.plannerLoad) text = `Loading the ${PLANNER_ID === V5_ID ? "v5" : "v4"} planner… ${mb(run.plannerLoad.l)} / ${mb(run.plannerLoad.t)} MB`;
    else if (run.phase === "planning") {
      const tok = g ? Math.max(...g.tokens) : 0;
      text = (tok ? `Planning… ${tok}/~${E} tokens` : "Planning… reading the prompt") + (req ? ` · sprites ${dn}/${req}` : "");
    } else text = `Diffusing sprites ${dn}/${req}`;
    pct = Math.min(99, Math.round((0.6 * planFrac + 0.4 * diffFrac) * 100));
    pct = run.barMax = Math.max(run.barMax, pct);
  }
  el.classList.toggle("done", run.phase === "done");
  el.setAttribute("aria-valuenow", pct);
  if ($("ptext").textContent !== text) $("ptext").textContent = text;
  $("pbar").style.width = pct + "%";
}

// ------------------------------------------------------------------------------------------------ queueing sprites
function enqueue(caption, variant = null) {   // variant: { key, caption, seed } of a surround sprite (a second seed of a caption has its own key)
  const key = norm(variant ? variant.key : caption);
  if (!key) return false;
  if (sprites.has(key)) { return false; }
  if (inflight.has(key)) return false;
  inflight.set(key, now());
  if (run.firstEnqueueMs == null) run.firstEnqueueMs = now() - run.t0;
  run.requested++;
  diffuser.postMessage({ type: "diffuse", items: [variant ? { key, caption: norm(variant.caption), seed: variant.seed } : { key, caption: key, seed: hashString(key) }] });
  paintProgress();
  return true;
}

// streamed plan text (lines completed so far) -> captions: repair exactly as the final compile does, then take obj captions and layer words
function prefetchFromText(text) {
  try {
    const rep = repairSceneGraph(text, { vocab: vocabSet });
    const g = parseSceneGraph(rep.text);
    for (const o of g.objs) enqueue(o.caption);
    for (const l of g.layers) enqueue(l.words);
    if (SURROUND && g.layers.length > 0) for (const v of surroundKeys(resolveSurround(g, { vocab: vocabSet }))) enqueue(v.caption, v);
  } catch (_) { /* prefetch is best effort; the final compile enumerates the exact set */ }
}

// ------------------------------------------------------------------------------------------------ compile + layout of one scene
function layoutScene(sc) {
  sc.resolvedBands = resolveBandGeometry(sc.spec.bands);
  sc.sortedObjects = seatFarObjects(solveSceneLayout(sc.spec, sc.resolvedBands, LAYOUT, VARIANT), NATIVE_W);
  sc.par = makeParallax(sc.resolvedBands, WORLD_W);
  sc.followId = resolveCameraTarget(sc.spec.objects, sc.sortedObjects);
  sc.surroundPlan = SURROUND && sc.spec.surround ? buildSurroundPlan(sc.spec.surround, { resolvedBands: sc.resolvedBands, worldW: WORLD_W, seed: 1, time: sc.meta.time,
    lane: laneFromItems(sc.sortedObjects, sc.par), avoid: avoidFromItems(sc.sortedObjects), getSprite: (k) => sprites.get(k) || null }) : null;
  sc.floorTex = floorTexOf(sc.resolvedBands);
  // figure / ground: a band too close in lightness to the (real) sprites standing on it is shifted away from them
  if (AESTHETICS) separateFigureGround(sc.resolvedBands, sc.sortedObjects, (it) => sprites.has(norm(it.prompt)));
  // stable impression: when the layer colours change after the scene is already on screen, cross-fade instead of snapping
  const key = sc.resolvedBands.map((b) => `${b.id}:${b.c0}:${b.c1}`).join("|");
  if (sc.shown && sc.bandKey && key !== sc.bandKey) sc.fade = { from: new Uint8ClampedArray(sc.imageData.data), t0: now() };
  sc.bandKey = key;
  sc.dirty = true;
}
const FADE_MS = 450, LAYER_WAIT_MS = 2500;

async function buildScene(sc) {
  const seq = ++sc.compileSeq;
  const asked = new Set();
  const inner = makeSpriteLayerColors(layerEngine, { variant: VARIANT });
  const getLayerColors = async (words, role, time, weather) => { asked.add(norm(words)); return inner(words, role, time, weather); };
  const res = await compileScene(sc.raw, { seed: 1, repair: true, vocab: vocabSet, spec: "v4", priors, getLayerColors, aesthetics: AESTHETICS, surround: SURROUND });
  if (seq !== sc.compileSeq || sc.dead) return;
  sc.spec = res.spec; sc.meta = { time: res.meta.time || "day", weather: res.meta.weather || "clear" }; sc.notes = res.notes;
  // manual drags are keyed by object id; they apply while the id still names the same caption, and are dropped once the text changed it
  for (const [id, ov] of [...sc.overrides]) {
    const o = res.spec.objects.find((x) => String(x.id) === id);
    if (!o || o.prompt !== ov.prompt) sc.overrides.delete(id); else Object.assign(o, ov.f);
  }
  sc.layerKeys = [...asked];
  const need = new Set(asked);
  let refs = asked.size;
  const objLines = new Set();
  for (const o of res.spec.objects) { need.add(norm(o.prompt)); objLines.add(norm(o.prompt)); }
  refs += objLines.size;
  const surVariants = SURROUND && res.spec.surround ? surroundKeys(res.spec.surround) : [];
  for (const v of surVariants) need.add(v.key);
  refs += surVariants.length;
  sc.need = need; sc.refs = refs;
  const repaired = res.meta.repairedText != null ? res.meta.repairedText : sc.raw;
  if (sc.repaired !== repaired) { sc.repaired = repaired; sc.preEl.textContent = repaired || "none"; }
  layoutScene(sc);
  updateTitle(sc);
  for (const v of surVariants) enqueue(v.caption, v);   // surround sprites (own seeds) first: the plain enqueue below would use the key as caption
  for (const k of need) enqueue(k);   // exact set (also layer words the compiler inferred, which streaming could not know)
}

function scheduleRebuild(sc) {
  if (sc.rebuildTimer) return;
  sc.rebuildTimer = setTimeout(async () => { sc.rebuildTimer = null; if (sc.planDone && !sc.dead) { await buildScene(sc); setStatus(sc); } }, 40);
}

function allDone() {
  return run.phase === "planned" && scenes.every((s) => s.planDone && [...s.need].every((k) => sprites.has(k)));
}
function maybeFinish() {
  if (run.phase === "planned" && allDone()) {
    run.phase = "done";
    run.totalMs = now() - run.t0;
    const used = new Set(scenes.flatMap((s) => [...s.need]));
    run.prefetchOnly = [...run.diffusedKeys].filter((k) => !used.has(k)).length;
    run.reused = [...used].filter((k) => run.pre.has(k)).length;
    showSummary(run.totalMs);
    paintProgress();
    setControls(true);
  }
}
function setControls(on) {
  if (!$("form")) return;
  $("go").disabled = !on; $("prompt").disabled = !on;
  for (const b of $("seg").querySelectorAll("button")) b.disabled = !on;
}

// ------------------------------------------------------------------------------------------------ worker events
function onDiffuserMsg(e) {
  const m = e.data;
  if (m.type === "sprite") {
    const rgba = new Uint8ClampedArray(m.rgba);
    sprites.set(m.key, { ...analyzeSpriteAffordances(rgba), source: `ONNX (${VARIANT})`, oov: m.oov || [] });
    inflight.delete(m.key);
    run.newlyDiffused++;
    if (run.firstSpriteMs == null) run.firstSpriteMs = now() - run.t0;
    run.diffusedKeys.add(m.key);
    storySpriteArrived();
    const t = now() - run.t0;
    for (const sc of scenes) {
      if (!sc.need.has(m.key)) continue;
      if ([...sc.need].every((k) => sprites.has(k))) sc.spritesMs = t;
      if (sc.planDone) scheduleRebuild(sc);
      setStatus(sc);
    }
    showSummary();
    paintProgress();
    maybeFinish();
  } else if (m.type === "error") {
    for (const k of m.keys || []) inflight.delete(k);   // (so a later request asks again)
    setHTML("summary", `<b style="color:var(--err)">diffuser error: ${esc(m.message)}</b>`);
    failSpriteWaiters("the sprite model failed: " + m.message);
  }
}

async function onRow(m) {
  const sc = scenes[m.row];
  if (!sc || sc.dead) return;
  sc.raw = m.text;
  if (!m.done) { prefetchFromText(m.text); return; }
  prefetchFromText(m.text);
  sc.genRaw = m.text;
  sc.planMs = m.ms; sc.planDone = true; sc.planDoneAt = now();
  await buildScene(sc);
  const t = now() - run.t0;
  if ([...sc.need].every((k) => sprites.has(k))) sc.spritesMs = t;
  setStatus(sc);
  run.rowsDone++;
  paintProgress();
  maybeFinish();
}

function onGen(m) {   // token progress + the plan text so far, ~10 messages/s
  run.gen = m;
  scenes.forEach((sc, i) => {
    if (sc.planDone) return;
    sc.tokens = m.tokens[i] || 0;
    if (m.texts[i] && sc.liveEl.textContent !== m.texts[i]) { sc.liveEl.textContent = m.texts[i]; sc.liveEl.scrollTop = sc.liveEl.scrollHeight; }
    setStatus(sc);
  });
  paintProgress();
}

function onPlannerRun(m) {
  if (m.type === "gen") onGen(m);
  else if (m.type === "row") onRow(m);
  else if (m.type === "done") {
    run.plannerMsg = m; run.phase = "planned";
    const toks = m.nTokens.filter((n) => n > 0);
    if (toks.length) priorTokens = toks.reduce((a, b) => a + b, 0) / toks.length;
    showSummary(); paintProgress();
    // rows may all be compiled already; wait for the row handlers (async) before declaring completion
    setTimeout(maybeFinish, 0);
    const wait = () => { if (run.rowsDone >= scenes.length) maybeFinish(); else setTimeout(wait, 20); };
    wait();
  } else if (m.type === "error") {
    setHTML("summary", `<b style="color:var(--err)">planner error: ${esc(m.message)}</b>`);
    run.phase = "idle"; paintProgress();
    setControls(true);
  }
}

// ------------------------------------------------------------------------------------------------ generate
async function generate(prompt) {
  prompt = prompt.trim();
  if (!prompt || !ready.diffuser || (!ready.planner && plannerSlot.id === PLANNER_ID)) return;
  exitStory();
  closeCard();
  setControls(false);
  for (const sc of scenes) { sc.dead = true; clearTimeout(sc.rebuildTimer); sc.drag.detach(); }
  grid.innerHTML = "";
  const n = sampleCount;
  grid.className = `grid n${n}`;
  Object.assign(run, { id: run.id + 1, t0: now(), phase: "planning", rowsDone: 0, requested: 0, newlyDiffused: 0, reused: 0, prefetchOnly: 0, plannerMsg: null, totalMs: null, firstEnqueueMs: null, firstSpriteMs: null, diffusedKeys: new Set(), prompt, pre: new Set(sprites.keys()), gen: null, barMax: 0, n });
  scenes = run.scenes = Array.from({ length: n }, (_, i) => createScene(i));
  for (const sc of scenes) setStatus(sc);
  showSummary(); paintProgress();
  const myRun = run.id;
  if (plannerSlot.id !== PLANNER_ID || !plannerSlot.ready) {   // the story planner (v5) is loaded: swap back (it is terminated)
    try {
      await ensurePlanner(PLANNER_ID, (l, t) => { if (run.id === myRun) { run.plannerLoad = { l, t }; paintProgress(); } });
    } catch (err) {
      if (run.id === myRun) { if (!/superseded/.test(err.message)) setHTML("summary", `<b style="color:var(--err)">planner error: ${esc(err.message || err)}</b>`); abandonPromptRun(); }
      return;
    }
    run.plannerLoad = null;
    if (run.id !== myRun) return;
  }
  plannerRequest({ prompt, rows: ROWS.slice(0, n), maxNewTokens: PLANNER_ID === V5_ID ? V5_PLANNER.maxNewScene : undefined }, onPlannerRun, () => { if (run.id === myRun) abandonPromptRun(); });
}
// a prompt run that will never finish (its planner was swapped out for a story): back to idle, controls on
function abandonPromptRun() {
  if (run.phase !== "planning" && run.phase !== "planned") return;
  run.phase = "idle"; run.plannerLoad = null;
  paintProgress(); setControls(true);
}
if ($("form")) $("form").addEventListener("submit", (e) => { e.preventDefault(); generate($("prompt").value); });

// samples control
function paintSeg() { if ($("seg")) for (const b of $("seg").querySelectorAll("button")) b.setAttribute("aria-pressed", String(Number(b.dataset.n) === sampleCount)); }
if ($("seg")) for (let n = 1; n <= 4; n++) {
  const b = document.createElement("button");
  b.type = "button"; b.dataset.n = n; b.textContent = n; b.setAttribute("aria-label", `${n} sample${n > 1 ? "s" : ""}`);
  b.onclick = () => { sampleCount = n; try { localStorage.setItem(LS_KEY, String(n)); } catch (_) { /* storage blocked */ } paintSeg(); };
  $("seg").appendChild(b);
}
paintSeg();

// ------------------------------------------------------------------------------------------------ expand / edit
function openCard(sc, edit) {
  if (!sc.shown) return;
  if (expanded && expanded !== sc) closeCard();
  expanded = sc;
  grid.classList.add("has-exp");
  sc.card.classList.add("expanded");
  sc.bExp.textContent = "Close";
  if (edit && !sc.editing) {
    sc.editing = true; sc.taDirty = false;
    sc.editCamX = Number.isFinite(sc.camX) ? sc.camX : null;
    sc.taEl.value = sc.repaired || sc.raw;
    sc.card.classList.add("editing");
    renderEditMsgs(sc);
  }
  sc.drag();
  sc.dirty = true;
  sc.card.scrollIntoView({ block: "start" });
}
function closeCard() {
  const sc = expanded;
  if (!sc) return;
  if (sc.editing && sc.taDirty) applyEdit(sc);   // Done keeps what was typed
  sc.editing = false; sc.hoverId = null;
  sc.card.classList.remove("editing", "expanded");
  sc.bExp.textContent = "Expand";
  sc.drag();
  grid.classList.remove("has-exp");
  expanded = null;
  sc.dirty = true;
  sc.card.scrollIntoView({ block: "nearest" });
}
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && expanded) closeCard(); });

async function applyEdit(sc) {
  sc.raw = sc.taEl.value;
  sc.taDirty = false;
  await buildScene(sc);   // repairs the text, compiles, re-applies drags by object id, and queues any NEW captions for the diffuser (global dedup)
  setStatus(sc);
}
async function resetEdit(sc) {
  sc.raw = sc.genRaw; sc.overrides.clear(); sc.taDirty = false;
  await buildScene(sc);
  sc.taEl.value = sc.repaired || sc.raw;
  setStatus(sc);
}
function renderEditMsgs(sc) {
  const rows = sc.notes.filter((n) => n.level === "warn" || /^repair:/.test(n.text)).slice(0, 12);
  const pend = [...sc.need].filter((k) => !sprites.has(k)).length;
  const html = rows.map((n) => `<div class="${n.level === "warn" ? (/internal error|line \d+/.test(n.text) ? "err" : "warn") : ""}">${esc(n.text)}</div>`).join("") +
    (pend ? `<div>diffusing ${pend} new sprite${pend > 1 ? "s" : ""}…</div>` : "") +
    (sc.overrides.size ? `<div>${sc.overrides.size} moved object${sc.overrides.size > 1 ? "s" : ""} (Reset clears)</div>` : "");
  if (sc.msgEl.innerHTML !== html) sc.msgEl.innerHTML = html;
}

// ------------------------------------------------------------------------------------------------ render loop (one shared clock)
const clock = { tick: 0, acc: 0, last: null };
// ------------------------------------------------------------------------------------------------ camera (scene_camera.js)
// One mode for all cards. pan: slow eased ping-pong over the world (same for every card); follow: tracks the scene's walking / first
// object; static: a fixed x (arrow keys and dragging the picture set it). The camera is evaluated at the fractional tick so a pan
// scrolls smoothly between animation ticks; a card is redrawn only when one of its layers actually moves by a whole pixel.
const cam = { mode: CAMERA_MODES.includes(QS.get("cam")) ? QS.get("cam") : (WORLD_W > NATIVE_W ? "pan" : "static"), x: (WORLD_W - NATIVE_W) / 2 };
function cameraFor(sc, t) {
  if (WORLD_W <= NATIVE_W) return 0;
  if (cam.mode === "static") return cam.x;
  if (sc.editing && Number.isFinite(sc.editCamX)) return sc.editCamX;   // a moving camera holds still while the card is being edited
  return cameraAt({ worldW: WORLD_W, resolvedBands: sc.resolvedBands, items: sc.sortedObjects, par: sc.par }, t, { mode: cam.mode, target: sc.followId, x: cam.x, fps: FPS }).x;
}
function setCamera(mode, x) {
  if (mode === "static" && cam.mode !== "static" && !Number.isFinite(x)) {   // freeze where the camera is now
    const sc = expanded || scenes.find((s) => s.shown);
    if (sc && Number.isFinite(sc.camX)) cam.x = sc.camX;
  }
  if (Number.isFinite(x)) cam.x = Math.max(0, Math.min(WORLD_W - NATIVE_W, x));
  if (CAMERA_MODES.includes(mode)) cam.mode = mode;
  paintCamSeg();
}
function paintCamSeg() { if ($("camseg")) for (const b of $("camseg").querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.mode === cam.mode)); }
if ($("camseg")) for (const m of CAMERA_MODES) {
  const b = document.createElement("button");
  b.type = "button"; b.dataset.mode = m; b.textContent = m; b.onclick = () => setCamera(m);
  $("camseg").appendChild(b);
}
paintCamSeg();
if (!$("camrow")) { /* story-only page: story scenes move their own camera */ }
else if (WORLD_W <= NATIVE_W) $("camrow").hidden = true;
else $("camhint").textContent = `world ${WORLD_W}px (${(WORLD_W / NATIVE_W).toFixed(1)}x the view) - arrow keys or drag the picture to look around`;
document.addEventListener("keydown", (e) => {
  if (WORLD_W <= NATIVE_W || (e.key !== "ArrowLeft" && e.key !== "ArrowRight") || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
  e.preventDefault();
  setCamera("static");
  setCamera("static", cam.x + (e.key === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 48 : 12));
});
// drag the picture to pan (outside edit mode, or in edit mode on empty ground): native px of drag = px of the nearest ground rows
function attachCameraPan(sc) {
  const cv = sc.canvas;
  let p = null;
  cv.classList.toggle("pannable", WORLD_W > NATIVE_W);
  cv.addEventListener("pointerdown", (e) => {
    if (WORLD_W <= NATIVE_W || !sc.shown) return;
    const { nx, ny } = clientToNative(cv, e.clientX, e.clientY);
    if (sc.editing && hitTestSprite(sc.sortedObjects, nx, ny, sc.camX || 0)) return;   // object drag wins
    p = { id: e.pointerId, nx, x0: null };
    try { cv.setPointerCapture(e.pointerId); } catch (_) { /* synthetic events */ }
  });
  cv.addEventListener("pointermove", (e) => {
    if (!p || e.pointerId !== p.id) return;
    const { nx } = clientToNative(cv, e.clientX, e.clientY);
    if (p.x0 === null) {   // a plain click does not stop a pan; the first real move takes the camera over
      if (Math.abs(nx - p.nx) < 1.5) return;
      setCamera("static"); p.x0 = cam.x; p.nx = nx;
    }
    setCamera("static", p.x0 - (nx - p.nx));
  });
  const end = (e) => { if (p && e.pointerId === p.id) p = null; };
  cv.addEventListener("pointerup", end);
  cv.addEventListener("pointercancel", end);
}

function frameLoop(ts) {
  if (story) { storyFrame(ts); requestAnimationFrame(frameLoop); return; }
  if (clock.last !== null) { clock.acc += Math.min(0.25, (ts - clock.last) / 1000) * FPS; while (clock.acc >= 1) { clock.tick++; clock.acc -= 1; } }
  clock.last = ts;
  const tf = clock.tick + clock.acc;
  for (const sc of scenes) {
    if (expanded && expanded !== sc) continue;   // hidden cards stay frozen
    if (!sc.sortedObjects.length && !sc.resolvedBands.length) continue;
    const camX = sc.par ? cameraFor(sc, tf) : 0;
    const vk = sc.par ? viewKey(sc.par, camX) : 0;
    if (!sc.dirty && sc.lastTick === clock.tick && sc.viewKey === vk) continue;
    // first reveal waits for the scene's layer sprites (their colours set the backdrop), so the picture does not repaint in new
    // colours a moment after it appears; a slow sprite cannot hold it back for more than LAYER_WAIT_MS after the plan finished
    if (!sc.shown && AESTHETICS && !(sc.planDone && (sc.layerKeys || []).every((k) => sprites.has(k))) && !(sc.planDoneAt && now() - sc.planDoneAt > LAYER_WAIT_MS)) continue;
    if (sc.frameFor !== sc.sortedObjects || sc.lastTick !== clock.tick) {
      sc.frame = computeFrame(sc.sortedObjects, clock.tick, { time: sc.meta.time, W: NATIVE_W });
      sc.frameFor = sc.sortedObjects;
    }
    drawSceneBuffer(sc.imageData.data, { resolvedBands: sc.resolvedBands, sortedObjects: sc.sortedObjects, frame: sc.frame, weather: sc.meta.weather, seed: 1, worldW: WORLD_W, camera: { x: camX, y: 0 }, surround: sc.surroundPlan, floorTex: sc.floorTex }, clock.tick, LAYOUT);
    sc.camX = camX; sc.viewKey = vk;
    if (sc.fade) {   // linear cross-fade from the last frame shown before the colour change
      const t = (now() - sc.fade.t0) / FADE_MS;
      if (t >= 1) sc.fade = null;
      else { const d = sc.imageData.data, f = sc.fade.from, a = t * t * (3 - 2 * t); for (let i = 0; i < d.length; i += 4) { d[i] = f[i] + (d[i] - f[i]) * a; d[i + 1] = f[i + 1] + (d[i + 1] - f[i + 1]) * a; d[i + 2] = f[i + 2] + (d[i + 2] - f[i + 2]) * a; } }
    }
    sc.ctx.putImageData(sc.imageData, 0, 0);
    if (sc.editing && sc.hoverId) {   // outline of the grabbed / hovered object
      const it = sc.sortedObjects.find((o) => o.id === sc.hoverId);
      if (it) { const bx = screenBox(it, camX); sc.ctx.strokeStyle = "#ffd84a"; sc.ctx.lineWidth = 1; sc.ctx.strokeRect(bx.x - 0.5, bx.y - 0.5, bx.w + 1, bx.h + 1); }
    }
    if (!sc.shown) { sc.shown = true; sc.card.classList.add("has-canvas"); sc.detailsEl.open = false; fitCanvas(sc.canvas); }   // first render exists: swap the skeleton for the canvas
    sc.lastTick = clock.tick; sc.dirty = !!sc.fade;
  }
  requestAnimationFrame(frameLoop);
}
requestAnimationFrame(frameLoop);

// ------------------------------------------------------------------------------------------------ story mode (scene_story.js)
// ?story=<name> (or the Story dropdown) plays a bundled beat script from stories/<name>.json: each story scene becomes a scene graph
// written directly from place / time / cast (no planner), compiled like any other scene; the cast is driven by the deterministic beat
// timeline (compileTimeline) and posed by scene_pose.js operators. The story clock runs at STORY_FPS; positions and the camera are
// interpolated between ticks, poses step per tick. Free-prompt mode is untouched: generating a prompt leaves story mode.
const STORY_LOOP = QS.get("loop") !== "0";
const SCENE_FADE = 5;
let story = null, storySeq = 0;
let diffuserReadyResolve;
const diffuserReady = new Promise((r) => { diffuserReadyResolve = r; });
const spriteWaiters = new Set();
// a story waits for its sprites; a diffuser error (or a worker crash) rejects every wait, so the story card shows the error instead of an
// empty picture forever
function waitSprites(keys, onProgress) {
  return new Promise((resolve, reject) => {
    const check = (failMsg) => {
      if (failMsg) { spriteWaiters.delete(check); reject(new Error(failMsg)); return true; }
      if (onProgress) onProgress(keys.filter((k) => sprites.has(k)).length, keys.length);
      if (keys.every((k) => sprites.has(k))) { spriteWaiters.delete(check); resolve(); return true; }
      return false;
    };
    if (!check()) spriteWaiters.add(check);
  });
}
function failSpriteWaiters(msg) { for (const w of [...spriteWaiters]) w(msg); }
// the story waits for the sprite model to load: an init error / crash ends the wait with the message
function waitDiffuser() {
  if (ready.diffuser) return Promise.resolve();
  if (load.diff.err) return Promise.reject(new Error("the sprite model failed to load: " + load.diff.err));
  return new Promise((resolve, reject) => { diffuserReady.then(resolve); diffuserFailWaiters.add(reject); });
}
const diffuserFailWaiters = new Set();
function failDiffuserWaiters(msg) { for (const r of [...diffuserFailWaiters]) r(new Error("the sprite model failed to load: " + msg)); diffuserFailWaiters.clear(); }
function storySpriteArrived() { for (const w of [...spriteWaiters]) w(); refreshStorySurround(); }
function planStorySurround(scn) {
  scn.surroundPlan = buildSurroundPlan(scn.surround, { resolvedBands: scn.resolvedBands, worldW: scn.worldW, seed: 1, time: scn.meta.time, lane: scn.lane,
    avoid: avoidFromItems(scn.props), getSprite: (k) => sprites.get(k) || null });
}
function refreshStorySurround() {   // a surround (or layer) sprite arrived: re-plan the story scenes that were still missing some
  if (!story) return;
  for (const scn of story.scenes) {
    if (scn.surroundPlan && scn.surroundPlan.missing) { planStorySurround(scn); story.dirty = true; }
    if (scn.floorTex && scn.floorTex.missing) { scn.floorTex = floorTexOf(scn.resolvedBands); story.dirty = true; }
  }
}

async function loadStoryIndex() {
  if (!$("storySel")) return;
  try {
    const r = await fetch("./stories/index.json");
    const idx = await r.json();
    for (const it of idx.stories || []) {
      const o = document.createElement("option");
      o.value = it.name; o.textContent = it.title;
      $("storySel").appendChild(o);
    }
    $("storySel").value = QS.get("story") || "";
  } catch (_) { $("storyrow").hidden = true; }
}
if ($("storySel")) $("storySel").addEventListener("change", () => {
  const name = $("storySel").value;
  const q = new URLSearchParams(location.search);
  if (name) q.set("story", name); else q.delete("story");
  history.replaceState(null, "", `${location.pathname}${q.toString() ? "?" + q : ""}`);
  if (name) openStory(name); else exitStory();
});

function exitStory() {
  if (!story) return;
  abortStoryRequest();
  storySeq++;
  story = null;
  document.body.classList.remove("storymode");
  grid.innerHTML = ""; grid.className = "grid";
  clearSel("storySel");
  const q = new URLSearchParams(location.search);
  if (q.has("story") || q.has("v5gold")) { q.delete("story"); q.delete("v5gold"); history.replaceState(null, "", `${location.pathname}${q.toString() ? "?" + q : ""}`); }
  clearSel("v5Sel");
}

function createStoryCard(title) {
  abortStoryRequest();   // a story still being planned by v5 is superseded
  closeCard();
  for (const sc of scenes) { sc.dead = true; clearTimeout(sc.rebuildTimer); sc.drag.detach(); }
  scenes = [];
  grid.innerHTML = ""; grid.className = "grid n1";
  const card = document.createElement("div");
  card.className = "card story";
  card.innerHTML = `<div class="hd"><h2></h2></div><canvas class="scene" width="${NATIVE_W}" height="${NATIVE_H}"></canvas>` +
    `<div class="subtitle" aria-live="polite"></div>` +
    `<div class="ctl"><button type="button" class="small bPlay" disabled>Pause</button><button type="button" class="sec small bRestart" disabled>Restart</button><span class="meta"></span></div>` +
    `<div class="status"></div><details class="parsed" open hidden><summary>What the parser understood</summary><div class="rep"></div></details>` +
    `<details><summary>story script + scene graphs</summary><pre class="graph">-</pre></details>`;
  card.querySelector("h2").textContent = title;
  grid.appendChild(card);
  if (fitObserver) fitObserver.observe(card);
  const canvas = card.querySelector("canvas");
  fitCanvas(canvas);
  return { card, canvas, ctx: canvas.getContext("2d"), imageData: new ImageData(NATIVE_W, NATIVE_H), subEl: card.querySelector(".subtitle"), metaEl: card.querySelector(".meta"),
    statusEl: card.querySelector(".status"), preEl: card.querySelector(".graph"), bPlay: card.querySelector(".bPlay"), bRestart: card.querySelector(".bRestart"),
    parsedEl: card.querySelector("details.parsed"), repEl: card.querySelector("details.parsed .rep") };
}

async function buildStoryScene(sd, onProgress) {
  const graph = storySceneGraph(sd);
  const castKeys = sd.cast.map((c) => norm(c.caption || castCaption(c.species)));
  let res;
  for (let pass = 0; pass < 4; pass++) {   // compile, diffuse what is missing (layer words colour the bands), compile again
    const asked = new Set();
    const inner = makeSpriteLayerColors(layerEngine, { variant: VARIANT });
    const getLayerColors = async (words, role, time, weather) => { asked.add(norm(words)); return inner(words, role, time, weather); };
    res = await compileScene(graph, { seed: 1, repair: true, vocab: vocabSet, spec: "v4", priors, getLayerColors, aesthetics: AESTHETICS, surround: SURROUND });
    const need = [...new Set([...asked, ...res.spec.objects.map((o) => norm(o.prompt)), ...castKeys])];
    if (need.every((k) => sprites.has(k))) break;
    for (const k of need) enqueue(k);
    await waitSprites(need, onProgress);
  }
  const setup = sd.setup || {};
  const worldW = Math.round(NATIVE_W * Math.max(1, Math.min(4, Number(setup.world) || DEFAULT_WORLD_MULT)));
  const layout = { ...LAYOUT, worldW };
  const castIds = new Set(sd.cast.map((c) => c.id));
  const propDefs = new Map(storyProps(sd).map((p) => [p.id, p]));
  const spec = { ...res.spec, objects: res.spec.objects.filter((o) => !castIds.has(String(o.id))).map((o) => { const p = propDefs.get(String(o.id)); return p ? { ...o, x: p.x ?? o.x, d: p.d ?? o.d } : o; }) };
  const resolvedBands = resolveBandGeometry(spec.bands);
  const props = seatFarObjects(solveSceneLayout(spec, resolvedBands, layout, VARIANT), NATIVE_W);
  const par = makeParallax(resolvedBands, worldW);
  const gb = resolvedBands.find((b) => b.id === "ground" && !b.isOverlay) || [...resolvedBands].reverse().find((b) => !b.isOverlay);
  const cs = setup.cast || {};
  const actors = new Map(), sizes = {};
  for (const c of sd.cast) {
    const caption = c.caption || castCaption(c.species), sprite = sprites.get(norm(caption));
    const scale = Number.isFinite(cs[c.id] && cs[c.id].scale) ? cs[c.id].scale : castScale(c.species);
    const trimW = sprite.trimW * scale, trimH = sprite.trimH * scale;
    // the diffuser draws side views facing left: mirror once so the actor's base bitmap faces +x
    const base = buildBitmap(sprite, trimW, trimH, false, spriteFacing(sprite) < 0);   // normalise to face +x (native facing from the pixels)
    actors.set(c.id, { id: c.id, caption, sprite, scale, trimW, trimH, base, cache: new Map() });
    sizes[c.id] = { w: trimW, h: trimH, scale };
  }
  if (AESTHETICS) separateFigureGround(resolvedBands, [...props, ...[...actors.values()].map((a) => ({ sprite: a.sprite, band: gb, bandIndex: gb.index, isChild: false }))], () => true);
  const actorBand = { ...gb, sink: 0 };   // actors stand ON the ground (contact shadow), the grass does not swallow their feet
  const tl = compileTimeline(sd, { worldW, par, ground: { yTop: gb.yTopPx, yEnd: gb.yEndPx }, sizes });
  const scn = { sd, graph: res.meta.repairedText || graph, meta: { time: res.meta.time || "day", weather: res.meta.weather || "clear" }, resolvedBands, props, par, worldW, layout, gb, actorBand, actors, tl, propFrame: null, propTick: -1, surround: null, surroundPlan: null, floorTex: floorTexOf(resolvedBands) };
  if (SURROUND && res.spec.surround) {   // surround sprites are queued but never waited for: the plan gains them as they arrive (refreshStorySurround)
    let y0 = Infinity, y1 = -Infinity;
    for (const a of tl.actors) for (let k = 0; k < a.y.length; k++) if (a.on[k]) { y0 = Math.min(y0, a.y[k]); y1 = Math.max(y1, a.y[k]); }
    scn.surround = res.spec.surround;
    scn.lane = Number.isFinite(y0) ? { y0: Math.floor(y0) - 3, y1: Math.ceil(y1) + 2 } : null;
    for (const v of surroundKeys(scn.surround)) enqueue(v.caption, v);
    planStorySurround(scn);
  }
  return scn;
}

async function openStory(name) {
  return playStory(async () => {
    const r = await fetch(`./stories/${encodeURIComponent(name)}.json`);
    if (!r.ok) throw new Error(`stories/${name}.json: HTTP ${r.status}`);
    return r.json();
  }, { name });
}
// one story into the story card: getRaw() -> story JSON (a bundled file, or storyFromParser(ir) for a typed story; then `parsed` =
// { ir, text, ms } fills the "What the parser understood" panel)
async function playStory(getRaw, { name = null, parsed = null } = {}) {
  const my = ++storySeq;
  document.body.classList.add("storymode");
  const ui = createStoryCard(parsed ? "Parsing..." : "Loading story...");
  story = { name, ui, ready: false, scenes: [], T: 0, playing: true, offsets: [], total: 0, last: null, endHold: 0, dirty: true, parsed };
  const S = story;
  try {
    const raw = await getRaw();
    const normalize = () => { S.data = normalizeStory(raw, { vocab: vocabSet, priors }); if (parsed) renderParsed(S); };
    normalize();
    ui.card.querySelector("h2").textContent = S.data.title;
    ui.statusEl.textContent = "Loading the sprite model...";
    await waitDiffuser();
    if (my !== storySeq) return;
    normalize();   // again with the sprite model's vocab: unknown species are checked against it
    for (const [i, sd] of S.data.scenes.entries()) {
      S.scenes.push(await buildStoryScene(sd, (k, n) => { if (my === storySeq) ui.statusEl.innerHTML = `<b>Diffusing sprites ${k}/${n}</b> (scene ${i + 1}/${S.data.scenes.length})`; }));
      if (my !== storySeq) return;
    }
    let off = 0;
    for (const sc of S.scenes) { S.offsets.push(off); off += sc.tl.ticks; }
    S.total = off;
    const notes = S.data.notes.map((x) => `scene ${x.scene + 1}${x.beat != null ? ` beat ${x.beat}` : ""}: ${x.msg}`);
    ui.preEl.textContent = (S.data.source ? `source: ${S.data.source}\n` : "") + (S.data.text ? `text: ${S.data.text}\n` : "") + (S.data.errors.length && !parsed ? `warnings: ${S.data.errors.join("; ")}\n` : "") + (notes.length ? `substitutions:\n  ${notes.join("\n  ")}\n` : "") +
      S.scenes.map((sc, i) => `\n# scene ${i + 1} (${(sc.tl.ticks / STORY_FPS).toFixed(1)} s)\n${sc.graph}\n` + sc.tl.beats.map((b) => `  beat ${b.i}: ${b.who.join("+")} ${b.do}${b.rel ? " " + b.rel : ""}${b.target.length ? " " + b.target.join("+") : ""}${b.sync ? " (sync)" : ""}  @${b.start} -> ${b.end}`).join("\n")).join("\n") +
      (parsed ? `\n\n# parser IR\n${JSON.stringify(parsed.ir, null, 1)}` : "");
    if (parsed) renderParsed(S);   // now with beat timings (beats the scene time limit cut are flagged)
    ui.statusEl.textContent = "";
    ui.bPlay.disabled = false; ui.bRestart.disabled = false;
    ui.bPlay.onclick = () => { if (S.T >= S.total - 1) S.T = 0; S.playing = !S.playing; S.last = null; paintStoryPlay(); };
    ui.bRestart.onclick = () => { S.T = 0; S.endHold = 0; S.playing = true; S.last = null; S.dirty = true; paintStoryPlay(); };
    S.ready = true;
    refreshStorySurround();   // sprites that arrived while later scenes were still being built
    paintStoryPlay();
  } catch (err) {
    ui.statusEl.innerHTML = `<b style="color:var(--err)">story failed: ${esc(err.message || err)}</b>`;
  }
}

// ------------------------------------------------------------------------------------------------ "Write a story" (POST /api/parse)
// tools/serve.py --parser <animal-rigs>/motion parses typed text with animal-rigs' spaCy story parser; without it (static hosting) the
// writer says so and the bundled stories / free prompts work as before.
const PARSE_URL = new URL("../api/parse", location.href).href;
const PARSE_MAX = 4000;
const parserState = { state: "checking", info: null };
const NO_PARSER = "No story parser on this server (static hosting): typed stories need tools/serve.py --parser <animal-rigs>/motion. Bundled stories and free prompts still work.";
function writerMsg(text, err = false) { const el = $("storyMsg"); el.textContent = text; el.classList.toggle("err", !!err); }
const ENGINE_Q = QS.get("engine");
if (ENGINE_Q === "parser" || ENGINE_Q === "v5") $("storyEngine").value = ENGINE_Q;
const storyEngine = () => $("storyEngine").value;
function paintWriter() {
  const st = parserState.state, v = (parserState.info && parserState.info.versions) || {};
  const opt = $("storyEngine").querySelector('option[value="parser"]');
  if (opt) opt.textContent = "animal-rigs parser (server)" + (st === "off" ? " - not on this server" : st === "loading" ? " - loading" : st === "error" ? " - failed" : "");
  if (STORY_ONLY) {   // story.html: the engine choice exists only when this server has the parser (/api/parse answered)
    const has = st === "ready" || st === "loading" || st === "error";
    if (!has && storyEngine() !== "v5") $("storyEngine").value = "v5";
    for (const el of document.querySelectorAll(".engine")) el.hidden = !has;
    if ($("storyStop")) $("storyStop").disabled = !v5Run.busy && !(story && story.ready && story.playing);
  }
  if (storyEngine() === "v5") {
    $("storyGo").disabled = !!v5Run.busy;
    const loaded = plannerSlot.id === STORY_PLANNER_ID && plannerSlot.ready;
    const loading = STORY_ONLY && plannerSlot.id === STORY_PLANNER_ID && !loaded && !load.plan.err && load.plan.loaded > 0;   // (story-only: preloaded at boot)
    writerMsg(v5Run.msg || (loaded ? "in-browser planner (v5) ready. Ctrl/Cmd+Enter plays." : loading ? `loading the in-browser planner (v5): ${mb(load.plan.loaded)} / ${mb(Math.max(load.plan.total, load.plan.loaded))} MB (cached after the first visit)...` : "in-browser planner (v5, SmolLM2 135M): 144 MB, downloaded on first use and cached; runs on this device. Ctrl/Cmd+Enter plays."), !!v5Run.err);
    const n = $("storyText").value.length;
    $("storyCount").textContent = n ? `${n} / ${PARSE_MAX}` : "";
    return;
  }
  $("storyGo").disabled = st !== "ready" || !!parserState.busy;
  if (st === "ready") writerMsg(parserState.busy ? "parsing..." : `parser ready: spaCy ${v.spacy || "?"} (${v.model || "?"})${v.classifier ? " + verb classifier" : ""}. Ctrl/Cmd+Enter plays.`);
  else if (st === "loading") writerMsg("story parser loading (spaCy under Pyodide, a few seconds)...");
  else if (st === "error") writerMsg(`story parser failed: ${(parserState.info && parserState.info.error) || "unknown error"}`, true);
  else if (st === "off") writerMsg(NO_PARSER, true);
  else writerMsg("checking for the story parser...");
  const n = $("storyText").value.length;
  $("storyCount").textContent = n ? `${n} / ${PARSE_MAX}` : "";
}
// GitHub Pages is static: no /api/parse there, so do not probe it (the 404 would only add a console error)
const STATIC_HOST = /\.github\.io$/i.test(location.hostname);
async function checkParser() {
  if (STATIC_HOST) { parserState.state = "off"; paintWriter(); maybeHideOverlay(); return; }
  try {
    const r = await fetch(PARSE_URL, { cache: "no-store" });
    const j = r.headers.get("content-type")?.includes("json") ? await r.json() : null;
    if (r.ok && j && j.enabled) { parserState.info = j; parserState.state = j.ready ? "ready" : j.error ? "error" : "loading"; }
    else parserState.state = "off";
  } catch (_) { parserState.state = "off"; }
  paintWriter();
  maybeHideOverlay();
  if (parserState.state === "loading") setTimeout(checkParser, 1000);
}
// the Play button: the in-browser v5 planner (default) or the server's parser
function playText(text) { return storyEngine() === "parser" ? playTextParser(text) : playTextV5(text); }
async function playTextParser(text) {
  text = String(text ?? $("storyText").value).trim();
  if (!text) { writerMsg("Type a story first, e.g. \"A fox chases a rabbit in the snow.\"", true); return null; }
  if (text.length > PARSE_MAX) { writerMsg(`That story is ${text.length} characters; the parser takes up to ${PARSE_MAX}.`, true); return null; }
  parserState.busy = true; paintWriter();
  let r = null, j = null;
  try {
    r = await fetch(PARSE_URL, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
    j = r.headers.get("content-type")?.includes("json") ? await r.json() : null;
  } catch (e) { j = { error: `could not reach the parser (${e.message || e})` }; }
  parserState.busy = false; paintWriter();
  if (!r || !r.ok || !j || !j.ir) {
    const off = r && !(j && j.error) && [404, 405, 501].includes(r.status);
    if (off) parserState.state = "off";
    paintWriter();
    if (!off) writerMsg(`parse failed: ${(j && j.error) || `HTTP ${r ? r.status : "?"}`}`, true);
    return null;
  }
  writerMsg(`parsed in ${j.ms} ms - playing. See "What the parser understood" under the picture.`);
  clearSel("storySel");
  const q = new URLSearchParams(location.search);
  if (q.has("story")) { q.delete("story"); history.replaceState(null, "", `${location.pathname}${q.toString() ? "?" + q : ""}`); }
  playStory(async () => storyFromParser(j.ir, text), { parsed: { ir: j.ir, text, ms: j.ms } });
  return j;
}
$("storyGo").addEventListener("click", () => playText());
// Stop (story.html): abandon a story still being planned / built, or pause the one playing
function stopStory() {
  const S = story;
  if (v5Run.busy || (S && !S.ready)) {
    abortStoryRequest(); storySeq++;
    v5Run.busy = false; v5Run.msg = "stopped."; v5Run.err = false;
    if (S && S.ui) S.ui.statusEl.textContent = "stopped";
  } else if (S && S.ready && S.playing) { S.playing = false; S.last = null; paintStoryPlay(); }
  paintWriter();
}
if ($("storyStop")) $("storyStop").addEventListener("click", stopStory);
$("storyEngine").addEventListener("change", () => { v5Run.msg = null; v5Run.err = false; paintWriter(); });
$("storyText").addEventListener("input", () => { if (!v5Run.busy) { v5Run.msg = null; v5Run.err = false; } paintWriter(); });   // (the last story's planner message goes once the text changes)
$("storyText").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); if (!$("storyGo").disabled) playText(); } });

// ------------------------------------------------------------------------------------------------ v5 planner output (scene_v5.js)
// playV5Text(text, storyText) is the ONE entry point for v5 scene-graph text (training/SPEC_v5.md): the developer box, ?v5gold=<n>, and
// the in-browser v5 planner ("Write a story" -> playTextV5 below: the worker gets { type: "generate", prompt: <raw text>, rows: [{ greedy:
// true }], maxNewTokens: 600 }; system line = V5_PLANNER.system; on 'done': playV5Text(text, story, { ui, my, planned })).
// A scene prompt's output (no beats, one scene) plays too: the cast simply stands in its scene (or use the free-prompt cards).
let v5Gold = null;
async function loadV5Gold() {
  if (v5Gold) return v5Gold;
  try { const r = await fetch("./stories/v5_gold_sample.json"); v5Gold = (await r.json()).stories || []; } catch (_) { v5Gold = []; }
  return v5Gold;
}
async function buildV5Scene(psc, onProgress) {
  let res;
  for (let pass = 0; pass < 4; pass++) {   // compile, diffuse what is missing (obj captions + layer words), compile again
    const asked = new Set();
    const inner = makeSpriteLayerColors(layerEngine, { variant: VARIANT });
    const getLayerColors = async (words, role, time, weather) => { asked.add(norm(words)); return inner(words, role, time, weather); };
    res = await compileScene(psc.graph, { seed: 1, repair: true, vocab: vocabSet, spec: "v4", priors, getLayerColors, aesthetics: AESTHETICS, surround: SURROUND });
    const need = [...new Set([...asked, ...res.spec.objects.map((o) => norm(o.prompt))])];
    if (need.every((k) => sprites.has(k))) break;
    for (const k of need) enqueue(k);
    await waitSprites(need, onProgress);
  }
  const L = layoutV5(psc, res.spec, LAYOUT, VARIANT);
  const props = L.items.filter((it) => !L.setup.dynamic.has(it.id));
  const actors = new Map();
  for (const it of L.items) {
    if (!L.setup.dynamic.has(it.id)) continue;
    // every actor's base bitmap faces +x (native facing from the pixels), like the story cast
    const base = buildBitmap(it.sprite, it.trimW, it.trimH, false, spriteFacing(it.sprite) < 0);
    actors.set(it.id, { id: it.id, caption: it.prompt, sprite: it.sprite, scale: it.scale, trimW: it.trimW, trimH: it.trimH, base, cache: new Map() });
  }
  const gb = L.setup.ground;
  if (AESTHETICS) separateFigureGround(L.bands, L.items, () => true);
  const tl = compileTimeline(L.setup.scene, L.env);
  const scn = { sd: L.setup.scene, psc, graph: psc.graph, meta: { time: res.meta.time || "day", weather: res.meta.weather || "clear" }, resolvedBands: L.bands, props, par: L.par,
    worldW: L.worldW, layout: { ...LAYOUT, worldW: L.worldW }, gb, actorBand: { ...gb, sink: 0 }, waterBand: L.setup.waterBand, actors, tl, propFrame: null, propTick: -1, surround: null, surroundPlan: null, floorTex: floorTexOf(L.bands) };
  if (SURROUND && res.spec.surround) {
    let y0 = Infinity, y1 = -Infinity;
    for (const a of tl.actors) { if (a.fixed) continue; for (let k = 0; k < a.y.length; k++) if (a.on[k]) { y0 = Math.min(y0, a.y[k]); y1 = Math.max(y1, a.y[k]); } }
    scn.surround = res.spec.surround;
    scn.lane = Number.isFinite(y0) ? { y0: Math.floor(y0) - 3, y1: Math.ceil(y1) + 2 } : null;
    for (const v of surroundKeys(scn.surround)) enqueue(v.caption, v);
    planStorySurround(scn);
  }
  return scn;
}
// opts.ui / opts.my: reuse the story card (and story sequence number) the in-browser planner already shows its progress in;
// opts.planned: that planner's stats (shown in the panel; also turns on the "no actions" guard and the parser fallback)
async function playV5Text(text, storyText = "", { title = null, source = "v5 scene-graph text", ui: ui0 = null, my: my0 = null, planned = null } = {}) {
  const my = my0 ?? ++storySeq;
  if (my !== storySeq) return null;
  document.body.classList.add("storymode");
  const ui = ui0 || createStoryCard("Loading v5 story...");
  ui.parsedEl.querySelector("summary").textContent = "What the model understood";
  story = { name: null, ui, ready: false, scenes: [], T: 0, playing: true, offsets: [], total: 0, last: null, endHold: 0, dirty: true, v5: true, planned };
  const S = story;
  try {
    const sentences = splitSentences(storyText || "");
    const parsed = parseV5(text, { sentences: sentences.length ? sentences : null });
    if (parsed.kind === "none" || !parsed.scenes.length) {
      if (planned) S.noScene = true;
      throw new Error(planned ? "the model planned no scene for this text ('none' or empty)" : "the v5 text has no scene ('none' or empty)");
    }
    S.data = { title: title || (sentences[0] ? (sentences[0].length > 60 ? sentences[0].slice(0, 57) + "..." : sentences[0]) : "v5 scene"), text: storyText || "", sentences, notes: [], errors: [], source };
    ui.card.querySelector("h2").textContent = S.data.title;
    ui.statusEl.textContent = "Loading the sprite model...";
    await waitDiffuser();
    if (my !== storySeq) return null;
    S.prepared = prepareV5(parsed, { vocab: vocabSet, sideView: QS.get("side") !== "0" });
    S.v5 = { text, parsed };
    // guard: a typed story (2+ sentences) the model planned as a still scene (prompt mode): say so, offer the parser
    S.noActions = !!planned && sentences.length >= 2 && S.prepared.scenes.every((sc) => !sc.beats.length);
    renderV5Report(S);
    for (const [i, psc] of S.prepared.scenes.entries()) {
      S.scenes.push(await buildV5Scene(psc, (k, n) => { if (my === storySeq) ui.statusEl.innerHTML = `<b>Diffusing sprites ${k}/${n}</b> (scene ${i + 1}/${S.prepared.scenes.length})`; }));
      if (my !== storySeq) return null;
    }
    let off = 0;
    for (const sc of S.scenes) { S.offsets.push(off); off += sc.tl.ticks; }
    S.total = off;
    ui.preEl.textContent = `source: ${source}\n` + (storyText ? `text: ${storyText}\n` : "") + (planned ? `planner: ${plannedTxt(planned)}\n` : "") + `\n# v5 text\n${text}\n` +
      S.scenes.map((sc, i) => `\n# scene ${i + 1} (${(sc.tl.ticks / STORY_FPS).toFixed(1)} s) as compiled\n${sc.graph}\n` + sc.tl.beats.map((b) => `  beat ${b.i}: ${b.who.join("+")} ${b.motion}${b.patient && b.patient.length ? " " + b.patient.join("+") : ""}${b.rel ? " " + b.rel : ""}${b.target.length ? " " + b.target.join("+") : ""} "${b.verb}"${b.sync ? " (sync)" : ""}  @${b.start} -> ${b.end}`).join("\n")).join("\n");
    renderV5Report(S);   // with timings (beats the scene time limit cut are flagged)
    ui.statusEl.textContent = "";
    ui.bPlay.disabled = false; ui.bRestart.disabled = false;
    ui.bPlay.onclick = () => { if (S.T >= S.total - 1) S.T = 0; S.playing = !S.playing; S.last = null; paintStoryPlay(); };
    ui.bRestart.onclick = () => { S.T = 0; S.endHold = 0; S.playing = true; S.last = null; S.dirty = true; paintStoryPlay(); };
    S.ready = true;
    if (planned) planned.playableMs = Math.round(now() - planned.t0);
    refreshStorySurround();
    paintStoryPlay();
    return S;
  } catch (err) {
    ui.statusEl.innerHTML = `<b style="color:var(--err)">v5 story failed: ${esc(err.message || err)}</b>`;
    if (planned) { ui.statusEl.appendChild(parserFallbackEl(storyText)); ui.preEl.textContent = `planner: ${plannedTxt(planned)}\n\n# v5 text\n${text || "(empty)"}`; }
    return null;
  }
}

// ------------------------------------------------------------------------------------------------ "Write a story" with the in-browser v5 planner
// Lazy: the v5 bundle loads on the first typed story (ensurePlanner swaps the v4 worker out; Cache API after the first download). Greedy, one
// row, free decoding (scene_constraint.js is v4-only), max_new 600. While it streams: progress (tokens, tok/s) in the story card, and every
// scene block whose obj lines + first beats are complete has its sprites queued to the diffuser (v5Prefetch), so most are ready when the
// plan is. The scene is built and played when the generation completes (beats of later lines change the layout, so not earlier).
// The full text then goes through playV5Text: parseV5 splits scene / beat lines off before the per-scene v4 repair (so repair never deletes
// them) and applies the lenient v5 repair (scene_v5.js: undeclared / self ids, sN clamp, <= 12 beats a scene, surround duplicates, OOV).
const v5Run = { busy: false, msg: null, err: false, stats: [] };
const plannedTxt = (p) => `in-browser v5, ${p.tokens} tokens in ${(p.planMs / 1000).toFixed(1)} s (prefill ${p.msPrefill} ms, ${p.msPerTok.toFixed(1)} ms/token = ${Math.round(1000 / p.msPerTok)} tok/s` +
  `${p.loadMs ? `; model load ${(p.loadMs / 1000).toFixed(1)} s` : ""}${p.forcedBeat ? "; it stopped without beats, so a beat line was started for it" : ""}${p.aborted ? "; ABORTED" : p.hitMax ? `; hit max_new ${V5_PLANNER.maxNewStory}` : ""})`;
function parserFallbackEl(text) {
  const box = document.createElement("span");
  const ok = parserState.state === "ready";
  box.innerHTML = ` <button type="button" class="small sec bParser"${ok ? "" : " disabled"}>Try the animal-rigs parser</button>` +
    (ok ? "" : ` <span class="hint">(${parserState.state === "off" ? "no parser on this server: tools/serve.py --parser" : "parser " + esc(parserState.state)})</span>`);
  box.querySelector("button").onclick = () => { $("storyEngine").value = "parser"; v5Run.msg = null; paintWriter(); playTextParser(text); };
  return box;
}
// complete lines so far -> queue the sprites of every scene block that is complete enough (closed, or its first beat is out)
function v5Prefetch(textSoFar, final, st) {
  if (!ready.diffuser) return;
  const cut = final ? textSoFar : textSoFar.slice(0, textSoFar.lastIndexOf("\n") + 1);
  if (cut.length <= st.seenLen) return;
  st.seenLen = cut.length;
  try {
    const parsed = parseV5(cut, { sentences: st.sentences });
    if (!parsed.scenes.length) return;
    const P = prepareV5(parsed, { vocab: vocabSet, sideView: QS.get("side") !== "0" });
    P.scenes.forEach((psc, k) => {
      const closed = final || k < P.scenes.length - 1;
      if (!closed && !psc.beats.length) return;   // still listing its objs
      const q = (cap, v) => { const key = norm(v ? v.key : cap); if (!st.queued.has(key)) { st.queued.add(key); if (st.firstQueueMs == null) st.firstQueueMs = Math.round(now() - st.t0); } enqueue(cap, v); };
      for (const l of psc.g.layers) q(l.words);
      for (const o of psc.objs) {
        const c = P.cast.get(o.id);
        if (!closed && c && c.anim === "breathe" && !c.motions.size) continue;   // its side-view caption depends on beats still to come
        q(o.caption);
      }
      if (SURROUND) for (const v of surroundKeys(resolveSurround(parseSceneGraph(psc.graph), { vocab: vocabSet }))) q(v.caption, v);
    });
  } catch (_) { /* best effort: playV5Text enumerates the exact set */ }
}
async function playTextV5(text) {
  text = String(text ?? $("storyText").value).trim();
  if (!text) { v5Run.msg = "Type a story first, e.g. \"A fox chases a rabbit in the snow.\""; v5Run.err = true; paintWriter(); return null; }
  if (text.length > PARSE_MAX) { v5Run.msg = `That story is ${text.length} characters; up to ${PARSE_MAX}.`; v5Run.err = true; paintWriter(); return null; }
  clearSel("storySel");
  const q = new URLSearchParams(location.search);
  if (q.has("story") || q.has("v5gold")) { q.delete("story"); q.delete("v5gold"); history.replaceState(null, "", `${location.pathname}${q.toString() ? "?" + q : ""}`); }
  abandonPromptRun();
  const sentences = splitSentences(text), P = v5Prompt(text);
  const my = ++storySeq;
  document.body.classList.add("storymode");
  const ui = createStoryCard(sentences[0] ? (sentences[0].length > 60 ? sentences[0].slice(0, 57) + "..." : sentences[0]) : "Story");
  ui.parsedEl.querySelector("summary").textContent = "What the model understood";
  story = { name: null, ui, ready: false, scenes: [], T: 0, playing: true, offsets: [], total: 0, last: null, endHold: 0, dirty: true, v5: true, planning: true };
  const st = { text, sentences, kind: P.kind, t0: now(), loadMs: 0, seenLen: 0, queued: new Set(), firstQueueMs: null, tFirst: null, tok0: 0 };
  v5Run.busy = true; v5Run.err = false;
  const say = (html, msg) => { if (my !== storySeq) return; ui.statusEl.innerHTML = html; v5Run.msg = msg; paintWriter(); };
  const finish = () => { if (my === storySeq || v5Run.my === my) { v5Run.busy = false; paintWriter(); } };
  v5Run.my = my;
  try {
    if (plannerSlot.id !== STORY_PLANNER_ID || !plannerSlot.ready) {
      say("<b>Loading the in-browser planner (v5)…</b>", "loading the in-browser planner (v5)...");
      const tl = now();
      await ensurePlanner(STORY_PLANNER_ID, (l, t) => say(`<b>Loading the in-browser planner (v5): ${mb(l)} / ${mb(t)} MB</b> <span class="hint">(downloaded once, then from the browser cache)</span>`, `loading the v5 planner ${Math.round((100 * l) / Math.max(1, t))}%...`));
      st.loadMs = Math.round(now() - tl);
    }
    if (my !== storySeq) { finish(); return null; }
    say("<b>Planning with the in-browser model (v5)…</b> reading the story", "planning...");
    const sprTxt = () => { const n = st.queued.size; if (!n) return ""; const have = [...st.queued].filter((k) => sprites.has(k)).length; return ` · sprites ${have}/${n}`; };
    const progress = (tokens) => {
      const t = now();
      if (tokens > 0 && st.tFirst == null) { st.tFirst = t; st.tok0 = tokens; }
      const rate = st.tFirst != null && tokens - st.tok0 >= 8 && t > st.tFirst ? ((tokens - st.tok0) * 1000) / (t - st.tFirst) : null;   // decode rate (prefill excluded)
      st.tokens = tokens; st.rate = rate;
      say(`<b>Planning with the in-browser model (v5): ${tokens} tokens${rate ? ` · ${rate.toFixed(0)} tok/s` : ""}</b>${sprTxt()}`, `planning: ${tokens} tokens${rate ? `, ${rate.toFixed(0)} tok/s` : ""}...`);
    };
    const done = await new Promise((resolve, reject) => {
      plannerRequest({ prompt: P.user, rows: [{ greedy: true }], maxNewTokens: V5_PLANNER.maxNewStory, forceBeat: P.kind === "story" }, (m) => {
        if (my !== storySeq) { resolve(null); return; }
        if (m.type === "gen") { progress(m.tokens[0] || 0); if (m.texts[0]) { ui.preEl.textContent = m.texts[0]; v5Prefetch(m.texts[0], false, st); } }
        else if (m.type === "row") v5Prefetch(m.text, !!m.done, st);
        else if (m.type === "done") resolve(m);
        else if (m.type === "error") reject(new Error(m.message));
      }, () => resolve(null), "story");
    });
    if (!done || my !== storySeq) { finish(); return null; }
    const steps = done.steps || 0;
    const planned = { t0: st.t0, text, sentences: sentences.length, kind: st.kind, loadMs: st.loadMs, tokens: done.nTokens[0], steps, msPrefill: done.msPrefill, msDecode: done.msDecode,
      msPerTok: done.msDecode / Math.max(1, steps - 1), planMs: done.ms, wallMs: Math.round(now() - st.t0), prefixLen: done.prefixLen, aborted: !!done.aborted, forcedBeat: !!(done.forcedBeat && done.forcedBeat[0]), hitMax: done.nTokens[0] >= V5_PLANNER.maxNewStory,
      firstQueueMs: st.firstQueueMs, queuedWhilePlanning: st.queued.size, readyWhenPlanned: [...st.queued].filter((k) => sprites.has(k)).length, raw: done.texts[0] };
    v5Run.stats.push(planned);
    v5Run.busy = false;
    say(`<b>Planned in ${(done.ms / 1000).toFixed(1)} s</b> (${planned.tokens} tokens, ${Math.round(1000 / planned.msPerTok)} tok/s) - building the scene${sprTxt()}`,
      `planned in ${(done.ms / 1000).toFixed(1)} s (${planned.tokens} tokens, ${Math.round(1000 / planned.msPerTok)} tok/s) - playing. See "What the model understood" under the picture.`);
    const S = await playV5Text(done.texts[0], text, { ui, my, planned, source: `typed story, planned in the browser by ${STORY_PLANNER_ID} (greedy, free decoding)` });
    finish();
    return S;
  } catch (err) {
    if (my === storySeq) { ui.statusEl.innerHTML = `<b style="color:var(--err)">v5 planner failed: ${esc(err.message || err)}</b>`; ui.statusEl.appendChild(parserFallbackEl(text)); v5Run.msg = `v5 planner failed: ${err.message || err}`; v5Run.err = true; }
    finish();
    return null;
  }
}
async function openV5Gold(i) {
  const list = await loadV5Gold();
  const g = list[Math.max(0, Math.min(list.length - 1, Number(i) || 0))];
  if (!g) return null;
  if ($("v5dev")) {
    $("v5Text").value = g.v5; $("v5Story").value = g.text; $("v5dev").open = true;
    if ($("v5Sel").value !== String(list.indexOf(g))) $("v5Sel").value = String(list.indexOf(g));
  }
  const q = new URLSearchParams(location.search);
  q.set("v5gold", String(list.indexOf(g))); q.delete("story");
  history.replaceState(null, "", `${location.pathname}?${q}`);
  clearSel("storySel");
  return playV5Text(g.v5, g.text, { source: g.gold_index != null ? `gold story ${g.sid} (data/story_v5/test_gold.jsonl #${g.gold_index})` : g.note || g.sid });
}
if ($("v5dev")) {   // the developer box (simple.html only)
  loadV5Gold().then((list) => list.forEach((g, i) => { const o = document.createElement("option"); o.value = String(i); o.textContent = `${i}: ${g.sid} - ${g.title}`; $("v5Sel").appendChild(o); }));
  $("v5Sel").addEventListener("change", () => { if ($("v5Sel").value !== "") openV5Gold(Number($("v5Sel").value)); });
  const v5Play = () => { const t = $("v5Text").value.trim(); if (!t) { $("v5Msg").textContent = "paste v5 text first"; return; } $("v5Msg").textContent = "playing (see What the model understood)"; playV5Text(t, $("v5Story").value.trim()); };
  $("v5Go").addEventListener("click", v5Play);
  for (const id of ["v5Text", "v5Story"]) $(id).addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); v5Play(); } });
}

// the v5 panel: every sentence -> its beats (who, "verb" -> motion, patient, rel target), flags for other / fallbacks / dropped lines
function renderV5Report(S) {
  const rep = explainV5({ sentences: S.data.sentences, prepared: S.prepared }, S.scenes.length === S.prepared.scenes.length ? S.scenes.map((sc) => sc.tl) : []);
  S.report = rep;
  const cls = (f) => (f.kind === "dropped" ? "drop" : f.kind === "info" ? "info" : "miss");
  const fl = (f) => `<span class="fl ${cls(f)}" data-kind="${esc(f.kind)}">${esc(f.msg)}</span>`;
  const ids = (a) => (a && a.length ? a.join("+") : "");
  const t = rep.totals, pl = (k, w) => `${k} ${w}${k === 1 ? "" : "s"}`;
  let h = (S.planned ? `<div class="plan">planned by ${esc(plannedTxt(S.planned))}</div>` : "") +
    (S.noActions ? `<div class="noact"><b>The model found no actions</b> in this ${t.sentences}-sentence story: it planned a still scene (no beats).<span class="fb"></span></div>` : "") +
    `<div class="tot">${pl(t.sentences, "sentence")} → ${pl(t.beats, "beat")} in ${pl(t.scenes, "scene")} · <span style="color:var(${t.other ? "--warn" : "--ok"})">${t.other} other</span> · ` +
    `<span style="color:var(${t.silent ? "--warn" : "--ok"})">${t.silent} without a beat</span> · <span style="color:var(${t.droppedLines ? "--err" : "--ok"})">${pl(t.droppedLines, "dropped line")}</span> · ${t.flags} flagged</div>`;
  const castOf = new Map(rep.cast.map((c) => [c.id, c]));
  const header = (sc) => `<div class="sc">Scene ${sc.i + 1} · ${esc(sc.setting)} · ${esc(sc.time)}${sc.weather !== "clear" ? " · " + esc(sc.weather) : ""}</div>` +
    `<div class="cast">objs: ${sc.objs.map((o) => { const c = castOf.get(o.id); return `${esc(o.id)} (${esc(c ? c.caption : o.caption)}${o.count > 1 ? " x" + o.count : ""}${c && c.shown !== c.caption ? `, drawn as "${esc(c.shown)}"` : ""})`; }).join(", ") || "<i>none</i>"}` +
    `${sc.surround.length ? `<br>surround: ${sc.surround.map((x) => `${esc(x.role)}: ${esc(x.captions.join(", "))}`).join(" · ")}` : ""}</div>` +
    sc.dropped.map((d) => `<div class="ln miss"><span class="sent">line ${d.line}: ${esc(d.text)}</span>${fl({ kind: "dropped", msg: d.reason })}</div>`).join("") +
    (sc.notes.length ? `<details><summary>${pl(sc.notes.length, "repair note")}</summary><pre>${esc(sc.notes.join("\n"))}</pre></details>` : "");
  let cur = -1;
  const shown = new Set();
  for (const l of rep.lines) {
    const k = l.beats.length ? l.beats[0].scene : Math.max(0, cur);
    if (k !== cur && rep.scenes[k]) { cur = k; shown.add(k); h += header(rep.scenes[k]); }
    const sent = l.s != null ? `“${esc(l.sentence)}”` : "(beats without a sentence)";
    if (!l.beats.length) { h += `<div class="ln miss"><span class="sent">${sent}</span> <span class="arrow">→</span> <i>no beat</i></div>`; continue; }
    l.beats.forEach((b, j) => {
      h += `<div class="ln"><span class="sent">${j ? "  ″" : sent}</span> <span class="arrow">→</span> <b>${esc(ids(b.who))}</b> <span class="vb">"${esc(b.verb)}"</span> → <span class="mo">${esc(b.motion)}</span>` +
        `${b.patient && b.patient.length ? ` ${esc(ids(b.patient))}` : ""}${b.rel ? ` ${esc(b.rel)} ${esc(ids(b.target))}` : ""}${b.text ? ` “${esc(b.text)}”` : ""}` +
        `${b.sync ? " <span class=\"arrow\">(&amp; with the previous beat)</span>" : ""}${b.flags.map(fl).join("")}</div>`;
    });
  }
  for (const sc of rep.scenes) if (!shown.has(sc.i)) h += header(sc);
  const glob = rep.dropped.filter((d) => !rep.scenes.some((sc) => sc.dropped.includes(d)));
  if (glob.length) h += `<div class="glob">${glob.map((d) => `<span class="k">dropped line ${d.line}:</span> ${esc(d.text)} (${esc(d.reason)})`).join("<br>")}</div>`;
  S.ui.repEl.innerHTML = h;
  const fb = S.ui.repEl.querySelector(".noact .fb");
  if (fb) fb.appendChild(parserFallbackEl(S.data.text));
  S.ui.parsedEl.hidden = false;
}

// the panel: every sentence, one line per beat (sentence -> who / do / rel / target) and every miss, flagged
function renderParsed(S) {
  const { ir, ms } = S.parsed;
  const rep = explainParse(ir, S.data, { vocab: vocabSet, priors });
  S.report = rep;
  // beats a scene's time limit cut off never play: flag them too
  S.scenes.forEach((sc, k) => { const rs = rep.scenes[k]; if (rs) sc.tl.beats.forEach((b, i) => { if (b.start == null && rs.beats[i]) rs.beats[i].flags.push({ kind: "dropped", msg: "never plays: the scene hit its time limit" }); }); });
  const cls = (f) => (f.kind === "dropped" ? "drop" : ["info", "unused", "scene"].includes(f.kind) ? "info" : "miss");
  const fl = (f) => `<span class="fl ${cls(f)}" data-kind="${esc(f.kind)}">${esc(f.msg)}</span>`;
  const ids = (a) => (a && a.length ? a.join("+") : "-");
  const t = rep.totals, pl = (k, w) => `${k} ${w}${k === 1 ? "" : "s"}`;
  let h = `<div class="tot">${ms != null ? `parsed in ${ms} ms · ` : ""}${pl(t.sentences, "sentence")} → ${pl(t.beats, "beat")} in ${pl(t.scenes, "scene")} · ` +
    `<span style="color:var(${t.dropped ? "--err" : "--ok"})">${t.dropped} without a beat</span> · ${pl(t.fallbacks, "verb fallback")} · ${t.misses} ${t.misses === 1 ? "miss" : "misses"} flagged</div>`;
  const shown = new Set();
  const header = (sc) => {
    shown.add(sc.i);
    const place = sc.place ? (sc.placeShown === String(sc.place).toLowerCase() ? esc(sc.place) : `${esc(sc.place)} (shown as ${esc(sc.placeShown)})`) : `no place given (shown as ${esc(sc.placeShown)})`;
    return `<div class="sc">Scene ${sc.i + 1} · ${place} · ${esc(sc.time || "day")}${sc.caption ? ` · "${esc(sc.caption)}"` : ""}</div>` +
      `<div class="cast">cast: ${sc.cast.length ? sc.cast.map((c) => esc(c.id) + (c.species !== c.id.replace(/\d+$/, "") ? ` (${esc(c.species)})` : "") + (c.flag ? fl(c.flag) : "")).join(", ") : "<i>nobody</i>"}${sc.flags.map(fl).join("")}</div>`;
  };
  let cur = -1;
  for (const l of rep.lines) {
    const k = l.scene >= 0 ? l.scene : Math.max(0, cur);
    if (k !== cur && rep.scenes[k]) { cur = k; h += header(rep.scenes[k]); }
    const sent = l.s != null ? `“${esc(l.sentence)}”` : "(beats without a sentence)";
    if (!l.beats.length) { h += `<div class="ln miss"><span class="sent">${sent}</span> <span class="arrow">→</span> <i>no beat</i>${l.flags.map(fl).join("")}</div>`; continue; }
    l.beats.forEach((b, j) => {
      h += `<div class="ln"><span class="sent">${j ? "  ″" : sent}</span> <span class="arrow">→</span> <b>${esc(ids(b.who))}</b> / ${esc(b.do)} / ${esc(b.rel || "-")} / ${esc(ids(b.target))}` +
        `${b.text ? ` “${esc(b.text)}”` : ""}${b.sync ? " <span class=\"arrow\">(with the previous beat)</span>" : ""}${b.plays ? ` <span class="arrow">plays as</span> ${esc(b.plays)}` : ""}` +
        `${b.flags.map(fl).join("")}${j === l.beats.length - 1 ? l.flags.map(fl).join("") : ""}</div>`;
    });
  }
  for (const sc of rep.scenes) if (!shown.has(sc.i)) h += header(sc);
  const glob = [];
  if (rep.leftoverDeclined.length) glob.push(`<span class="k">declined nouns:</span> ${rep.leftoverDeclined.map(esc).join(", ")}`);
  if (rep.unknown.length) glob.push(`<span class="k">unknown verb phrases:</span> ${rep.unknown.map((p) => `"${esc(p)}"`).join(", ")}`);
  if (rep.classified.length) glob.push(`<span class="k">verb classifier</span> (for verbs the lexicon lacks; answers below 0.6 are not used): ` +
    rep.classified.map((c) => `"${esc(c.phrase)}" → ${esc(c.do)}${c.rel && c.rel !== "none" ? " " + esc(c.rel) : ""} (${Number(c.conf).toFixed(2)}${c.conf < 0.6 ? ", not used" : ""})`).join("; "));
  if (glob.length) h += `<div class="glob">${glob.join("<br>")}</div>`;
  if (rep.trace.length) h += `<details><summary>parser trace (${rep.trace.length})</summary><pre>${esc(rep.trace.join("\n"))}</pre></details>`;
  S.ui.repEl.innerHTML = h;
  S.ui.parsedEl.hidden = false;
}
function paintStoryPlay() { if (story) story.ui.bPlay.textContent = story.playing ? "Pause" : (story.T >= story.total - 1 ? "Replay" : "Play"); if (STORY_ONLY) paintWriter(); }

function storyLocal(T) {
  let si = 0;
  while (si + 1 < story.scenes.length && T >= story.offsets[si + 1]) si++;
  return { si, t: T - story.offsets[si] };
}
function blitIcon(buf, ib, x0, y0) {
  for (let y = 0; y < ib.h; y++) for (let x = 0; x < ib.w; x++) {
    const i = (y * ib.w + x) * 4, X = x0 + x, Y = y0 + y;
    if (!ib.data[i + 3] || X < 0 || Y < 0 || X >= NATIVE_W || Y >= NATIVE_H) continue;
    const o = (Y * NATIVE_W + X) * 4; buf[o] = ib.data[i]; buf[o + 1] = ib.data[i + 1]; buf[o + 2] = ib.data[i + 2]; buf[o + 3] = 255;
  }
}
// one frame of the story at story tick T (fractional) into the card's canvas
function drawStory(T) {
  const S = story, { si, t } = storyLocal(T), sc = S.scenes[si], buf = S.ui.imageData.data;
  const st = frameState(sc.tl, t, S.data.sentences);
  const amb = Math.floor((T * FPS) / STORY_FPS);      // ambient tick for props / weather (8 fps clock)
  if (sc.propTick !== amb) { sc.propFrame = computeFrame(sc.props, amb, { time: sc.meta.time, W: NATIVE_W }); sc.propTick = amb; }
  const frame = new Map(sc.propFrame);
  const items = sc.props.slice();
  const k = Math.floor(t);
  for (const a of st.actors) {
    if (a.fixed) continue;                      // v5: things no beat moves are drawn as ordinary props (sc.props)
    const A = sc.actors.get(a.id);
    if (!A || (a.vis != null && a.vis <= 0)) continue;
    const yF = Math.round(a.y), f = sc.par.rowFactor(yF), LWf = sc.par.layerW(f);
    const xC = (a.X / sc.worldW) * LWf;
    const alt = Math.round(a.alt || 0), depth = a.depth || 0;
    // v5: in the water band an actor is drawn on the water (its sink zone); a swimmer sinks to half its height (dithered waterline)
    let band = sc.actorBand, bandIndex = sc.gb.index;
    const wb = sc.waterBand;
    if (wb && wb !== sc.gb && yF >= wb.yTopPx && yF <= wb.yEndPx && alt < 1 && !depth) { band = { ...wb, sink: a.sink ? Math.max(2, Math.round(A.trimH * (a.scale || 1) * 0.45)) : wb.sink }; bandIndex = wb.index; }
    else if (wb && wb === sc.gb && a.sink && alt < 1 && !depth) band = { ...wb, sink: Math.max(2, Math.round(A.trimH * (a.scale || 1) * 0.45)) };
    const it = { id: "@" + a.id, raw: {}, prompt: A.caption, isChild: depth > 0, noReflect: alt > 2, band, bandIndex, hierarchyDepth: depth, parallax: f, layerW: LWf,
      sprite: A.sprite, trimW: A.trimW, trimH: A.trimH, xBox: Math.round(xC - A.trimW / 2) + (a.shake || 0), yBox: yF - A.trimH, yFoot: yF, actor: a.id };
    let pose = A.cache.get(k);
    if (!pose) { pose = poseFrame(A.base, a); if (A.cache.size > 48) A.cache.clear(); A.cache.set(k, pose); }
    const oy = pose.oy - alt, shadowK = pose.shadowK * (alt > 0 ? Math.max(0.35, 1 - alt / 48) : 1);
    frame.set(it.id, { id: it.id, anim: "story", flipX: a.face < 0, bmp: pose.bmp, plan: {}, own: { tx: 0, ty: oy }, carrier: { x: 0, y: 0 }, ox: 0, oy, extras: [], shadowK });
    items.push(it);
  }
  items.sort((p, q) => p.bandIndex - q.bandIndex || p.yFoot - q.yFoot || (p.hierarchyDepth || 0) - (q.hierarchyDepth || 0));
  drawSceneBuffer(buf, { resolvedBands: sc.resolvedBands, sortedObjects: items, frame, weather: sc.meta.weather, seed: 1, worldW: sc.worldW, camera: { x: st.camX, y: 0 }, surround: sc.surroundPlan, floorTex: sc.floorTex }, amb, sc.layout);
  for (const l of st.speech) {   // bubbles over the speaker's head (its posed bitmap's front-top pixel), clamped into the view
    const it = items.find((x) => x.actor === l.who);
    if (!it) continue;
    const fe = frame.get(it.id), hp = headPoint(fe.bmp, fe.flipX ? -1 : 1);
    const bx = it.xBox - Math.round(st.camX * it.parallax) - (fe.bmp.padX || 0), by = it.yBox + fe.oy - (fe.bmp.padTop || 0);
    drawBubble(buf, NATIVE_W, NATIVE_H, { x: bx + hp.x, y: by + hp.y - 1, text: l.text, kind: l.kind, maxW: 72 });
  }
  for (const a of st.actors) {   // v5 icons over the head: emote (heart / ! / ? ...), sleep (z drifting up)
    const name = a.icon || (a.mode === "sleep" ? "zed" : null);
    if (!name || (a.vis != null && a.vis < 0.5)) continue;
    const it = items.find((x) => x.actor === a.id);
    if (!it) continue;
    const fe = frame.get(it.id), hp = headPoint(fe.bmp, fe.flipX ? -1 : 1), ib = iconBitmap(name);
    const bx = it.xBox - Math.round(st.camX * it.parallax) - (fe.bmp.padX || 0), by = it.yBox + fe.oy - (fe.bmp.padTop || 0);
    const lift = name === "zed" ? Math.floor((k % 24) / 4) : Math.min(3, Math.floor((a.iconT || 0) / 3));
    blitIcon(buf, ib, bx + hp.x - (ib.w >> 1) + (name === "zed" ? (k % 24 < 12 ? 1 : 3) : 0), by + hp.y - ib.h - 3 - lift);
  }
  let fade = 1;   // dip to black between story scenes
  if (si > 0 && t < SCENE_FADE) fade = t / SCENE_FADE;
  if (si < S.scenes.length - 1 && sc.tl.ticks - t < SCENE_FADE) fade = Math.min(fade, Math.max(0, sc.tl.ticks - 1 - t) / SCENE_FADE);
  if (fade < 1) for (let i = 0; i < buf.length; i += 4) { buf[i] *= fade; buf[i + 1] *= fade; buf[i + 2] *= fade; }
  S.ui.ctx.putImageData(S.ui.imageData, 0, 0);
  if (S.ui.subEl.textContent !== st.subtitle) S.ui.subEl.textContent = st.subtitle;
  const meta = `scene ${si + 1}/${S.scenes.length} - ${(T / STORY_FPS).toFixed(1)} / ${(S.total / STORY_FPS).toFixed(1)} s`;
  if (S.ui.metaEl.textContent !== meta) S.ui.metaEl.textContent = meta;
  S.drawn = { T, si, t, camX: st.camX, subtitle: st.subtitle, speech: st.speech.map((l) => ({ who: l.who, text: l.text, kind: l.kind })), actors: st.actors.filter((a) => sc.actors.has(a.id)).map((a) => ({ id: a.id, mode: a.mode, face: a.face, X: a.X, y: a.y, alt: a.alt || 0, icon: a.icon || null, vis: a.vis ?? 1, depth: a.depth || 0, fixed: !!a.fixed, sx: actorScreenX(sc.par, sc.worldW, a.X, a.y, st.camX), w: sc.actors.get(a.id).trimW })) };
}
function storyFrame(ts) {
  const S = story;
  if (!S || !S.ready) return;
  const dt = S.last == null ? 0 : Math.min(0.25, (ts - S.last) / 1000);
  S.last = ts;
  if (S.playing) {
    S.T += dt * STORY_FPS;
    if (S.T >= S.total - 1) {
      S.T = S.total - 1;
      S.endHold += dt;
      if (STORY_LOOP && S.endHold > 2.5) { S.T = 0; S.endHold = 0; }
      else if (!STORY_LOOP) { S.playing = false; paintStoryPlay(); }
    }
  }
  if (S.drawnT !== S.T || S.dirty) { drawStory(S.T); S.drawnT = S.T; S.dirty = false; }
}
// test / capture handle: pause and draw an exact story tick
function seekStory(T) { if (!story || !story.ready) return null; story.playing = false; story.T = Math.max(0, Math.min(story.total - 1, T)); drawStory(story.T); story.drawnT = story.T; paintStoryPlay(); return story.drawn; }

// ------------------------------------------------------------------------------------------------ loading overlay + worker start
const mb = (b) => (b / 1e6).toFixed(1);
const load = {
  plan: { loaded: 0, total: EST_PLANNER_BYTES, state: "connecting", el: $("mPlan"), err: null },
  diff: { loaded: 0, total: EST_DIFFUSER_BYTES, state: "connecting", el: $("mDiff"), err: null }
};
function paintOverlay() {
  let L = 0, T = 0;
  for (const m of Object.values(load)) {
    const tot = Math.max(m.total, m.loaded), pct = m.state === "ready" ? 100 : Math.min(100, (m.loaded / tot) * 100);
    m.el.querySelector(".bar i").style.width = pct + "%";
    m.el.querySelector(".mb").textContent = `${mb(m.state === "ready" ? tot : m.loaded)} / ${mb(tot)} MB`;
    m.el.querySelector(".st").textContent = m.err ? "error: " + m.err : m.state;
    m.el.classList.toggle("ready", m.state === "ready");
    m.el.classList.toggle("error", !!m.err);
    L += m.state === "ready" ? tot : m.loaded; T += tot;
  }
  $("ovBar").style.width = Math.min(100, (L / T) * 100) + "%";
  $("ovPct").textContent = Math.floor(Math.min(100, (L / T) * 100)) + "%";
  $("ovMb").textContent = `${mb(L)} / ${mb(T)} MB`;
  const errs = Object.values(load).filter((m) => m.err);
  $("ovErr").textContent = errs.length ? "Loading failed: " + errs.map((m) => m.err).join(" | ") : "";
}
function maybeHideOverlay() {
  if (ready.diffuser && window.__simple.diffuserMs == null) window.__simple.diffuserMs = Math.round(now() - tLoad0);
  if (ready.planner && ready.diffuser) {
    $("overlay").classList.add("hidden");
    if ($("prompt")) $("prompt").placeholder = PROMPT_PLACEHOLDER;
    setControls(run.phase === "idle" || run.phase === "done"); if (!isPhone() && !story && $("prompt")) $("prompt").focus();
    if (window.__simple.loadedMs == null) window.__simple.loadedMs = Math.round(now() - tLoad0);
  } else if (ready.diffuser && (STORY_ONLY || QS.get("story") || QS.get("v5gold") != null || parserState.state === "ready")) {
    $("overlay").classList.add("hidden");   // story mode needs only the sprite model; the planner keeps loading (story-only: the v5 planner, its progress in the writer)
    if (!ready.planner && $("prompt")) $("prompt").placeholder = "Loading the planner for free prompts... (stories can play already)";
  }
}
// test / debugging handle
window.__simple = {
  run, get scenes() { return scenes; }, get sampleCount() { return sampleCount; }, sprites, load, ready, THREADS, generate, loadedMs: null, clock,
  cam, setCamera, WORLD_W, LAYOUT, SURROUND, FLOOR_TEX,
  get story() { return story; }, openStory, exitStory, seekStory, playText, parserState, stopStory, STORY_ONLY, diffuserMs: null,
  playV5Text, openV5Gold, v5: { parseV5, prepareV5, explainV5, splitSentences, v5Prompt, V5_PLANNER }, playTextV5, playTextParser, v5Run, get plannerSlot() { return plannerSlot; }, ensurePlanner, PLANNER_ID,
  crossOriginIsolated: self.crossOriginIsolated
};
const tLoad0 = now();
const PROMPT_PLACEHOLDER = $("prompt") ? $("prompt").placeholder : "";
paintOverlay();

// ------------------------------------------------------------------------------------------------ planner worker (one at a time)
// "-fast" bundles (int8 folded to fp32 at load, chunked, subset head: ~20x faster decode, same outputs) use their own worker; ?planner=smollm2-scene-v4 = old path.
// ensurePlanner(id) keeps exactly one planner worker alive: asking for the other bundle terminates the current worker (frees its wasm heap,
// ~0.5 GB) and starts the other one (chunks come from the Cache API after the first download). Generates go through plannerRequest: one
// sink at a time, messages carry the request id, a newer request aborts the older one in the worker.
const plannerSlot = { id: null, worker: null, ready: false, readyP: null, info: null, onProgress: null, loads: [] };
let plannerSink = null, activeReq = null, reqSeq = 0;
function ensurePlanner(id, onProgress = null) {
  if (plannerSlot.worker && plannerSlot.id === id) { plannerSlot.onProgress = onProgress; return plannerSlot.readyP; }
  if (plannerSlot.worker) {
    plannerSlot.worker.terminate();
    if (!plannerSlot.ready && plannerSlot.reject) plannerSlot.reject(new Error(`loading ${plannerSlot.id} was superseded by ${id}`));
    const r = activeReq; activeReq = null; plannerSink = null;
    if (r && r.onAbandon) r.onAbandon();
  }
  const t0 = now();
  const w = new Worker(id.endsWith("-fast") ? "./simple_planner_worker_fast.js" : "./simple_planner_worker.js", { type: "module" });
  Object.assign(plannerSlot, { id, worker: w, ready: false, info: null, onProgress });
  planner = w; ready.planner = false;
  Object.assign(load.plan, { loaded: 0, state: "connecting", err: null });
  load.plan.el.querySelector(".row span").textContent = `Planner: SmolLM2 scene-graph ${id === V5_ID ? "v5" : id === V4_ID ? "v4" : id} (int8, WASM)`;
  plannerSlot.readyP = new Promise((resolve, reject) => {
    plannerSlot.reject = reject;
    w.onmessage = (e) => {
      if (plannerSlot.worker !== w) return;
      const m = e.data;
      if (m.type === "progress") {
        load.plan.loaded = m.loaded; load.plan.total = Math.max(load.plan.total, m.total); load.plan.state = m.loaded >= m.total && m.total ? "initialising session" : "downloading"; paintOverlay();
        if (STORY_ONLY && !v5Run.busy) paintWriter();
        if (plannerSlot.onProgress) plannerSlot.onProgress(m.loaded, m.total);
      } else if (m.type === "ready") {
        Object.assign(plannerSlot, { ready: true, info: m });
        plannerSlot.loads.push({ id, ms: Math.round(now() - t0), workerMs: m.loadMs, cache: m.cache });
        ready.planner = true; load.plan.state = "ready"; load.plan.info = m; paintOverlay(); maybeHideOverlay(); paintWriter();
        resolve(m);
      } else if (m.type === "error" && !plannerSlot.ready) { load.plan.err = m.message; paintOverlay(); reject(new Error(m.message)); }
      else if (plannerSink) plannerSink(m);
    };
    w.onerror = (e) => { const msg = e.message || "planner worker failed to start"; load.plan.err = msg; paintOverlay(); if (!plannerSlot.ready) reject(new Error(msg)); };
  });
  plannerSlot.readyP.catch(() => {});
  w.postMessage({ type: "init", base: PLANNER_BASE, modelId: id, threads: THREADS.planner, lowMem: QS.get("lowmem") === "1" });
  return plannerSlot.readyP;
}
// one generate on the current planner: msg = { prompt, rows, maxNewTokens }; onMsg gets its gen / row / done / error messages;
// onAbandon runs if the worker is terminated (swapped) before it finishes
function plannerRequest(msg, onMsg, onAbandon = null, kind = "prompt") {
  if (activeReq) plannerSlot.worker.postMessage({ type: "abort", reqId: activeReq.id });
  const req = { id: ++reqSeq, kind, onAbandon };
  activeReq = req;
  plannerSink = (m) => {
    if (m.reqId != null && m.reqId !== req.id) return;   // (a stale request's last messages)
    if ((m.type === "done" || m.type === "error") && activeReq === req) activeReq = null;
    onMsg(m);
  };
  plannerSlot.worker.postMessage({ type: "generate", ...msg, reqId: req.id });
  return req;
}
function abortStoryRequest() {
  const r = activeReq;
  if (!r || r.kind !== "story") return;
  plannerSlot.worker.postMessage({ type: "abort", reqId: r.id });
  activeReq = null; plannerSink = null;
  if (r.onAbandon) r.onAbandon();
}
diffuser = new Worker("./simple_diffuser_worker.js", { type: "module" });
diffuser.onmessage = (e) => {
  const m = e.data;
  if (m.type === "progress") { load.diff.loaded = m.loaded; load.diff.total = Math.max(load.diff.total, m.total); load.diff.state = m.loaded >= m.total && m.total ? "compiling session" : "downloading"; paintOverlay(); }
  else if (m.type === "vocab") { vocabSet = new Set(m.words); }
  else if (m.type === "ready") { ready.diffuser = true; load.diff.state = "ready"; load.diff.info = m; paintOverlay(); diffuserReadyResolve(); maybeHideOverlay(); }
  else if (m.type === "error" && !ready.diffuser) { load.diff.err = m.message; paintOverlay(); failDiffuserWaiters(m.message); }
  else onDiffuserMsg(e);
};
diffuser.onerror = (e) => {
  const msg = e.message || (ready.diffuser ? "the sprite worker crashed (out of memory?)" : "diffuser worker failed to start");
  if (!ready.diffuser) { load.diff.err = msg; paintOverlay(); failDiffuserWaiters(msg); }
  else { inflight.clear(); failSpriteWaiters("the sprite model failed: " + msg); }
};
ensurePlanner(PLANNER_ID);
diffuser.postMessage({ type: "init", base: HF_PIXEL_BASE, variant: VARIANT, threads: THREADS.diffuser, ortUrl: ORT_URL, wasmDir: ORT_WASM_DIR });
loadVocabPriors(new URL("./vocab_priors.json", location.href).href).then((p) => { priors = p; }).catch(() => { priors = null; });
loadStoryIndex();
checkParser();
if (QS.get("story")) openStory(QS.get("story").replace(/[^a-z0-9_-]/gi, ""));
else if (QS.get("v5gold") != null) openV5Gold(Number(QS.get("v5gold")) || 0);
