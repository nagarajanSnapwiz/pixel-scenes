// scene_surround.js -- sprite-based surroundings: the sprite model draws the ENVIRONMENT too (rocks, trees, crystals, shelves ...), and
// a few diffused 16x16 sprites are scattered / tiled as world-space layers with the camera's parallax.
//
// ES module, no DOM. Three parts:
//   1. spec      `surround <role>: <caption>[, <caption>]{0,2}` lines (role = far | ceiling | ground | fore; caption <= 4 vocab words),
//                parsed / repaired here for scene_compiler.js, and a deterministic rule set (keywords of setting + layer words -> biome
//                -> captions) used ONLY when a scene has no surround line at all. Either way the result is the same shape:
//                { roles: { ground?: [captions], ceiling?: [...], far?: [...], fore?: [...] }, source: 'explicit' | 'rules', biome, aquatic }
//   2. plan      buildSurroundPlan(): deterministic instances (scene seed) of the role sprites, in LAYER coordinates of their parallax
//                layer (scene_camera.js), with their bitmaps (scaled, flipped, tinted) baked once. Missing sprites are skipped, so a
//                scene renders before its surround sprites arrive and simply gains them on the next plan.
//   3. draw      drawSurroundBack / drawSurroundFront / surroundItemDraw (called by scene_render.drawSceneBuffer). Every instance is
//                shifted by its own layer's integer offset (ground: the offset of its foot row, exactly like the characters).
//
// Layers (factor = parallax, see PARALLAX in scene_camera.js):
//   far      small instances along the horizon row, tinted toward the far / sky colour     factor 0.3 (indoors: the wall's 0.45)
//   ground   scatter on the ground plane at a few depth strips, small + hazy near the horizon, larger near the bottom; y-sorted with
//            the characters (merged into the sprite list by foot row). The action lane (where the cast walks) is kept sparse, and
//            instances in front of the lane are kept short enough not to cover the actors' bodies.      factor = rowF[foot row]
//   fore     occasional big, dark instances cut by the bottom edge (replaces the procedural grass strip)       factor 1.4
//   ceiling  enclosed scenes: a ragged dark fill at the top edge, a dense back row hanging from it (factor 0.6) and a sparser,
//            bigger, darker front row (factor 1.15, drawn over the characters). Upright sprites are flipped vertically so they hang;
//            lamps / lanterns / chandeliers hang sparse on a cord instead.
import { buildBitmap } from "./scene_anim.js";
import { PARALLAX, VIEW_W, VIEW_H, makeParallax, layerOffset } from "./scene_camera.js";

export const SURROUND_ROLES = Object.freeze(["far", "ceiling", "ground", "fore"]);   // canonical line order (training/SPEC_v5.md)
export const SURROUND_MAX_CAPTIONS = 3;
export const SURROUND_MAX_WORDS = 4;
export const CEIL_F = Object.freeze({ back: 0.6, front: 1.15 });

function hashString(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}
function mulberry32(seed) {
  let a = (seed >>> 0) || 1;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const WORD_RE = /[a-z0-9]+(?:[-'][a-z0-9]+)*/g;
const asSet = (v) => (!v ? null : v instanceof Set ? v : new Set(Array.isArray(v) ? v : Object.keys(v)));

// =============================================================================================
// 1. SPEC: surround lines
// =============================================================================================
// One caption: lowercase words, out-of-vocab words dropped (when a vocab is given), at most 4 words (the LAST four: the head noun ends
// the phrase). '' when nothing is left.
export function cleanSurroundCaption(text, vocab = null) {
  const V = asSet(vocab);
  let ws = String(text ?? "").toLowerCase().match(WORD_RE) || [];
  if (V) ws = ws.filter((w) => V.has(w));
  return ws.slice(-SURROUND_MAX_WORDS).join(" ");
}
export const isSurroundLine = (line) => /^\s*surround\b/i.test(String(line ?? ""));
// `surround <role>: a, b, c` -> { role, captions } | null (unknown role, no colon, no usable caption = malformed -> null)
export function parseSurroundLine(line, vocab = null) {
  const m = /^\s*surround\s+([a-z_]+)\s*:\s*(.*?)\s*$/i.exec(String(line ?? "").replace(/#.*$/, ""));
  if (!m) return null;
  const role = m[1].toLowerCase();
  if (!SURROUND_ROLES.includes(role)) return null;
  const caps = [];
  for (const part of m[2].split(",")) {
    const c = cleanSurroundCaption(part, vocab);
    if (c && !caps.includes(c)) caps.push(c);
  }
  return caps.length ? { role, captions: caps.slice(0, SURROUND_MAX_CAPTIONS) } : null;
}
// list of {role, captions} -> canonical lines (role order far, ceiling, ground, fore; first line of a role wins)
export function formatSurroundLines(list) {
  const byRole = new Map();
  for (const s of list || []) if (s && SURROUND_ROLES.includes(s.role) && !byRole.has(s.role) && s.captions && s.captions.length) byRole.set(s.role, s.captions);
  return SURROUND_ROLES.filter((r) => byRole.has(r)).map((r) => `surround ${r}: ${byRole.get(r).join(", ")}`);
}

// =============================================================================================
// 1b. RULES (only when the scene has no surround line): setting + layer words -> biome -> captions
// =============================================================================================
// Captions were picked by looking at what the sprite model draws for them (all in its vocab). "crystal stalactite" / "stalactite" come
// out as wands and keys, so crystal ceilings use an upside-down "crystal cluster" instead.
const B = (id, keys, roles, extra = {}) => ({ id, keys, ...roles, ...extra });
export const BIOMES = [
  B("crystal", ["crystal", "crystals", "gem", "gems", "amethyst", "quartz", "geode", "jewel"], { ground: ["crystal rock", "crystal cluster"], far: ["crystal rock"], fore: ["crystal cluster"], ceiling: ["crystal cluster"] }, { colorable: true }),
  B("mushroom", ["mushroom", "mushrooms", "fungus", "fungi", "toadstool", "shroom"], { ground: ["giant mushroom", "glowing blue mushroom", "purple mushroom"], far: ["red mushroom"], fore: ["giant mushroom"], ceiling: ["hanging vine", "cave rock"] }, { colorable: true }),
  B("ice", ["ice", "icy", "glacier", "frozen", "arctic", "igloo", "tundra"], { ground: ["ice crystal", "snowy rock"], far: ["snowy pine tree"], fore: ["snowy rock"], ceiling: ["icicle"] }),
  B("reef", ["reef", "coral", "underwater", "seabed", "seafloor", "undersea", "ocean", "aquarium", "lagoon"], { ground: ["coral", "red coral", "kelp"], far: ["coral"], fore: ["kelp"], ceiling: ["kelp"] }, { aquatic: true, colorable: true }),
  B("library", ["library", "study", "bookstore", "archive", "books", "bookshelf"], { ground: ["stack of books", "potted plant"], far: ["bookshelf"], fore: ["bookshelf"], ceiling: ["chandelier"] }, { indoor: true }),
  B("dungeon", ["dungeon", "crypt", "catacomb", "catacombs", "prison", "cellar", "sewer", "tomb", "vault"], { ground: ["barrel", "wooden crate", "skull"], far: ["stone pillar"], fore: ["barrel"], ceiling: ["stone rubble"] }, { indoor: true }),
  B("ruins", ["ruin", "ruins", "ruined", "temple", "ancient", "pillar", "pillars", "column", "columns", "colosseum"], { ground: ["broken stone pillar", "stone rubble", "stone pillar"], far: ["stone pillar"], fore: ["stone rubble"], ceiling: ["stone rubble"] }),
  B("graveyard", ["graveyard", "cemetery", "grave", "graves", "tombstone", "haunted", "spooky"], { ground: ["tombstone", "dead tree"], far: ["dead tree"], fore: ["tombstone"], ceiling: ["cobweb"] }),
  B("volcano", ["volcano", "volcanic", "lava", "magma", "inferno", "hell"], { ground: ["lava rock", "boulder"], far: ["lava rock"], fore: ["lava rock"], ceiling: ["lava rock"] }),
  B("snow", ["snow", "snowy", "winter", "snowfield", "blizzard"], { ground: ["snowy pine tree", "snowy rock"], far: ["snowy pine tree"], fore: ["snowy rock"], ceiling: ["icicle"] }, { weight: 2 }),
  B("desert", ["desert", "dune", "dunes", "sand", "sandy", "canyon", "badlands", "wasteland", "oasis", "mesa"], { ground: ["desert rock", "cactus"], far: ["desert rock"], fore: ["desert rock"], ceiling: ["desert rock"] }),
  B("beach", ["beach", "shore", "island", "coast", "seaside", "tropical", "jungle"], { ground: ["palm tree", "sea rock"], far: ["palm tree"], fore: ["sea rock"], ceiling: ["hanging vine"] }),
  B("swamp", ["swamp", "marsh", "bog", "bayou", "wetland"], { ground: ["dead tree", "mossy rock", "tall grass"], far: ["dead tree"], fore: ["tall grass"], ceiling: ["hanging vine"] }),
  B("autumn", ["autumn", "fall"], { ground: ["autumn tree", "dry bush"], far: ["autumn tree"], fore: ["dry bush"], ceiling: ["hanging vine"] }, { weight: 2 }),
  B("forest", ["forest", "woods", "wood", "woodland", "pine", "pines", "trees", "grove", "taiga", "treeline"], { ground: ["pine tree", "bush"], far: ["pine tree"], fore: ["bush"], ceiling: ["hanging vine"] }, { dark: { ground: ["dark pine tree", "dark bush"], far: ["dark pine tree"], fore: ["dark bush"] } }),
  B("savanna", ["savanna", "savannah", "safari", "plains", "prairie", "steppe"], { ground: ["acacia tree", "dry bush"], far: ["acacia tree"], fore: ["dry bush"], ceiling: ["hanging vine"] }),
  B("mountain", ["mountain", "mountains", "cliff", "cliffs", "rocky", "hills", "valley", "peak"], { ground: ["boulder", "pine tree"], far: ["pine tree"], fore: ["boulder"], ceiling: ["cave rock"] }),
  B("farm", ["farm", "barn", "ranch", "farmland", "hay"], { ground: ["haystack", "green bush"], far: ["oak tree"], fore: ["tall grass"], ceiling: ["wooden beam"] }),
  B("cave", ["cave", "caves", "cavern", "caverns", "grotto", "mine", "mines", "tunnel", "tunnels", "underground", "lair", "den"], { ground: ["cave rock", "boulder"], far: ["cave rock"], fore: ["boulder"], ceiling: ["cave rock"] }),
  B("room", ["room", "bedroom", "kitchen", "house", "home", "office", "attic", "shop", "store", "tavern", "inn", "cabin", "hall", "castle", "interior", "indoors", "classroom", "warehouse", "workshop"], { ground: ["wooden crate", "potted plant", "barrel"], far: ["bookshelf"], fore: ["wooden crate"], ceiling: ["chandelier"] }, { indoor: true }),
  B("meadow", ["meadow", "field", "fields", "park", "garden", "grass", "grassland", "lawn", "hill", "countryside", "village", "river", "lake", "pond"], { ground: ["green bush", "flower", "oak tree"], far: ["oak tree"], fore: ["tall grass"], ceiling: ["hanging vine"] }),
];
const BIOME_BY_ID = new Map(BIOMES.map((b) => [b.id, b]));
// words that make a scene enclosed (a ceiling band) -- caves, mines, tunnels, dungeons, interiors
export const ENCLOSED_WORDS = new Set(["cave", "caves", "cavern", "caverns", "grotto", "mine", "mines", "tunnel", "tunnels", "underground", "dungeon", "crypt",
  "catacomb", "catacombs", "sewer", "cellar", "basement", "vault", "tomb", "lair", "den", "interior", "indoors", "inside", "room", "bedroom", "kitchen",
  "library", "hall", "attic", "office", "tavern", "inn", "classroom", "warehouse", "workshop", "prison", "bunker", "burrow"]);
const COLOR_WORDS = new Set(["red", "blue", "purple", "violet", "green", "pink", "golden", "gold", "orange", "yellow", "cyan", "teal", "white", "black", "silver", "turquoise"]);
const singular = (w) => (w.length > 3 && w.endsWith("s") && !w.endsWith("ss") ? w.slice(0, -1) : w);

// layer lines + snowfall counted as a snow layer word (a "pine forest" with `weather: snow` is a snowy forest)
const sceneLayers = (graph) => [...((graph && graph.layers) || []), ...(graph && (graph.weather === "snow") ? [{ role: "weather", words: "snow" }] : [])];
// tokens of the scene text the rules look at: setting (weight 2) and every non-sky layer (weight 1)
function sceneWords(setting, layers) {
  const out = [];
  for (const w of String(setting || "").toLowerCase().match(WORD_RE) || []) out.push({ w, k: 2 });
  for (const l of layers || []) {
    if (!l || l.role === "sky") continue;
    for (const w of String(l.words || "").toLowerCase().match(WORD_RE) || []) out.push({ w, k: 1 });
  }
  return out;
}

// pick the biome: most keyword weight wins (setting words 2, layer words 1, times the biome's weight: snow / autumn count double, they
// modify a forest or a park), ties go to the earlier (more specific) entry; none -> outdoor meadow / indoor room
// A generic place (cave, mine, meadow, hills) takes its material from the objects when one of them names a specific one: "an astronaut
// in crystal mines" is planned as `setting: mine` + `obj crystals: crystal x5`, and its surroundings should be crystal, not plain rock.
const GENERIC = new Set(["cave", "meadow", "mountain"]);
const MATERIAL = new Set(["crystal", "mushroom", "ice", "reef", "volcano"]);
export function pickBiome(setting, layers, { indoor = false, objs = [] } = {}) {
  const b = pickBiomeText(setting, layers, { indoor });
  if (!GENERIC.has(b.id) || !objs || !objs.length) return b;
  const ws = objs.flatMap((o) => String((o && (o.caption || o.prompt)) || "").toLowerCase().match(WORD_RE) || []);
  return BIOMES.find((x) => MATERIAL.has(x.id) && ws.some((w) => x.keys.includes(w) || x.keys.includes(singular(w)))) || b;
}
const SEASONED = new Set(["forest", "meadow", "mountain", "savanna", "farm", "swamp"]);
function pickBiomeText(setting, layers, { indoor = false } = {}) {
  const ws = sceneWords(setting, layers);
  let best = null, bestScore = 0;
  const score = new Map();
  for (const b of BIOMES) {
    let s = 0;
    for (const { w, k } of ws) if (b.keys.includes(w) || b.keys.includes(singular(w))) s += k * (b.weight || 1);
    score.set(b.id, s);
    if (s > bestScore) { best = b; bestScore = s; }
  }
  if (!best) best = BIOME_BY_ID.get(indoor ? "room" : "meadow");
  // seasons modify a plain vegetated place: any snow word turns a forest / meadow / hills into the snowy version, autumn likewise
  if (SEASONED.has(best.id)) for (const id of ["snow", "autumn"]) if (score.get(id) > 0) return BIOME_BY_ID.get(id);
  return best;
}

export function isEnclosed(setting, layers, { indoor = false, biome = null } = {}) {
  if (indoor) return true;
  if (biome && biome.indoor) return true;
  return sceneWords(setting, layers).some(({ w }) => ENCLOSED_WORDS.has(w) || ENCLOSED_WORDS.has(singular(w)));
}

// Deterministic captions for one scene: { roles, source: 'rules', biome, aquatic }. graph = { setting, layers: [{role, words}] }.
//   - biome captions; a dark forest uses the biome's `dark` variant
//   - a colour word in the setting / layer text (purple crystal cave) is put in front of every caption of a colourable biome
//   - ceiling only for enclosed scenes
//   - every word must be in the sprite vocab (when given); captions that lose their head noun are dropped
export function deriveSurround(graph, { vocab = null, indoor = false } = {}) {
  const V = asSet(vocab);
  const setting = graph && graph.setting ? graph.setting : "";
  const layers = sceneLayers(graph);
  const biome = pickBiome(setting, layers, { indoor, objs: (graph && graph.objs) || [] });
  const enclosed = isEnclosed(setting, layers, { indoor, biome });
  const ws = sceneWords(setting, layers).map((x) => x.w);
  const dark = ws.includes("dark") || ws.includes("gloomy") || ws.includes("haunted");
  const color = biome.colorable ? ws.find((w) => COLOR_WORDS.has(w) && (!V || V.has(w))) : null;
  const src = dark && biome.dark ? { ...biome, ...biome.dark } : biome;
  const roles = {};
  const fix = (cap) => {
    let c = cap;
    if (color && !c.split(" ").some((w) => COLOR_WORDS.has(w))) c = `${color} ${c}`;
    const head = c.split(" ").pop();
    const out = cleanSurroundCaption(c, V);
    return out && out.split(" ").pop() === head ? out : cleanSurroundCaption(cap, V);
  };
  for (const role of SURROUND_ROLES) {
    if (role === "ceiling" && !enclosed) continue;
    const list = [];
    for (const cap of src[role] || []) { const c = fix(cap); if (c && !list.includes(c)) list.push(c); }
    if (list.length) roles[role] = list.slice(0, SURROUND_MAX_CAPTIONS);
  }
  return { roles, source: "rules", biome: biome.id, aquatic: !!biome.aquatic, enclosed };
}

// The surround of a parsed scene graph: its explicit lines when it has ANY (the model decides: roles it left out stay empty), else the
// rules. graph.surround = [{role, captions}] (parseSceneGraph).
export function resolveSurround(graph, { vocab = null, indoor = false } = {}) {
  const explicit = graph && Array.isArray(graph.surround) ? graph.surround.filter((s) => s && SURROUND_ROLES.includes(s.role) && s.captions && s.captions.length) : [];
  if (explicit.length) {
    const roles = {};
    for (const s of explicit) if (!roles[s.role]) roles[s.role] = s.captions.slice(0, SURROUND_MAX_CAPTIONS);
    const biome = pickBiome(graph.setting, sceneLayers(graph), { indoor, objs: graph.objs || [] });
    return { roles, source: "explicit", biome: biome.id, aquatic: !!biome.aquatic, enclosed: !!roles.ceiling };
  }
  return deriveSurround(graph, { vocab, indoor });
}

// =============================================================================================
// 1c. SPRITES to queue: per role caption one or more seeds (variation). Variant 0 is the plain caption (key = caption, the page's
// usual seed hashString(key)), so a surround caption that is also an object caption shares its sprite.
// =============================================================================================
const SEEDS_PER = { ground: [3, 2, 1], ceiling: [2, 1, 1], far: [1, 1, 1], fore: [1, 1, 1] };
export const variantKey = (caption, v) => (v ? `${caption} #${v + 1}` : caption);
export function surroundVariants(sur, role) {
  const caps = (sur && sur.roles && sur.roles[role]) || [];
  const n = (SEEDS_PER[role] || [1])[Math.min(caps.length, 3) - 1] || 1;
  const out = [];
  for (const caption of caps) for (let v = 0; v < n; v++) out.push({ key: variantKey(caption, v), caption, seed: hashString(variantKey(caption, v)), role });
  return out;
}
export function surroundKeys(sur) {
  const seen = new Map();
  for (const role of SURROUND_ROLES) for (const it of surroundVariants(sur, role)) if (!seen.has(it.key)) seen.set(it.key, it);
  return [...seen.values()];
}

// =============================================================================================
// 2. PLAN
// =============================================================================================
// real-world size class of a caption (1 tiny .. 4 large), from its head noun and size adjectives
const SIZE_BY_HEAD = {
  tree: 4, pine: 4, palm: 4, pillar: 3, column: 3, bookshelf: 3, boulder: 3, haystack: 3, tombstone: 2, rock: 2, bush: 2, cactus: 3, crystal: 2, cluster: 2,
  coral: 2, kelp: 3, seaweed: 2, crate: 2, barrel: 2, plant: 2, mushroom: 2, rubble: 2, books: 1, starfish: 1, skull: 1, flower: 1, grass: 1, chandelier: 2,
  lantern: 1, lamp: 1, icicle: 2, vine: 2, cobweb: 2, beam: 2, fern: 1, shell: 1, chair: 2, statue: 3, stump: 2, log: 2,
};
export function captionSize(caption) {
  const ws = String(caption || "").split(" ");
  let s = SIZE_BY_HEAD[ws[ws.length - 1]] || 2;
  if (ws.some((w) => w === "giant" || w === "huge" || w === "big" || w === "tall" || w === "large")) s += 1;
  if (ws.some((w) => w === "small" || w === "tiny" || w === "little")) s -= 1;
  return clamp(s, 1, 4);
}
const HANG_OBJECT = /\b(lantern|lamp|chandelier|light|lights)\b/;
const BASE = { 1: 1.0, 2: 1.45, 3: 2.0, 4: 2.75 };
const quant = (s, max = 3) => (s < 0.75 ? 0.5 : clamp(Math.round(s), 1, max));

const hexRgb = (c) => (Array.isArray(c) ? c : [128, 128, 128]);
// baked bitmap: scaled (EPX path of buildBitmap), optional flips, colour multiply + mix toward a colour
function bake(sprite, s, { flipX = false, flipY = false, mul = 1, mix = null, k = 0 } = {}) {
  const half = s === 0.5 && sprite.half;
  const w = half ? sprite.half.trimW : Math.max(1, Math.round(sprite.trimW * s));
  const h = half ? sprite.half.trimH : Math.max(1, Math.round(sprite.trimH * s));
  const b = buildBitmap(sprite, w, h, !!half, flipX);
  const d = b.data;
  if (flipY) {
    const row = new Uint8ClampedArray(w * 4);
    for (let y = 0; y < (h >> 1); y++) {
      const a = y * w * 4, z = (h - 1 - y) * w * 4;
      row.set(d.subarray(a, a + w * 4)); d.copyWithin(a, z, z + w * 4); d.set(row, z);
    }
  }
  if (mul !== 1 || (mix && k > 0)) {
    const m = mix || [0, 0, 0];
    for (let i = 0; i < d.length; i += 4) {
      if (!d[i + 3]) continue;
      d[i] = d[i] * mul * (1 - k) + m[0] * k; d[i + 1] = d[i + 1] * mul * (1 - k) + m[1] * k; d[i + 2] = d[i + 2] * mul * (1 - k) + m[2] * k;
    }
  }
  return b;
}
// does the sprite point up (mass at the bottom)? then it is flipped vertically to hang from a ceiling
function pointsUp(sprite) {
  const { rgba, trimX, trimY, trimW, trimH } = sprite;
  let top = 0, bot = 0;
  for (let y = 0; y < trimH; y++) for (let x = 0; x < trimW; x++) {
    if (!rgba[((trimY + y) * 16 + trimX + x) * 4 + 3]) continue;
    if (y < trimH / 3) top++; else if (y >= (2 * trimH) / 3) bot++;
  }
  return bot > top * 1.15;
}
const darkest = (sprite) => {
  let best = null, bl = 1e9;
  const d = sprite.rgba;
  for (let i = 0; i < d.length; i += 4) { if (!d[i + 3]) continue; const l = d[i] * 0.3 + d[i + 1] * 0.59 + d[i + 2] * 0.11; if (l < bl) { bl = l; best = [d[i], d[i + 1], d[i + 2]]; } }
  return best || [20, 20, 24];
};
const TIME_MUL = { day: 1, dawn: 0.9, dusk: 0.82, night: 0.62 };

// lane: { y0, y1 } foot rows where the cast walks (kept sparse); avoid: [{ x0, x1, y0, y1, yFoot, f }] boxes of static objects in their
// layer coordinates (no instance is put in FRONT of one of them, covering it).
// opts: { resolvedBands, worldW, seed, lane, avoid, getSprite(key) -> analysed sprite | null, time }
// -> { ground, far, fore, ceilBack, ceilFront, fill, keys, missing, enclosed }
export function buildSurroundPlan(sur, opts = {}) {
  const bands = opts.resolvedBands || [];
  const par = makeParallax(bands, opts.worldW || VIEW_W);
  const H = VIEW_H, hz = par.hz;
  const get = typeof opts.getSprite === "function" ? opts.getSprite : () => null;
  const baseSeed = hashString(`surround|${opts.seed ?? 1}|${JSON.stringify((sur && sur.roles) || {})}`);
  const plan = { ground: [], far: [], fore: [], ceilBack: [], ceilFront: [], fill: null, keys: surroundKeys(sur).map((k) => k.key), missing: 0, enclosed: !!(sur && sur.roles && sur.roles.ceiling), par };
  if (!sur || !sur.roles) return plan;
  const tMul = TIME_MUL[opts.time] || 1;
  const pool = (role) => {
    const vs = surroundVariants(sur, role).map((v) => ({ ...v, sprite: get(v.key) }));
    plan.missing += vs.filter((v) => !v.sprite).length;
    return vs.filter((v) => v.sprite);
  };
  const solid = bands.filter((b) => !b.isOverlay);
  const bandAt = (y) => solid.find((b) => y >= b.yTopPx && y < b.yEndPx) || solid[solid.length - 1] || null;
  const top = solid[0] || null;
  const above = [...solid].reverse().find((b) => b.yEndPx <= hz + 1) || top;   // band right above the horizon (far / wall / sky)
  const bottom = solid[solid.length - 1] || null;
  const groundCol = bottom ? bottom.c0 : [80, 80, 80];
  // enclosed scene drawn with a sky band (a cave planned outdoors): the sky becomes a dark rock wall in the ceiling sprite's darkest
  // colour (plan.sky, applied by drawSceneBuffer through surroundBands), so no daylight shows between the stalactites
  const cVs = pool("ceiling");
  const skyBand = top && top.id === "sky" && top.prim === "gradient" ? top : null;
  if (cVs.length && skyBand && !cVs.every((v) => HANG_OBJECT.test(v.caption))) {
    const dk = darkest(cVs[0].sprite);
    const c0 = dk.map((c, i) => Math.round((c * 0.4 + groundCol[i] * 0.12) * tMul));
    const c1 = dk.map((c, i) => Math.round((c * 0.45 + groundCol[i] * 0.6) * tMul));
    plan.sky = { c0, c1 };
  }
  const waterBand = solid.find((b) => b.prim === "ripples");
  if (!plan.sky && sur.aquatic && skyBand && waterBand) {   // under the sea: the sky band becomes deep water above the seabed
    plan.sky = { c0: waterBand.c0.map((c) => Math.round(c * 0.55 * tMul)), c1: waterBand.c0.map((c, i) => Math.round((c * 0.8 + waterBand.c1[i] * 0.2) * tMul)) };
  }
  const aboveC = above && plan.sky && above === skyBand ? plan.sky : above;
  const horizonCol = aboveC ? (above.prim === "gradient" ? aboveC.c1 : aboveC.c0) : [150, 160, 180];
  const indoorTop = !!(above && (above.id === "wall" || above.role === "wall"));
  const lane = opts.lane && Number.isFinite(opts.lane.y0) ? opts.lane : null;
  const avoid = Array.isArray(opts.avoid) ? opts.avoid : [];
  const pick = (vs, r) => vs[Math.floor(r * vs.length) % vs.length];

  // ---------------------------------------------------------------- far row (along the horizon)
  const farVs = pool("far");
  if (farVs.length && hz > 4) {
    const f = indoorTop ? PARALLAX.horizon : PARALLAX.far;
    const LW = par.genW(f);
    const rnd = mulberry32(baseSeed ^ 0x51f0);
    let x = -Math.floor(rnd() * 10), clump = 0;
    while (x < LW) {
      const v = pick(farVs, rnd());
      const tall = captionSize(v.caption) >= 3;
      const s = indoorTop ? quant(BASE[captionSize(v.caption)] * 0.7) : 0.5;
      const bmp = bake(v.sprite, s, { flipX: rnd() < 0.5, mul: tMul * (0.92 + rnd() * 0.12), mix: indoorTop ? groundCol : horizonCol, k: indoorTop ? 0.18 : 0.5 });
      const dy = indoorTop ? 0 : Math.floor(rnd() * 2);
      plan.far.push({ key: v.key, x, y: hz + 1 + dy - bmp.h, yFoot: hz + 1 + dy, f, bmp });
      // trees: a loose treeline with the odd gap; low things (rocks, mushrooms): clumps of 1-4 with open ground between them, so the
      // row never reads as a bead chain; indoors: furniture along the wall. Every step is random (no repetition period).
      let gap;
      if (indoorTop) gap = bmp.w * (1.4 + rnd() * 2.6);
      else if (tall) gap = rnd() < 0.2 ? bmp.w * (2.5 + rnd() * 3) : bmp.w * (0.55 + rnd() * 1.1);
      else if (clump > 0 && rnd() < 0.6) { gap = bmp.w * (0.45 + rnd() * 0.35); clump--; }
      else { gap = bmp.w * (2 + rnd() * 5); clump = Math.floor(rnd() * 3); }
      x += Math.max(2, Math.round(gap));
    }
  }

  // ---------------------------------------------------------------- ground scatter (depth strips)
  const gVs = pool("ground");
  const rowOK = (y) => { const b = bandAt(y); return !!b && (b.prim === "speckle" || b.prim === "perspective_grid" || (sur.aquatic && b.prim === "ripples")); };
  if (gVs.length && hz < H - 8) {
    const STRIPS = [0.05, 0.2, 0.4, 0.66, 0.93];
    STRIPS.forEach((t0, si) => {
      const rnd = mulberry32(baseSeed ^ Math.imul(si + 1, 0x9E3779B1));
      const span = H - 1 - hz;
      let x = -Math.floor(rnd() * 24);
      const yC = hz + t0 * span;
      const f0 = par.rowFactor(Math.round(yC)), LW0 = par.layerW(f0);
      let guard = 0;
      while (x < LW0 && guard++ < 400) {
        const v = pick(gVs, rnd());
        const yFoot = clamp(Math.round(yC + (rnd() - 0.5) * span * 0.1), hz + 2, H - 1);
        const t = (yFoot - hz) / Math.max(1, span);
        const size = captionSize(v.caption);
        let s = quant(BASE[size] * (0.35 + 0.75 * t));
        const inLane = lane && yFoot >= lane.y0 && yFoot <= lane.y1;
        const r1 = rnd(), r2 = rnd(), r3 = rnd();
        let keep = rowOK(yFoot) && !(inLane && r1 > 0.12);
        // in front of the lane: short enough that the actors' bodies stay visible (their feet may be covered a little)
        if (keep && lane && yFoot > lane.y1) {
          const room = yFoot - lane.y1 + 4;
          if (heightAt(v.sprite, s) > room && s >= 2) s -= 1;   // one step smaller at most: a tiny tree up front reads as a wrong scale
          if (heightAt(v.sprite, s) > room) keep = false;
        }
        const haze = 0.5 * Math.pow(1 - t, 1.6);
        const bmp = keep ? bake(v.sprite, s, { flipX: r2 < 0.5, mul: tMul * (0.88 + r3 * 0.2) * (0.86 + 0.14 * t), mix: haze > 0.02 ? horizonCol : groundCol, k: haze > 0.02 ? haze : 0.08 }) : null;
        const w = bmp ? bmp.w : widthAt(v.sprite, s);
        if (keep) {
          const f = par.rowFactor(yFoot), LW = par.layerW(f);
          const xl = Math.round((x / LW0) * LW);   // same fraction of the (slightly different) layer of the jittered row
          const box = { x0: xl, x1: xl + w, y0: yFoot - bmp.h, y1: yFoot };
          const hides = avoid.some((a) => yFoot >= a.yFoot - 1 && box.x1 > a.x0 + 2 && box.x0 < a.x1 - 2 && box.y0 < a.y1 && box.y1 > a.y0);
          if (!hides) plan.ground.push({ key: v.key, x: xl, y: yFoot - bmp.h, yFoot, f, bmp, band: bandAt(yFoot), shadow: t > 0.15 });
        }
        // spacing grows with depth (bigger sprites, fewer of them); clusters of 2 now and then
        const step = rnd() < 0.2 ? w * (0.5 + rnd() * 0.4) : Math.max(w * 1.4, (24 + 60 * t0) * (0.7 + rnd() * 1.2));
        x += Math.max(3, Math.round(step));
      }
    });
    plan.ground.sort((a, b) => a.yFoot - b.yFoot || a.x - b.x);
  }

  // ---------------------------------------------------------------- foreground (factor 1.4, cut by the bottom edge)
  const fVs = pool("fore");
  if (fVs.length) {
    const f = PARALLAX.fg, LW = par.genW(f);
    const rnd = mulberry32(baseSeed ^ 0x7a3c);
    let x = Math.floor(rnd() * 70) - 20;
    const dark = groundCol.map((c) => c * 0.3);
    // the cast stands near the middle of the resting view (the static camera, and where pan / follow start), so the framing shapes keep
    // out of its middle half there: a dark silhouette right under a character reads as the thing it stands on
    const rest = layerOffset((opts.worldW || VIEW_W) / 2 - VIEW_W / 2, f), mid0 = rest + VIEW_W / 4, mid1 = rest + (VIEW_W * 3) / 4;
    while (x < LW) {
      const v = pick(fVs, rnd());
      const s = clamp(Math.round(BASE[captionSize(v.caption)] * 1.5), 3, 4);
      const bmp = bake(v.sprite, s, { flipX: rnd() < 0.5, mul: 0.4 * tMul, mix: dark, k: 0.55 });   // near-silhouette: a framing shape, not a muddy blob
      if (x + bmp.w > mid0 && x < mid1) { x = Math.round(mid1 + rnd() * 20); continue; }
      const show = clamp(Math.round(bmp.h * (0.35 + rnd() * 0.25)), 12, 24);
      plan.fore.push({ key: v.key, x, y: H - show, yFoot: H - show + bmp.h, f, bmp });
      x += Math.round(bmp.w + 110 + rnd() * 150);
    }
  }

  // ---------------------------------------------------------------- ceiling
  if (cVs.length) {
    const hangObj = cVs.every((v) => HANG_OBJECT.test(v.caption));
    const topCol = top ? top.c0 : [40, 40, 50];
    const dk = darkest(cVs[0].sprite);
    const fillCol = hangObj ? topCol.map((c) => c * 0.45) : [0, 1, 2].map((i) => (dk[i] * 0.45 + topCol[i] * 0.25) * tMul);
    // ragged fill, in the back row's layer columns
    const fb = CEIL_F.back, LWb = par.genW(fb);
    const rf = mulberry32(baseSeed ^ 0xc311);
    const thick = new Uint8Array(LWb + 1);
    const base = hangObj ? 5 : 4;
    // rock ceilings: lumps (control points every 10-30 px, 0-9 px deep, linear between them) + 1 px jitter; a room: a flat beam
    let cx = 0, ch = rf() * 9, nx = 10 + rf() * 20, nh = rf() * 9, cur = 0;
    for (let i = 0; i <= LWb; i++) {
      if (i >= nx) { cx = nx; ch = nh; nx = cx + 10 + rf() * 20; nh = rf() < 0.3 ? rf() * 2 : rf() * 9; }
      if (rf() < 0.2) cur = clamp(cur + (rf() < 0.5 ? -1 : 1), -1, 1);
      thick[i] = hangObj ? base : Math.round(base + ch + (nh - ch) * ((i - cx) / (nx - cx)) + cur);
    }
    plan.fill = { f: fb, thick, col: fillCol.map((c) => Math.round(c)), edge: fillCol.map((c) => Math.round(c * 1.35 + 8)) };
    // back row: hangs from the fill
    const rb = mulberry32(baseSeed ^ 0xbac4);
    let x = -Math.floor(rb() * 12);
    while (x < LWb) {
      const v = pick(cVs, rb());
      const lamp = HANG_OBJECT.test(v.caption);
      const s = lamp ? 1 : quant(BASE[captionSize(v.caption)] * 0.75, 2);
      const flipY = !lamp && pointsUp(v.sprite);
      const bmp = bake(v.sprite, s, { flipX: rb() < 0.5, flipY, mul: tMul * (0.7 + rb() * 0.15), mix: topCol, k: 0.3 });
      const col = Math.max(0, Math.min(LWb, x + (bmp.w >> 1)));
      const cord = lamp ? 3 + Math.floor(rb() * 10) : 0;
      plan.ceilBack.push({ key: v.key, x, y: thick[col] - 1 - (lamp ? 0 : Math.floor(rb() * 2)) + cord, yFoot: 0, f: fb, bmp, cord, cordCol: plan.fill.edge });
      x += Math.max(2, Math.round(lamp ? 50 + rb() * 70 : bmp.w * (0.5 + rb() * 0.7)));
    }
    // front row: bigger, darker, partly above the frame, with gaps
    if (!hangObj) {
      const ff = CEIL_F.front, LWf = par.genW(ff);
      const rr = mulberry32(baseSeed ^ 0xf407);
      x = -Math.floor(rr() * 30);
      while (x < LWf) {
        const v = pick(cVs.filter((c) => !HANG_OBJECT.test(c.caption)), rr());
        const s = quant(BASE[captionSize(v.caption)] * 1.3, 3);
        const bmp = bake(v.sprite, s, { flipX: rr() < 0.5, flipY: pointsUp(v.sprite), mul: 0.5 * tMul, mix: fillCol, k: 0.35 });
        plan.ceilFront.push({ key: v.key, x, y: -Math.round(bmp.h * (0.25 + rr() * 0.3)), yFoot: 0, f: ff, bmp });
        x += Math.round(rr() < 0.35 ? bmp.w * (0.6 + rr() * 0.3) : bmp.w + 24 + rr() * 60);
      }
    }
  }
  return plan;
}
function widthAt(sprite, s) { return s === 0.5 && sprite.half ? sprite.half.trimW : Math.max(1, Math.round(sprite.trimW * s)); }
function heightAt(sprite, s) { return s === 0.5 && sprite.half ? sprite.half.trimH : Math.max(1, Math.round(sprite.trimH * s)); }

// Lane (foot rows of the action) from solved items: creatures (patrol / breathe) on the ground plane, else every root on it.
export function laneFromItems(items, par) {
  const roots = (items || []).filter((o) => o && !o.isChild && par && o.yFoot > par.hz);
  const live = roots.filter((o) => o.raw && (o.raw.anim === "patrol" || o.raw.anim === "breathe"));
  const use = live.length ? live : roots;
  if (!use.length) return null;
  return { y0: Math.min(...use.map((o) => o.yFoot)) - 3, y1: Math.max(...use.map((o) => o.yFoot)) + 2 };
}
// Static objects instances must not cover: boxes in their layer coordinates (patrolling ones move: they rely on the lane instead)
export function avoidFromItems(items) {
  return (items || []).filter((o) => o && !o.isChild && !(o.raw && o.raw.anim === "patrol")).map((o) => ({ x0: o.xBox, x1: o.xBox + o.trimW, y0: o.yBox, y1: o.yFoot, yFoot: o.yFoot, f: o.parallax }));
}

// =============================================================================================
// 3. DRAW
// =============================================================================================
// the bands to paint under a plan: the sky recoloured as a rock wall for enclosed scenes (plan.sky), else the bands themselves
export function surroundBands(plan, bands) {
  if (!plan || !plan.sky || !bands) return bands;
  if (plan._bandsFor !== bands) { plan._bandsFor = bands; plan._bands = bands.map((b) => (b.id === "sky" && b.prim === "gradient" ? { ...b, c0: plan.sky.c0, c1: plan.sky.c1 } : b)); }
  return plan._bands;
}
function blit(buf, bmp, x0, y0) {
  const W = VIEW_W, Hh = VIEW_H;
  if (x0 >= W || x0 + bmp.w <= 0 || y0 >= Hh || y0 + bmp.h <= 0) return;
  const d = bmp.data;
  for (let dy = 0; dy < bmp.h; dy++) {
    const y = y0 + dy;
    if (y < 0 || y >= Hh) continue;
    for (let dx = 0; dx < bmp.w; dx++) {
      const x = x0 + dx;
      if (x < 0 || x >= W) continue;
      const s = (dy * bmp.w + dx) * 4;
      if (!d[s + 3]) continue;
      const o = (y * W + x) * 4;
      buf[o] = d[s]; buf[o + 1] = d[s + 1]; buf[o + 2] = d[s + 2]; buf[o + 3] = 255;
    }
  }
}
function shade(buf, x, y, a) {
  if (x < 0 || x >= VIEW_W || y < 0 || y >= VIEW_H) return;
  const o = (y * VIEW_W + x) * 4, k = 1 - a / 255;
  buf[o] = buf[o] * k + 8 * (1 - k); buf[o + 1] = buf[o + 1] * k + 12 * (1 - k); buf[o + 2] = buf[o + 2] * k + 22 * (1 - k);
}
// behind everything that stands on the ground: far row, ceiling back row + fill
export function drawSurroundBack(buf, plan, camX = 0) {
  if (!plan) return;
  for (const it of plan.far) blit(buf, it.bmp, it.x - layerOffset(camX, it.f), it.y);
  if (plan.fill) {
    const { f, thick, col, edge } = plan.fill, o = layerOffset(camX, f);
    for (const it of plan.ceilBack) {
      const sx = it.x - o;
      if (it.cord) for (let k = 0; k < it.cord + 1; k++) { const cx = sx + (it.bmp.w >> 1); if (cx >= 0 && cx < VIEW_W) { const p = ((it.y - 1 - k) * VIEW_W + cx) * 4; if (p >= 0) { buf[p] = edge[0]; buf[p + 1] = edge[1]; buf[p + 2] = edge[2]; } } }
      blit(buf, it.bmp, sx, it.y);
    }
    for (let x = 0; x < VIEW_W; x++) {
      const h = thick[Math.min(thick.length - 1, Math.max(0, x + o))];
      for (let y = 0; y < h; y++) {
        const c = y === h - 1 ? edge : col, p = (y * VIEW_W + x) * 4;
        buf[p] = c[0]; buf[p + 1] = c[1]; buf[p + 2] = c[2]; buf[p + 3] = 255;
      }
    }
  }
}
// one ground instance, at its turn in the y-sorted sprite list (rowOff = per-row integer offsets of the ground plane, or null)
export function drawSurroundItem(buf, it, camX = 0, rowOff = null) {
  const off = rowOff ? rowOff[Math.max(0, Math.min(VIEW_H - 1, it.yFoot))] : layerOffset(camX, it.f);
  const x0 = it.x - off;
  if (x0 >= VIEW_W || x0 + it.bmp.w <= 0) return;
  if (it.shadow) {
    const cx = x0 + it.bmp.w / 2, rx = Math.max(2, it.bmp.w * 0.42);
    for (let sx = Math.floor(cx - rx); sx <= Math.ceil(cx + rx); sx++) if (Math.abs(sx - cx) <= rx) shade(buf, sx, it.yFoot, 60);
  }
  blit(buf, it.bmp, x0, it.y);
}
// in front of the characters: ceiling front row, foreground instances
export function drawSurroundFront(buf, plan, camX = 0) {
  if (!plan) return;
  for (const it of plan.ceilFront) blit(buf, it.bmp, it.x - layerOffset(camX, it.f), it.y);
  for (const it of plan.fore) blit(buf, it.bmp, it.x - layerOffset(camX, it.f), it.y);
}
// Ground instances merged into a y-sorted sprite list (bandIndex, then foot row), keeping the list's own order; an instance goes
// before an item with the same band and foot row (the character wins the tie).
export function mergeSurroundItems(items, ground) {
  if (!ground || !ground.length) return items;
  const g = ground.map((it) => ({ ...it, surround: true, bandIndex: it.band ? it.band.index : 0, isChild: false, hierarchyDepth: -1 }));
  g.sort((a, b) => a.bandIndex - b.bandIndex || a.yFoot - b.yFoot);
  const out = [];
  let j = 0;
  for (const it of items) {
    const bi = it.bandIndex ?? 0;
    while (j < g.length && (g[j].bandIndex < bi || (g[j].bandIndex === bi && g[j].yFoot <= it.yFoot))) out.push(g[j++]);
    out.push(it);
  }
  while (j < g.length) out.push(g[j++]);
  return out;
}
