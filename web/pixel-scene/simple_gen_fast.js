// simple_gen_fast.js -- drop-in faster sibling of simple_gen.js (same row specs / callbacks / return shape), for the smollm2-scene-v4-fast bundle.
// Differences (all accuracy-neutral, see webapp/models/smollm2-scene-v4-fast/INTEGRATION.md):
//   1. talks to onnxruntime-web directly (InferenceSession.run) instead of transformers.js model.forward -> no tensor re-wrapping, newer ort-web (8-bit MatMulNBits / fused int8 kernels)
//   2. the graph returns logits ONLY for the last position and ONLY over a token subset (vocab_subset.json, subset index -> token id); argmax / sampling run on the subset and the
//      result is mapped back to the real token id (vmap). Greedy output is identical whenever the full-vocab argmax lies in the subset (measured: always, see INTEGRATION.md).
//   3. the constant system-prompt + chat-template prefix is run once per session; its KV cache is reused (tiled over the batch) for every prompt.
// Tokenizer + chat template still come from transformers.js (AutoTokenizer) -- pass `tokenizer`.
import { fetchBytesCached } from "./model_cache.js";

function mulberry32(seed) {
  let a = (seed >>> 0) || 1;
  return function () { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function argmax(d, off, V) { let b = 0, bv = d[off]; for (let i = 1; i < V; i++) if (d[off + i] > bv) { bv = d[off + i]; b = i; } return b; }
function sampleRow(d, off, V, temperature, topP, rng) {
  let mx = -Infinity;
  for (let i = off; i < off + V; i++) if (d[i] > mx) mx = d[i];
  const cut = mx - 14 * temperature, ids = [], ps = []; let sum = 0;
  for (let i = 0; i < V; i++) { const l = d[off + i]; if (l > cut) { const p = Math.exp((l - mx) / temperature); ids.push(i); ps.push(p); sum += p; } }
  const order = ids.map((_, k) => k).sort((a, b) => ps[b] - ps[a]);
  let acc = 0, keep = 0;
  for (; keep < order.length; keep++) { acc += ps[order[keep]] / sum; if (acc >= topP) { keep++; break; } }
  keep = Math.max(1, keep);
  let tot = 0; for (let k = 0; k < keep; k++) tot += ps[order[k]];
  let r = rng() * tot;
  for (let k = 0; k < keep; k++) { r -= ps[order[k]]; if (r <= 0) return ids[order[k]]; }
  return ids[order[keep - 1]];
}

/** The model as K sequential chunk graphs (onnx/chunks.json). Sessions are created one after the other so the wasm heap high-water mark stays low
 *  (all-at-once creation of the 8-bit -> fp32 folded graph peaks ~0.5 GB higher). run(feed) chains the chunks through a name -> Tensor dictionary
 *  and returns { logits, present.* }.  Same interface as an ort InferenceSession for what FastPlanner needs (inputNames, run). */
export class ChunkedSession {
  constructor(sessions) { this.sessions = sessions; this.inputNames = [...new Set(sessions.flatMap((s) => s.inputNames))]; }
  /** @param {object} ort onnxruntime-web module  @param {string} dir URL of the folder holding chunks.json  @param {object} sessionOptions  @param {(loaded:number,total:number,file:string)=>void} onProgress */
  static async create(ort, dir, sessionOptions, onProgress = null) {
    if (!dir.endsWith("/")) dir += "/";
    const meta = await (await fetch(dir + "chunks.json")).json();
    const total = meta.reduce((a, c) => a + c.bytes, 0); let loaded = 0;
    const sessions = [];
    for (const c of meta) {
      let buf = await fetchBytesCached(dir + c.file, (got) => { if (onProgress) onProgress(loaded + got, total, c.file); }, { version: c.sha256, bytes: c.bytes });   // Cache API, see model_cache.js
      sessions.push(await ort.InferenceSession.create(buf, sessionOptions)); buf = null; loaded += c.bytes;
    }
    return new ChunkedSession(sessions);
  }
  async run(feed) {
    const T = { ...feed };
    for (const s of this.sessions) { const f = {}; for (const n of s.inputNames) f[n] = T[n]; Object.assign(T, await s.run(f)); }
    const out = {}; for (const k of Object.keys(T)) if (k === "logits" || k.startsWith("present")) out[k] = T[k];
    return out;
  }
}

/** Planner session: owns the ort InferenceSession, the vocab map and the cached prefix KV. Create once per worker. */
export class FastPlanner {
  /** @param {object} o { ort (the onnxruntime-web module), session, vmap:Int32Array|number[] | null, tokenizer, system } */
  constructor({ ort, session, vmap, tokenizer, system }) {
    this.ort = ort; this.session = session; this.vmap = vmap; this.tokenizer = tokenizer; this.system = system;
    this.pastNames = session.inputNames.filter((n) => n.startsWith("past_key_values"));
    this.hasPos = session.inputNames.includes("position_ids");
    this.prefix = null;   // { ids, past:{name:Tensor[1,3,PL,64]} }
  }
  T64(arr, dims) { return new this.ort.Tensor("int64", BigInt64Array.from(arr, (x) => BigInt(x)), dims); }
  emptyPast(B) { return Object.fromEntries(this.pastNames.map((n) => [n, new this.ort.Tensor("float32", new Float32Array(0), [B, 3, 0, 64])])); }
  async step(flat, B, n, len, past) {
    const feed = { input_ids: this.T64(flat, [B, n]), attention_mask: new this.ort.Tensor("int64", new BigInt64Array(B * (len + n)).fill(1n), [B, len + n]), ...past };
    if (this.hasPos) { const p = new Array(B * n); for (let b = 0; b < B; b++) for (let i = 0; i < n; i++) p[b * n + i] = len + i; feed.position_ids = this.T64(p, [B, n]); }
    const r = await this.session.run(feed);
    const np = {}; for (const k of Object.keys(r)) if (k.startsWith("present")) np[k.replace("present", "past_key_values")] = r[k];
    return { logits: r.logits, past: np };
  }
  chatIds(user) {
    const o = this.tokenizer.apply_chat_template([{ role: "system", content: this.system }, { role: "user", content: user }], { add_generation_prompt: true, return_dict: true });
    return Array.from(o.input_ids.data, Number);
  }
  /** Run the constant prefix (system + "<|im_start|>user\n") once. Safe to call repeatedly; call it right after load to hide its cost. */
  async warmPrefix() {
    if (this.prefix) return this.prefix.ids.length;
    const a = this.chatIds("a"), b = this.chatIds("zq");
    let L = 0; while (L < a.length && L < b.length && a[L] === b[L]) L++;
    const ids = a.slice(0, L);
    const { past } = await this.step(ids, 1, L, 0, this.emptyPast(1));
    this.prefix = { ids, past };
    return L;
  }
  tilePast(B) {   // KV of the prefix for batch B (copies; ORT never mutates inputs, so B=1 can share the tensors)
    const P = this.prefix.past; if (B === 1) return P;
    const out = {};
    for (const [k, t] of Object.entries(P)) { const src = t.data, n = src.length, dst = new Float32Array(n * B); for (let b = 0; b < B; b++) dst.set(src, b * n); out[k] = new this.ort.Tensor("float32", dst, [B, ...t.dims.slice(1)]); }
    return out;
  }
}

/**
 * Same contract as simple_gen.generateBatch.  o: { planner:FastPlanner, messages, rows, maxNewTokens, eosIds, onRow, onStep }  (messages[1].content = the user prompt; system comes from the planner)
 * @returns {Promise<{texts, nTokens, steps, msPrefill, msDecode, prefixLen}>}
 */
// forceBeat (v5 stories): a row that is about to end with no "beat " line yet gets "\nbeat" fed in instead of its end token, once, and goes on.
// The v5 model has no story/scene marker in its input, so a short story with a vague place can come out as a still scene (setting + objs,
// no beats); the checkpoint then writes the story's beats when the first word is given (training/RESULTS_v5.md, "forced beat").
export async function generateBatchFast({ planner, messages, rows, maxNewTokens = 300, eosIds = [0, 2], onRow = null, onStep = null, shouldStop = null, forceBeat = false }) {
  const B = rows.length, eos = new Set(eosIds), tokenizer = planner.tokenizer, vmap = planner.vmap;
  const user = messages.find((m) => m.role === "user").content;
  const prompt = planner.chatIds(user);
  let PL = 0;
  if (planner.prefix && planner.prefix.ids.length <= prompt.length && planner.prefix.ids.every((t, i) => t === prompt[i])) PL = planner.prefix.ids.length;   // verified, else fall back to a full prefill
  const rngs = rows.map((r) => (r.greedy ? null : mulberry32(r.seed ?? 1)));
  const ids = rows.map(() => []), pieces = rows.map(() => ""), done = rows.map(() => false), pieceCache = new Map();
  const pieceOf = (t) => { let s = pieceCache.get(t); if (s === undefined) { s = tokenizer.decode([t], { skip_special_tokens: true }); pieceCache.set(t, s); } return s; };
  const forced = rows.map(() => []), forcedOnce = rows.map(() => false);
  const forceIds = (text) => Array.from(tokenizer.encode(text.endsWith("\n") ? "beat" : "\nbeat", { add_special_tokens: false }));
  const t0 = performance.now();
  const rest = prompt.slice(PL), flat0 = []; for (let b = 0; b < B; b++) flat0.push(...rest);
  let { logits, past } = await planner.step(flat0, B, rest.length, PL, PL ? planner.tilePast(B) : planner.emptyPast(B));
  let len = prompt.length;
  const msPrefill = performance.now() - t0, t1 = performance.now();
  let steps = 0;
  const pick = (b, lg) => {   // lg.dims = [B, 1, S]
    const S = lg.dims.at(-1), d = lg.data, off = b * S;
    const j = rows[b].greedy ? argmax(d, off, S) : sampleRow(d, off, S, rows[b].temperature ?? 0.8, rows[b].topP ?? 0.95, rngs[b]);
    return vmap ? vmap[j] : j;
  };
  while (steps < maxNewTokens && done.some((x) => !x)) {
    const next = new Array(B);
    for (let b = 0; b < B; b++) {
      if (done[b]) { next[b] = [...eos][0]; continue; }
      let t = forced[b].length ? forced[b].shift() : pick(b, logits);
      if (eos.has(t) && forceBeat && !forcedOnce[b] && !/(^|\n)beat /.test(pieces[b])) { forcedOnce[b] = true; forced[b] = forceIds(pieces[b]); t = forced[b].shift(); }
      next[b] = t;
      if (eos.has(t)) { done[b] = true; if (onRow) onRow(b, pieces[b], true); continue; }
      ids[b].push(t); const p = pieceOf(t); pieces[b] += p;
      if (p.includes("\n") && onRow) onRow(b, pieces[b], false);
    }
    steps++;
    if (onStep) onStep(steps, pieces, ids.map((r) => r.length), done);
    if (steps >= maxNewTokens || done.every((x) => x) || (shouldStop && shouldStop())) break;   // shouldStop: the caller aborted (rows end as they are)
    ({ logits, past } = await planner.step(next, B, 1, len, past)); len++;
  }
  for (let b = 0; b < B; b++) if (!done[b]) { done[b] = true; if (onRow) onRow(b, pieces[b], true); }
  const texts = ids.map((r) => tokenizer.decode(r, { skip_special_tokens: true }).trim());
  return { texts, nTokens: ids.map((r) => r.length), steps, msPrefill, msDecode: performance.now() - t1, prefixLen: PL, forcedBeat: forcedOnce.slice() };
}
