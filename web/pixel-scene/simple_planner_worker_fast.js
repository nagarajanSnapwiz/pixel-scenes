// simple_planner_worker_fast.js -- drop-in replacement for simple_planner_worker.js (SAME message protocol, see that file) that runs the smollm2-scene-v4-fast bundle:
// onnxruntime-web 1.23.x directly (not through transformers.js), chunked 8-bit graphs dequantised to fp32 once at load (session.disable_quant_qdq=1),
// last-position + token-subset logits, cached system-prefix KV.  Tokenizer / chat template still come from transformers.js 3.4.
//   in : {type:'init', base, modelId, threads [, ortUrl, transformersUrl]}   out: {type:'progress',...} ... {type:'ready', backend, loadMs, dtype} | {type:'error'}
//   in : {type:'generate', prompt, rows, maxNewTokens [, forceBeat, reqId]}           out: 'gen' / 'row' / 'done' exactly as simple_planner_worker.js ('done' also has prefixLen);
//                                                                             every message echoes reqId. Generates run one at a time (queued).
//   in : {type:'abort' [, reqId]}                                             stops the running generate (reqId given: only that one) after its current step:
//                                                                             it ends with 'done' {aborted:true}
import { generateBatchFast, FastPlanner, ChunkedSession } from "./simple_gen_fast.js";
import { cacheStats } from "./model_cache.js";

const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.4.0";
let lib = null, planner = null, cfg = null;

async function init({ base, modelId, threads, ortUrl, transformersUrl, lowMem }) {
  const t0 = performance.now();
  lib = await import(transformersUrl || TRANSFORMERS);
  const { env, AutoTokenizer } = lib;
  env.allowLocalModels = false; env.allowRemoteModels = true; env.remoteHost = base; env.remotePathTemplate = "{model}/"; env.useBrowserCache = true;   // tokenizer files in the Cache API ("transformers-cache")
  cfg = await (await fetch(`${base}${modelId}/planner.json`)).json();
  const F = cfg.fast;
  if (!F) throw new Error(`${modelId}/planner.json has no "fast" section (is this the smollm2-scene-v4-fast bundle?)`);
  const files = {}; let last = 0;
  const report = (file, loaded, total) => {
    files[file] = { loaded, total }; const now = performance.now();
    if (now - last < 80 && loaded < total) return; last = now;
    let l = 0, t = 0; for (const f of Object.values(files)) { l += f.loaded; t += f.total; }
    self.postMessage({ type: "progress", loaded: l, total: t, file });
  };
  const tokenizer = await AutoTokenizer.from_pretrained(modelId, { progress_callback: (i) => { if (i.status === "progress" && typeof i.total === "number") report(i.file, i.loaded, i.total); } });
  const ortBase = (ortUrl || F.ort).replace(/\/?$/, "/");
  const ort = await import(/* @vite-ignore */ ortBase + "ort.wasm.min.mjs");
  const nt = Math.max(1, threads | 0);
  ort.env.wasm.wasmPaths = ortBase; ort.env.wasm.numThreads = nt; ort.env.wasm.proxy = false; ort.env.logLevel = "error";
  const vmap = F.vocab_subset ? Int32Array.from(await (await fetch(`${base}${modelId}/${F.vocab_subset}`)).json()) : null;
  const so = { executionProviders: ["wasm"], graphOptimizationLevel: "all", extra: { session: { ...(F.session || { disable_quant_qdq: "1" }), ...(lowMem ? { disable_prepacking: "1" } : {}) } } };   // ?lowmem=1: ~100 MB less heap, ~2x slower decode
  const session = await ChunkedSession.create(ort, `${base}${modelId}/${F.chunks_dir}`, so, (l, t) => report("onnx chunks", l, t));   // (l, t) are totals over all chunks: one progress entry
  planner = new FastPlanner({ ort, session, vmap, tokenizer, system: cfg.system || "" });
  if (F.prefix_cache !== false) await planner.warmPrefix();
  self.postMessage({ type: "ready", backend: `WASM (int8 -> fp32 folded, ${session.sessions.length} chunks, ${nt} threads, ort ${F.ort_version || ""})`, loadMs: Math.round(performance.now() - t0), dtype: "int8-fast" , cache: { ...cacheStats } });
}

let current = null, queue = Promise.resolve();
const abortedIds = new Set();   // reqIds aborted before their (queued) generate started
async function generate({ prompt, rows, maxNewTokens, forceBeat = false, reqId = null }) {
  const job = { reqId, aborted: reqId != null && abortedIds.delete(reqId) };
  const send = (m) => self.postMessage({ ...m, reqId });
  current = job;
  try {
    const t0 = performance.now(), max = maxNewTokens || cfg.max_new_tokens || 300;
    const messages = [{ role: "system", content: cfg.system || "" }, { role: "user", content: prompt }];
    let lastStep = 0;
    send({ type: "gen", steps: 0, max, tokens: rows.map(() => 0), done: rows.map(() => false), texts: rows.map(() => "") });
    const r = await generateBatchFast({
      planner, messages, rows, maxNewTokens: max, forceBeat,
      onStep: (steps, pieces, tokens, done) => {
        const t = performance.now();
        if (t - lastStep < 100 && !done.every(Boolean)) return;
        lastStep = t;
        send({ type: "gen", steps, max, tokens: tokens.slice(), done: done.slice(), texts: pieces.slice() });
      },
      onRow: (row, text, done) => send({ type: "row", row, text, done, ms: Math.round(performance.now() - t0) }),
      shouldStop: () => job.aborted
    });
    send({ type: "done", texts: r.texts, nTokens: r.nTokens, steps: r.steps, msPrefill: Math.round(r.msPrefill), msDecode: Math.round(r.msDecode), ms: Math.round(performance.now() - t0), prefixLen: r.prefixLen, forcedBeat: r.forcedBeat, aborted: job.aborted });
  } finally { current = null; }
}

self.onmessage = async (e) => {
  try {
    if (e.data.type === "init") await init(e.data);
    else if (e.data.type === "abort") {
      const id = e.data.reqId ?? null;
      if (current && (id == null || id === current.reqId)) current.aborted = true;
      else if (id != null) abortedIds.add(id);
    }
    else if (e.data.type === "generate") { const d = e.data; queue = queue.then(() => generate(d)).catch((err) => self.postMessage({ type: "error", message: err && err.message ? err.message : String(err), reqId: d.reqId ?? null })); await queue; }
  } catch (err) {
    self.postMessage({ type: "error", message: err && err.message ? err.message : String(err) });
  }
};
