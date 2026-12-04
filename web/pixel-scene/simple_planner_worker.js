// simple_planner_worker.js -- module worker for simple.html: loads the v4 planner (transformers.js 3.4, int8, WASM) and runs ONE batched,
// unconstrained generate for all rows (row 0 greedy, the others sampled). See simple_gen.js. Messages:
//   in : {type:'init', base, modelId, threads}            out: {type:'progress', loaded, total, file} ... {type:'ready', backend, loadMs, dtype} | {type:'error', message}
//   in : {type:'generate', prompt, rows, maxNewTokens}    out: {type:'gen', steps, max, tokens[], done[], texts[]} (progress, ~10/s) ... {type:'row', row, text, done, ms} ... {type:'done', texts, nTokens, steps, msPrefill, msDecode, ms} | {type:'error'}
import { generateBatch } from "./simple_gen.js";

const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.4.0";
let lib = null, model = null, tokenizer = null, cfg = null;

async function init({ base, modelId, threads }) {
  const t0 = performance.now();
  lib = await import(TRANSFORMERS);
  const { env, AutoTokenizer, AutoModelForCausalLM } = lib;
  if (env.backends && env.backends.onnx && env.backends.onnx.wasm) env.backends.onnx.wasm.numThreads = Math.max(1, threads | 0);
  // transformers.js 3.4 ignores env.localModelPath for browser fetches (it fetches the bare relative id, which cannot resolve in a worker
  // without a base), so serve the local bundle through the "remote" path instead (same workaround as index.html).
  env.allowLocalModels = false; env.allowRemoteModels = true; env.remoteHost = base; env.remotePathTemplate = "{model}/"; env.useBrowserCache = false;
  cfg = await (await fetch(`${base}${modelId}/planner.json`)).json();
  const files = {};
  let last = 0;
  const progress_callback = (info) => {
    if (info.status === "progress" && typeof info.total === "number") {
      files[info.file] = { loaded: info.loaded, total: info.total };
      const now = performance.now();
      if (now - last < 80 && info.loaded < info.total) return;
      last = now;
      let loaded = 0, total = 0;
      for (const f of Object.values(files)) { loaded += f.loaded; total += f.total; }
      self.postMessage({ type: "progress", loaded, total, file: info.file });
    }
  };
  const dtype = ((cfg.dtype && cfg.dtype.wasm) || ["int8"])[0];
  tokenizer = await AutoTokenizer.from_pretrained(modelId, { progress_callback });
  model = await AutoModelForCausalLM.from_pretrained(modelId, { device: "wasm", dtype, progress_callback });
  self.postMessage({ type: "ready", backend: `WASM (${dtype}, ${Math.max(1, threads | 0)} threads)`, loadMs: Math.round(performance.now() - t0), dtype });
}

async function generate({ prompt, rows, maxNewTokens }) {
  const t0 = performance.now();
  const messages = [{ role: "system", content: cfg.system || "" }, { role: "user", content: prompt }];
  let lastStep = 0;
  self.postMessage({ type: "gen", steps: 0, max: maxNewTokens || cfg.max_new_tokens || 300, tokens: rows.map(() => 0), done: rows.map(() => false), texts: rows.map(() => "") });
  const r = await generateBatch({
    model, tokenizer, Tensor: lib.Tensor, messages, rows, maxNewTokens: maxNewTokens || cfg.max_new_tokens || 300,
    // per-step token counts + the text so far (throttled to ~10 msgs/s) drive the page's progress bar and the streaming plan preview
    onStep: (steps, pieces, tokens, done) => {
      const t = performance.now();
      if (t - lastStep < 100 && !done.every(Boolean)) return;
      lastStep = t;
      self.postMessage({ type: "gen", steps, max: maxNewTokens || cfg.max_new_tokens || 300, tokens: tokens.slice(), done: done.slice(), texts: pieces.slice() });
    },
    onRow: (row, text, done) => self.postMessage({ type: "row", row, text, done, ms: Math.round(performance.now() - t0) })
  });
  self.postMessage({ type: "done", texts: r.texts, nTokens: r.nTokens, steps: r.steps, msPrefill: Math.round(r.msPrefill), msDecode: Math.round(r.msDecode), ms: Math.round(performance.now() - t0) });
}

self.onmessage = async (e) => {
  try {
    if (e.data.type === "init") await init(e.data);
    else if (e.data.type === "generate") await generate(e.data);
  } catch (err) {
    self.postMessage({ type: "error", message: err && err.message ? err.message : String(err) });
  }
};
