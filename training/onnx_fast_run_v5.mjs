// Runs a "fast" planner bundle (web/models/<bundle>/: onnx/chunks.json + chunk graphs + vocab_subset.json) in Node with onnxruntime-node,
// with the same algorithm as web/pixel-scene/simple_gen_fast.js (FastPlanner + generateBatchFast, batch 1, greedy): the constant chat prefix
// (system + "<|im_start|>user\n") is prefilled once and its KV reused, then the rest of the prompt is prefilled and tokens are decoded one by
// one with last-position logits over the subset head (subset index -> token id through vocab_subset.json).  Same session options as the
// bundle's planner.json (session.disable_quant_qdq=1: int8 DequantizeLinear folded to fp32 weights at load).
//   node onnx_fast_run_v5.mjs BUNDLE_DIR in.json out.json [--threads 2] [--max 768]
//   in.json = {prefix: [ids], items: [{key, ids: [full prompt ids incl. chat template + generation prompt]}]}   (tokenised in python)
//   out.json = {load_ms, prefix_ms, items: [{key, ids: [generated ids, EOS excluded], prefill_ms, decode_ms, n}]}
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
const A = { threads: "2", max: "768" };
const pos = [];
for (let i = 2; i < process.argv.length; i++) { const x = process.argv[i]; if (x.startsWith("--")) A[x.slice(2)] = process.argv[++i]; else pos.push(x); }
const [bundle, inp, outp] = pos;
const req = createRequire(path.join(process.env.ORT_NODE_DIR || `${process.env.HOME}/experiments/scene-project/experiments/scene_graph/fast_v4`, "x.js"));
const ort = req("onnxruntime-node");
const cfg = JSON.parse(fs.readFileSync(path.join(bundle, "planner.json"), "utf8"));
const F = cfg.fast;
const meta = JSON.parse(fs.readFileSync(path.join(bundle, F.chunks_dir, "chunks.json"), "utf8"));
const vmap = F.vocab_subset ? Int32Array.from(JSON.parse(fs.readFileSync(path.join(bundle, F.vocab_subset), "utf8"))) : null;
const so = { executionProviders: ["cpu"], graphOptimizationLevel: "all", intraOpNumThreads: +A.threads, interOpNumThreads: 1,
  extra: { session: { ...(F.session || { disable_quant_qdq: "1" }) } } };
const t0 = Date.now();
const sessions = [];
for (const c of meta) sessions.push(await ort.InferenceSession.create(path.join(bundle, F.chunks_dir, c.file), so));
const loadMs = Date.now() - t0;
const pastNames = meta.flatMap((c) => c.inputs).filter((n) => n.startsWith("past_key_values"));
const hasPos = meta[0].inputs.includes("position_ids");
const T64 = (arr, dims) => new ort.Tensor("int64", BigInt64Array.from(arr, (x) => BigInt(x)), dims);
const emptyPast = () => Object.fromEntries(pastNames.map((n) => [n, new ort.Tensor("float32", new Float32Array(0), [1, 3, 0, 64])]));
async function step(ids, len, past) {
  const n = ids.length;
  const T = { input_ids: T64(ids, [1, n]), attention_mask: new ort.Tensor("int64", new BigInt64Array(len + n).fill(1n), [1, len + n]), ...past };
  if (hasPos) T.position_ids = T64(Array.from({ length: n }, (_, i) => len + i), [1, n]);
  for (let k = 0; k < sessions.length; k++) {
    const feed = {}; for (const name of meta[k].inputs) feed[name] = T[name];
    Object.assign(T, await sessions[k].run(feed));
  }
  const np = {}; for (const k of Object.keys(T)) if (k.startsWith("present")) np[k.replace("present", "past_key_values")] = T[k];
  return { logits: T.logits, past: np };
}
const argmax = (d, off, S) => { let b = 0, bv = -Infinity; for (let j = 0; j < S; j++) { const v = d[off + j]; if (v > bv) { bv = v; b = j; } } return b; };
const input = JSON.parse(fs.readFileSync(inp, "utf8"));
const tp = Date.now();
const prefix = input.prefix;
const pre = await step(prefix, 0, emptyPast());
const prefixMs = Date.now() - tp;
const eos = new Set([0, 2]);
const out = { load_ms: loadMs, prefix_ms: prefixMs, threads: +A.threads, items: [] };
for (const it of input.items) {
  const ids = it.ids;
  let PL = prefix.every((t, i) => ids[i] === t) ? prefix.length : 0;
  const t1 = Date.now();
  let { logits, past } = await step(ids.slice(PL), PL, PL ? pre.past : emptyPast());
  let len = ids.length;
  const prefillMs = Date.now() - t1, t2 = Date.now();
  const gen = [];
  for (let s = 0; s < +A.max; s++) {
    const S = logits.dims.at(-1), d = logits.data, off = d.length - S;
    const j = argmax(d, off, S); const t = vmap ? vmap[j] : j;
    if (eos.has(t)) break;
    gen.push(t);
    if (gen.length >= +A.max) break;
    ({ logits, past } = await step([t], len, past)); len++;
  }
  out.items.push({ key: it.key, ids: gen, n: gen.length, prefill_ms: prefillMs, decode_ms: Date.now() - t2 });
  process.stderr.write(`${out.items.length}/${input.items.length}\r`);
}
fs.writeFileSync(outp, JSON.stringify(out));
const nt = out.items.reduce((a, x) => a + x.n, 0), dm = out.items.reduce((a, x) => a + x.decode_ms, 0);
console.error(`\nload ${loadMs} ms, ${out.items.length} items, ${nt} tokens, decode ${(nt / (dm / 1000)).toFixed(1)} tok/s`);
