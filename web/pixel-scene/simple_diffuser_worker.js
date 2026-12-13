// simple_diffuser_worker.js -- module worker for simple.html: AnticPan/mini-pixel-art l-p1 (ONNX, onnxruntime-web WASM) diffusion, batched.
// Same sampler as index.html's pixelArtEngine (16-step Euler flow, CFG with a separate alpha-channel scale, 4096-colour palette snap), but all
// pending captions run as ONE session.run per step with batch dimension 2B (B conditional rows followed by B unconditional rows).
//   in : {type:'init', base, variant, threads, ortUrl, wasmDir}  out: {type:'vocab', words} {type:'progress', loaded, total} {type:'ready', ...} | {type:'error'}
//   in : {type:'diffuse', items:[{key, caption, seed}]}           out: {type:'sprite', key, rgba, oov, batch, msBatch} ... {type:'idle'}
import { seededStandardNormal } from "./scene_render.js";   // (pure helper; scene_render.js has no DOM access at import time)
import { fetchBytesCached, cacheStats } from "./model_cache.js";

const PAD_ID = 0, UNK_ID = 1, NULL_ID = 2, TEXT_LEN = 12, MAX_BATCH = 6;
const WORD_REGEX = /[a-z0-9]+(?:[-'][a-z0-9]+)*/g;
let ort = null, session = null, vocab = null, pal = null, palU8 = null, sampler = null;
const pending = [];
let pumping = false;

// model.onnx + palette.bin are kept in the Cache API (model_cache.js). When the base URL pins a repository commit
// (.../resolve/<40-hex sha>) the files are immutable, so the commit is the cache version and no revalidation request is made.
let revision = "";
const fetchBytes = (url, onBytes) => fetchBytesCached(url, onBytes, revision ? { version: revision } : {});

async function init({ base, variant, threads, ortUrl, wasmDir }) {
  revision = (/\/resolve\/([0-9a-f]{40})(\/|$)/.exec(base) || [])[1] || "";
  const t0 = performance.now();
  const prog = {}; let last = 0;
  const report = (name) => (loaded, total) => {
    prog[name] = { loaded, total: total || prog[name]?.total || 0 };
    const now = performance.now();
    if (now - last < 80 && !(total && loaded >= total)) return;
    last = now;
    let l = 0, t = 0;
    for (const p of Object.values(prog)) { l += p.loaded; t += p.total; }
    self.postMessage({ type: "progress", loaded: l, total: t });
  };
  const ortP = import(ortUrl);
  const vocabP = (async () => { const r = await fetch(`${base}/vocab.json`); if (!r.ok) throw new Error(`vocab.json ${r.status}`); return r.json(); })();
  const palP = fetchBytes(`${base}/palette.bin`, report("palette.bin"));
  const cfgP = (async () => { const r = await fetch(`${base}/${variant}/config.json`); if (!r.ok) throw new Error(`${variant}/config.json ${r.status}`); return r.json(); })();
  const modelP = fetchBytes(`${base}/${variant}/model.onnx`, report("model.onnx"));   // the big one: starts immediately, in parallel with everything else
  vocab = await vocabP;
  self.postMessage({ type: "vocab", words: Object.keys(vocab) });
  palU8 = await palP;
  const n = Math.floor(palU8.length / 3) - 1;
  pal = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) pal[i] = palU8[i + 3] / 127.5 - 1.0;
  sampler = (await cfgP).sampler || { steps: 16, cfg: 1.5, cfg_alpha: variant === "l-p1" ? 1.0 : 1.5, t_stop: 0.05 };
  ort = await ortP;
  ort.env.wasm.wasmPaths = wasmDir;
  ort.env.wasm.numThreads = Math.max(1, threads | 0);
  const bytes = await modelP;
  session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  await runBatch([{ caption: "warm up", seed: 1, key: null }], 1);   // one Euler step: spins up the thread pool before the first real request
  self.postMessage({ type: "ready", backend: `WASM (${Math.max(1, threads | 0)} threads)`, loadMs: Math.round(performance.now() - t0), sampler, cache: { ...cacheStats } });
}

function encodeCaption(caption) {
  const matched = String(caption || "").toLowerCase().match(WORD_REGEX) || [];
  const oov = [], ids = new Array(TEXT_LEN).fill(PAD_ID);
  for (let i = 0; i < Math.min(TEXT_LEN, matched.length); i++) {
    const w = matched[i];
    if (Object.prototype.hasOwnProperty.call(vocab, w)) ids[i] = vocab[w]; else { ids[i] = UNK_ID; oov.push(w); }
  }
  return { ids, oov };
}

function snapToPaletteRgba(z, off) {   // z[off ..] is [4,16,16] NCHW in [-1,1]
  const rgba = new Uint8ClampedArray(16 * 16 * 4), nCol = pal.length / 3;
  for (let p = 0; p < 256; p++) {
    if (z[off + 3 * 256 + p] < 0) { rgba[p * 4 + 3] = 0; continue; }
    const r = z[off + p], g = z[off + 256 + p], b = z[off + 512 + p];
    let best = 0, bd = Infinity;
    for (let k = 0; k < nCol; k++) {
      const dr = r - pal[k * 3], dg = g - pal[k * 3 + 1], db = b - pal[k * 3 + 2];
      const d = dr * dr + dg * dg + db * db;
      if (d < bd) { bd = d; best = k + 1; }
    }
    rgba[p * 4] = palU8[best * 3]; rgba[p * 4 + 1] = palU8[best * 3 + 1]; rgba[p * 4 + 2] = palU8[best * 3 + 2]; rgba[p * 4 + 3] = 255;
  }
  return rgba;
}

// Euler flow sampler for B captions at once (maxSteps: only used by the warm-up)
async function runBatch(items, maxSteps) {
  const B = items.length, { steps = 16, cfg = 1.5, cfg_alpha = 1.5, t_stop = 0.05 } = sampler || {};
  const ts = [];
  if (steps > 1) { for (let i = 0; i < steps; i++) ts.push(1.0 + (t_stop - 1.0) * (i / (steps - 1))); ts.push(0.0); } else ts.push(1.0, 0.0);
  const enc = items.map((it) => encodeCaption(it.caption));
  const cap = new BigInt64Array(2 * B * TEXT_LEN);
  for (let b = 0; b < B; b++) {
    for (let i = 0; i < TEXT_LEN; i++) cap[b * TEXT_LEN + i] = BigInt(enc[b].ids[i]);
    cap[(B + b) * TEXT_LEN] = BigInt(NULL_ID);   // unconditional rows: NULL then PAD
  }
  const capT = new ort.Tensor("int64", cap, [2 * B, TEXT_LEN]);
  const z = items.map((it) => seededStandardNormal(1024, it.seed));
  const zb = new Float32Array(2 * B * 1024), tb = new Float32Array(2 * B);
  const nSteps = Math.min(ts.length - 1, maxSteps || 1e9);
  for (let s = 0; s < nSteps; s++) {
    const t = ts[s], r = ts[s + 1] / t, omr = 1 - r;
    for (let b = 0; b < B; b++) { zb.set(z[b], b * 1024); zb.set(z[b], (B + b) * 1024); }
    tb.fill(t);
    const out = await session.run({ z: new ort.Tensor("float32", zb, [2 * B, 4, 16, 16]), t: new ort.Tensor("float32", tb, [2 * B]), cap_ids: capT });
    const pred = out[session.outputNames[0]].data;
    for (let b = 0; b < B; b++) {
      const zc = z[b], oc = b * 1024, ou = (B + b) * 1024;
      for (let c = 0; c < 4; c++) {
        const g = c === 3 ? cfg_alpha : cfg;
        for (let p = c * 256; p < c * 256 + 256; p++) {
          const x0 = pred[ou + p] + g * (pred[oc + p] - pred[ou + p]);
          zc[p] = r * zc[p] + omr * x0;
        }
      }
    }
  }
  return items.map((it, b) => ({ key: it.key, rgba: snapToPaletteRgba(z[b], 0), oov: enc[b].oov }));
}

async function pump() {
  if (pumping) return;
  pumping = true;
  let items = [];
  try {
    while (pending.length) {
      items = pending.splice(0, MAX_BATCH);
      const t0 = performance.now();
      const res = await runBatch(items);
      const ms = Math.round(performance.now() - t0);
      for (const r of res) self.postMessage({ type: "sprite", key: r.key, rgba: r.rgba.buffer, oov: r.oov, batch: items.length, msBatch: ms }, [r.rgba.buffer]);
    }
    self.postMessage({ type: "idle" });
  } catch (err) {   // keys: the captions of the failed batch, so the page can stop waiting for them (and retry later)
    self.postMessage({ type: "error", message: err && err.message ? err.message : String(err), keys: items.map((it) => it.key).filter(Boolean) });
  } finally { pumping = false; }
}

self.onmessage = async (e) => {
  try {
    if (e.data.type === "init") await init(e.data);
    else if (e.data.type === "diffuse") { pending.push(...e.data.items); pump(); }
  } catch (err) {
    self.postMessage({ type: "error", message: err && err.message ? err.message : String(err) });
  }
};
