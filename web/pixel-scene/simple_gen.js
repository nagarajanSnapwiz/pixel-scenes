// simple_gen.js -- batched, UNCONSTRAINED text generation for simple.html (runs in the planner worker and in Node).
// One forward pass per step serves all B rows (same prompt tiled B times, one shared KV cache with a batch dimension):
//   row spec { greedy: true }                          -> argmax
//   row spec { temperature, topP, seed }               -> seeded temperature + nucleus sampling
// No grammar / token masking (scene_constraint.js is NOT used): the caller repairs each row's text with repairSceneGraph afterwards.
// Every row's text is streamed back (onRow) whenever a token containing a newline arrives and when the row finishes, so the page can
// start diffusing captions while the other lines are still being generated.

function mulberry32(seed) {
  let a = (seed >>> 0) || 1;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function argmax(d, off, V) {
  let b = off, bv = d[off];
  for (let i = off + 1; i < off + V; i++) if (d[i] > bv) { bv = d[i]; b = i; }
  return b - off;
}

// temperature + top-p sampling over the logits d[off .. off+V)
function sampleRow(d, off, V, temperature, topP, rng) {
  let mx = -Infinity;
  for (let i = off; i < off + V; i++) if (d[i] > mx) mx = d[i];
  const cut = mx - 14 * temperature;   // tokens with probability < e^-14 of the best one are irrelevant for p <= 0.95
  const ids = [], ps = [];
  let sum = 0;
  for (let i = 0; i < V; i++) {
    const l = d[off + i];
    if (l > cut) { const p = Math.exp((l - mx) / temperature); ids.push(i); ps.push(p); sum += p; }
  }
  const order = ids.map((_, k) => k).sort((a, b) => ps[b] - ps[a]);
  let acc = 0, keep = 0;
  for (; keep < order.length; keep++) { acc += ps[order[keep]] / sum; if (acc >= topP) { keep++; break; } }
  keep = Math.max(1, keep);
  let tot = 0;
  for (let k = 0; k < keep; k++) tot += ps[order[k]];
  let r = rng() * tot;
  for (let k = 0; k < keep; k++) { r -= ps[order[k]]; if (r <= 0) return ids[order[k]]; }
  return ids[order[keep - 1]];
}

/**
 * @param {object} o  { model, tokenizer, Tensor, messages, rows:[{greedy}|{temperature,topP,seed}], maxNewTokens, eosIds, onRow(rowIndex, text, done),
 *                onStep(steps, pieces[], tokensPerRow[], doneFlags[]) -- after every decode step (the caller throttles) }
 * @returns {Promise<{texts:string[], nTokens:number[], steps:number, msPrefill:number, msDecode:number}>}
 */
export async function generateBatch({ model, tokenizer, Tensor, messages, rows, maxNewTokens = 300, eosIds = [0, 2], onRow = null, onStep = null }) {
  const B = rows.length;
  const eos = new Set(eosIds);
  const inputs = tokenizer.apply_chat_template(messages, { add_generation_prompt: true, return_dict: true });
  const prompt = Array.from(inputs.input_ids.data, Number);
  const P = prompt.length;
  const rngs = rows.map((r) => (r.greedy ? null : mulberry32(r.seed ?? 1)));
  const ids = rows.map(() => []), pieces = rows.map(() => ""), done = rows.map(() => false);
  const pieceCache = new Map();
  const pieceOf = (t) => {
    let s = pieceCache.get(t);
    if (s === undefined) { s = tokenizer.decode([t], { skip_special_tokens: true }); pieceCache.set(t, s); }
    return s;
  };

  let past = null, len = 0;
  const feed = async (flat, n) => {   // flat: B*n token ids (row-major)
    const input_ids = new Tensor("int64", BigInt64Array.from(flat, (x) => BigInt(x)), [B, n]);
    const attention_mask = new Tensor("int64", new BigInt64Array(B * (len + n)).fill(1n), [B, len + n]);
    const out = await model.forward({ input_ids, attention_mask, past_key_values: past });
    past = model.getPastKeyValues(out, past);
    len += n;
    const V = out.logits.dims.at(-1), L = out.logits.dims.at(-2), d = out.logits.data;
    if (!(d instanceof Float32Array)) throw new Error("batched generation needs fp32 logits");
    return { d, V, L };
  };

  const t0 = performance.now();
  const flat0 = [];
  for (let b = 0; b < B; b++) flat0.push(...prompt);
  let { d, V, L } = await feed(flat0, P);
  const msPrefill = performance.now() - t0;
  const t1 = performance.now();
  let steps = 0;
  while (steps < maxNewTokens && done.some((x) => !x)) {
    const next = new Array(B);
    for (let b = 0; b < B; b++) {
      if (done[b]) { next[b] = [...eos][0]; continue; }
      const off = (b * L + (L - 1)) * V;
      const t = rows[b].greedy ? argmax(d, off, V) : sampleRow(d, off, V, rows[b].temperature ?? 0.8, rows[b].topP ?? 0.95, rngs[b]);
      next[b] = t;
      if (eos.has(t)) { done[b] = true; if (onRow) onRow(b, pieces[b], true); continue; }
      ids[b].push(t);
      const p = pieceOf(t);
      pieces[b] += p;
      if (p.includes("\n") && onRow) onRow(b, pieces[b], false);
    }
    steps++;
    if (onStep) onStep(steps, pieces, ids.map((r) => r.length), done);
    if (steps >= maxNewTokens || done.every((x) => x)) break;
    ({ d, V, L } = await feed(next, 1));
  }
  for (let b = 0; b < B; b++) if (!done[b]) { done[b] = true; if (onRow) onRow(b, pieces[b], true); }
  const texts = ids.map((r) => tokenizer.decode(r, { skip_special_tokens: true }).trim());
  return { texts, nTokens: ids.map((r) => r.length), steps, msPrefill, msDecode: performance.now() - t1 };
}
