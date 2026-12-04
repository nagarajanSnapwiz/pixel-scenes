// v4 variant of test_constrained_e2e.mjs (the v3 file is untouched): end-to-end check of the browser v4 decoders in Node (transformers.js + onnxruntime-node).
//   node webapp/pixel-scene/test_constrained_e2e_v4.mjs --dtype q4 --mode look --n 20 --out out.json [--id smollm2-scene-v4] [--set test200|probe] [--prompts "a;b;c"] [--threads 2]
// modes: con = token-mask constrained (generateConstrained, logits processor) | look = token-mask + word lookahead (generateLookahead) | free = unconstrained greedy.
// Uses the SAME scene_constraint.js the planner worker uses, spec 'v4'. Items: runs/quant/test200_v4_ids.json (fixed test sample) / probe.jsonl / --prompts.
// Writes [{i, id, input, text, nTokens, secs, ...}]. Compare against experiments/scene_graph/runs/quant/gen_v4/*_con.jsonl (python, same ONNX, token mask) and
// runs/v4_ep3_lookahead_{test,probe}/preds.jsonl (python HF fp32, lookahead) with the summary this script prints when --compare is given.
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { buildTables, generateConstrained, generateLookahead } from './scene_constraint.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../..');
const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => (x.startsWith('--') ? [...a, [x.slice(2), arr[i + 1]]] : a), []));
const bundle = path.resolve(args.bundle || path.join(root, 'webapp/models'));
const modelId = args.id || 'smollm2-scene-v4';
const mode = args.mode || 'look';
const out = args.out || 'e2e_v4_out.json';
const n = Number(args.n || 10), threads = Number(args.threads || 2);
const set = args.set || 'test200';

const require = createRequire(import.meta.url);
const { env, AutoTokenizer, AutoModelForCausalLM } = require('@huggingface/transformers');
env.allowLocalModels = true; env.allowRemoteModels = false; env.localModelPath = bundle + '/';

const planner = JSON.parse(fs.readFileSync(path.join(bundle, modelId, 'planner.json'), 'utf8'));
const dtype = args.dtype || Object.values(planner.dtype.wasm)[0];
const system = planner.system, maxNew = planner.max_new_tokens || 300, spec = planner.spec;
const vocabWords = Object.keys(JSON.parse(fs.readFileSync(path.join(root, 'data/caption_corpora/raw/mini-pixel-art/vocab.json'), 'utf8')));
const jl = (f) => fs.readFileSync(f, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
let items;
if (args.prompts) items = args.prompts.split(';').map((input, i) => ({ id: 'p' + i, input }));
else if (set === 'probe') items = jl(path.join(root, 'data/scene_graph/labels_v4/probe.jsonl'));
else {
  const byid = Object.fromEntries(jl(path.join(root, 'data/scene_graph/labels_v4/test.jsonl')).map((r) => [r.id, r]));
  items = JSON.parse(fs.readFileSync(path.join(root, 'experiments/scene_graph/runs/quant/test200_v4_ids.json'), 'utf8')).map((id) => byid[id]);
}
items = items.slice(0, n);

let t0 = performance.now();
const tokenizer = await AutoTokenizer.from_pretrained(modelId);
const model = await AutoModelForCausalLM.from_pretrained(modelId, { dtype, session_options: { intraOpNumThreads: threads, interOpNumThreads: 1 } });
console.log(`loaded ${modelId} (${dtype}) in ${Math.round(performance.now() - t0)} ms; spec=${spec}; mode=${mode}`);
t0 = performance.now();
const tables = buildTables({ tokenizerJson: JSON.parse(fs.readFileSync(path.join(bundle, modelId, 'tokenizer.json'), 'utf8')), vocabWords, spec });
console.log(`token tables built in ${Math.round(performance.now() - t0)} ms`);

const res = [];
let tokTot = 0, secTot = 0;
for (let i = 0; i < items.length; i++) {
  const messages = [{ role: 'system', content: system }, { role: 'user', content: items[i].input }];
  const s = performance.now();
  const r = mode === 'look' ? await generateLookahead(model, tokenizer, messages, tables, { maxNewTokens: maxNew })
    : await generateConstrained(model, tokenizer, messages, tables, { maxNewTokens: maxNew, constrain: mode === 'con' });
  const secs = (performance.now() - s) / 1000;
  tokTot += r.nTokens; secTot += secs;
  res.push({ i, id: items[i].id, input: items[i].input, text: r.text, nTokens: r.nTokens, secs, deadEnds: r.deadEnds, maskMs: r.maskMs, beams: r.beams, firstTokChanged: r.firstTokChanged });
  console.log(i, `${secs.toFixed(2)}s`, r.nTokens, 'tok', r.beams !== undefined ? `beams=${r.beams} changed=${r.firstTokChanged}` : '', JSON.stringify(r.text.slice(0, 90)));
  fs.writeFileSync(out, JSON.stringify(res, null, 1));
}
console.log(`${items.length} items, ${tokTot} tokens, ${(tokTot / secTot).toFixed(1)} tok/s (${mode}, ${dtype}, ${threads} threads)`);

if (args.compare) {   // python reference: raw predictions from a jsonl ({id, raw|pred})
  const ref = Object.fromEntries(jl(path.resolve(args.compare)).map((r) => [r.id ?? r.input, (r.raw ?? r.pred ?? '').trim()]));
  let same = 0, tot = 0;
  for (const r of res) { const k = ref[r.id] !== undefined ? r.id : r.input; if (ref[k] === undefined) continue; tot++; same += ref[k] === r.text.trim(); }
  console.log(`identical to ${args.compare}: ${same}/${tot}`);
}
