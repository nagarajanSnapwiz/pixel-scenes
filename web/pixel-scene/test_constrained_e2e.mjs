// End-to-end check of the browser constrained decoder in Node (transformers.js + onnxruntime-node), no browser needed.
//   node webapp/pixel-scene/test_constrained_e2e.mjs --ids 0,13,26 --dtype q8 --mode con --out out.json [--bundle webapp/models] [--id smollm2-scene]
// Runs the SAME scene_constraint.js module the planner worker uses, on dev items, and writes {index: {text, nTokens, deadEnds, maskMs, secs}}.
// Compare with the Python constrained output via experiments/scene_graph/constrained_compare.py.
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { buildTables, generateConstrained } from './scene_constraint.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../..');
const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => (x.startsWith('--') ? [...a, [x.slice(2), arr[i + 1]]] : a), []));
const bundle = path.resolve(args.bundle || path.join(root, 'webapp/models'));
const modelId = args.id || 'smollm2-scene';
const dtype = args.dtype || 'q8';
const mode = args.mode || 'con';
const ids = (args.ids || '0,1,2').split(',').map(Number);
const out = args.out || 'e2e_out.json';

const require = createRequire(import.meta.url);
const { env, AutoTokenizer, AutoModelForCausalLM } = require('@huggingface/transformers');
env.allowLocalModels = true; env.allowRemoteModels = false; env.localModelPath = bundle + '/';

const planner = fs.existsSync(path.join(bundle, modelId, 'planner.json')) ? JSON.parse(fs.readFileSync(path.join(bundle, modelId, 'planner.json'), 'utf8')) : {};
const system = planner.system || 'Convert the scene description into a scene graph.';
const maxNew = planner.max_new_tokens || 300;
const vocabWords = Object.keys(JSON.parse(fs.readFileSync(path.join(root, 'data/caption_corpora/raw/mini-pixel-art/vocab.json'), 'utf8')));
const dev = fs.readFileSync(path.join(root, 'data/scene_graph/labels_v3/dev.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l));

let t0 = performance.now();
const tokenizer = await AutoTokenizer.from_pretrained(modelId);
const model = await AutoModelForCausalLM.from_pretrained(modelId, { dtype });
console.log(`loaded ${modelId} (${dtype}) in ${Math.round(performance.now() - t0)} ms`);
t0 = performance.now();
const tables = buildTables({ tokenizerJson: JSON.parse(fs.readFileSync(path.join(bundle, modelId, 'tokenizer.json'), 'utf8')), vocabWords });
console.log(`token tables built in ${Math.round(performance.now() - t0)} ms`);

const res = {};
for (const i of ids) {
  const messages = [{ role: 'system', content: system }, { role: 'user', content: dev[i].input }];
  const s = performance.now();
  const r = await generateConstrained(model, tokenizer, messages, tables, { maxNewTokens: maxNew, constrain: mode === 'con' });
  res[i] = { text: r.text, nTokens: r.nTokens, deadEnds: r.deadEnds, maskMs: r.maskMs, secs: (performance.now() - s) / 1000 };
  console.log(i, `${res[i].secs.toFixed(2)}s`, r.nTokens, 'tok', JSON.stringify(r.text.slice(0, 80)));
  fs.writeFileSync(out, JSON.stringify(res, null, 1));
}
