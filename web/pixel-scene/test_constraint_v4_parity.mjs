// Mask-for-mask parity of the JS v4 grammar (scene_constraint.js, spec 'v4') with the python reference (constrained_v4.py).
//   python: experiments/scene_graph/dump_masks_v4.py runs/quant/v4/mask_dump.json 200    (gold v4 outputs: token ids + sha1 of the allowed set per step)
//   node  : node webapp/pixel-scene/test_constraint_v4_parity.mjs [dump.json] [bundle_dir]
// Also checks the helper methods used by the lookahead decoder on a few hand-made states. v3 mode is not exercised here (see test_constrained_e2e.mjs).
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { buildTables, Tables } from './scene_constraint.js';
const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../..');
const dump = JSON.parse(fs.readFileSync(process.argv[2] || path.join(root, 'experiments/scene_graph/runs/quant/v4/mask_dump.json'), 'utf8'));
const bundle = process.argv[3] || path.join(root, 'webapp/models/smollm2-scene-v4');
const vocabWords = Object.keys(JSON.parse(fs.readFileSync(path.join(root, 'data/caption_corpora/raw/mini-pixel-art/vocab.json'), 'utf8')));
const tables = buildTables({ tokenizerJson: JSON.parse(fs.readFileSync(path.join(bundle, 'tokenizer.json'), 'utf8')), vocabWords, spec: 'v4' });
let steps = 0, bad = 0, firstBad = null;
for (const it of dump) {
  let st = tables.INIT;
  for (let k = 0; k < it.ids.length; k++) {
    const al = Array.from(tables.allowed(st)).sort((a, b) => a - b);
    const h = crypto.createHash('sha1').update(al.join(',')).digest('hex').slice(0, 12);
    steps++;
    if (h !== it.hashes[k]) { bad++; if (!firstBad) firstBad = { id: it.id, step: k, tok: it.ids[k], st: JSON.stringify(st).slice(0, 120) }; break; }
    st = tables.advance(st, it.ids[k]);
    if (st === null) { bad++; if (!firstBad) firstBad = { id: it.id, step: k, why: 'advance null' }; break; }
  }
}
console.log(`mask parity: ${dump.length} items, ${steps} steps, ${bad} items with a mismatch`, firstBad || '');
// lookahead helpers on a vocab word that is a proper prefix of a longer vocab word (e.g. shack|shackle)
const adv = (s, str) => { let st = s; for (const ch of str) { st = tables.step(st, ch); if (!st) throw new Error('dead at ' + ch); } return st; };
const ws = new Set(vocabWords);
const short = vocabWords.find((w) => w.length >= 4 && vocabWords.some((x) => x !== w && x.startsWith(w) && x.length > w.length));
const long = vocabWords.find((x) => x !== short && x.startsWith(short));
const s0 = adv(tables.INIT, 'setting: x | time: day | weather: clear\nobj a:');
const sp = adv(s0, ' ');
const sPart = adv(s0, ' ' + short.slice(0, -1)), sFull = adv(s0, ' ' + short);
console.log(`prefix word "${short}" (also a prefix of "${long}")`);
const [cont, end] = tables.splitAllowed(sFull);
const checks = {
  'wordsStarted(word start)=0': Tables.wordsStarted(sp) === 0,
  'wordsStarted(inside word)=1': Tables.wordsStarted(sFull) === 1,
  'incomplete(strict prefix)': tables.isIncompletePrefix(sPart) === !ws.has(short.slice(0, -1)),
  'complete(full word)': tables.isCompleteWord(sFull) && !tables.isIncompletePrefix(sFull),
  'split: has continue + end tokens': cont.length > 0 && end.length > 0,
};
for (const [k, v] of Object.entries(checks)) console.log(v ? 'ok  ' : 'FAIL', k);
const ok = bad === 0 && Object.values(checks).every(Boolean);
console.log(ok ? 'PASS' : 'FAIL');
process.exit(ok ? 0 : 1);
