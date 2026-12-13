// parse_worker.mjs -- long-lived story parser process for tools/serve.py --parser (POST /api/parse).
//
//   node tools/parse_worker.mjs --motion ~/experiments/animal-rigs/motion [--classifier 0]
//
// Runs animal-rigs' parser exactly as its own page and node scorer do (motion/js/story_worker.js, motion/eval/run.mjs): spaCy 3.7.5 +
// en_core_web_sm 3.7.1 under Pyodide 0.26.1 from the pinned wheels in motion/vendor/py, motion/py/parse_story.py exec'd with
// motion/js/lexicon.js injected as _LEX_JSON. Phrases the lexicon cannot place go to animal-rigs' verb classifier (MiniLM int8,
// onnxruntime-node) and the story is parsed a second time with its confident answers -- the same flow as animal-rigs motion/index.html.
// Every file is READ from the animal-rigs checkout at start-up; nothing is copied or written there (Pyodide's built-in packages are
// already in animal-rigs/node_modules/pyodide, so loadPackage only reads).
//
// Protocol (stdin / stdout, one JSON object per line):
//   out  {"ready": true, "ms": <boot ms>, "classifier": bool, "versions": {...}}   once, after boot (or {"fatal": "..."} and exit 1)
//   in   {"id": <any>, "text": "<story>"}
//   out  {"id": ..., "ir": {...}, "ms": <parse ms>}  |  {"id": ..., "error": "..."}
// Parses run one at a time (Pyodide is single-threaded); the server serialises requests and kills / restarts this process on a timeout.
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import readline from "node:readline";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => (x.startsWith("--") ? [...a, [x.slice(2), arr[i + 1]]] : a), []));
const MOTION = path.resolve(String(args.motion || "").replace(/^~(?=$|\/)/, process.env.HOME || "~"));
const out = (o) => process.stdout.write(JSON.stringify(o) + "\n");
const fatal = (msg) => { out({ fatal: msg }); process.exit(1); };
// Python / Pyodide must not print on our protocol channel
console.log = (...a) => process.stderr.write(a.join(" ") + "\n");

for (const f of ["py/parse_story.py", "js/lexicon.js", "vendor/py/manifest.json"]) if (!fs.existsSync(path.join(MOTION, f))) fatal(`--motion ${MOTION}: missing ${f} (expected an animal-rigs motion/ directory)`);
const reqFrom = createRequire(path.join(MOTION, "package-anchor.js"));   // resolve animal-rigs' own node_modules (pyodide, onnxruntime-node)

const UNSEEN_PY = `
def _px_unseen(ir_json):
    ir = json.loads(ir_json)
    out = []
    for se in ir.get("sentences", []):
        for tok in nlp(se["text"]):
            if tok.pos_ not in ("NOUN", "PROPN") or QTOK_RE.match(tok.text):
                continue
            l = lem(tok)
            if species_word(tok.text) or species_word(l) or l in PLACE or tok.lower_ in PLACE or l in TIME or tok.lower_ in TIME \\
                    or l in PROP or tok.lower_ in PROP or l in COLLECTIVE or l in NUMBER or verb_lemma(tok) in KNOWN_VERBS:
                continue
            out.append({"s": se["i"], "word": tok.text, "lemma": l, "dep": tok.dep_})
    return json.dumps(out)
`;
const t0 = Date.now();
let py = null, clf = null, toExtra = null, versions = {};
try {
  const pm = await import(pathToFileURL(reqFrom.resolve("pyodide")).href);
  const loadPyodide = pm.loadPyodide || (pm.default && pm.default.loadPyodide);
  const vendor = path.join(MOTION, "vendor", "py");
  const M = JSON.parse(fs.readFileSync(path.join(vendor, "manifest.json"), "utf8"));
  py = await loadPyodide({ stdout: () => {}, stderr: () => {} });
  await py.loadPackage([...M.builtin, ...M.wheels.map((w) => path.join(vendor, w))], { messageCallback: () => {}, errorCallback: () => {} });
  const ctx = vm.createContext({});
  vm.runInContext(fs.readFileSync(path.join(MOTION, "js", "lexicon.js"), "utf8"), ctx);
  py.globals.set("_LEX_JSON", JSON.stringify(ctx.LEXICON));
  await py.runPythonAsync(fs.readFileSync(path.join(MOTION, "py", "parse_story.py"), "utf8"));
  // diagnostics for the "what the parser understood" panel (pixel-scenes only; parse_story.py is untouched): per sentence, the nouns
  // the lexicon has no meaning for (not a species / alias / place / time / prop / number word) -- the words the parse silently skipped
  await py.runPythonAsync(UNSEEN_PY);
  versions = JSON.parse(py.runPython("import json, spacy; json.dumps({'spacy': spacy.__version__, 'model': nlp.meta['name'] + '-' + nlp.meta['version']})"));
  versions.pyodide = M.pyodide;
} catch (e) { fatal(`parser boot failed: ${(e && e.message) || e}`); }

if (args.classifier !== "0") {
  try {
    const dir = path.join(MOTION, "clf", "web");
    const ort = reqFrom("onnxruntime-node");
    const mod = await import(pathToFileURL(path.join(MOTION, "js", "verbclf.mjs")).href);
    clf = await mod.VerbClassifier.load(ort, { model: path.join(dir, "verbs.onnx"), vocabText: fs.readFileSync(path.join(dir, "vocab.txt"), "utf8"), meta: JSON.parse(fs.readFileSync(path.join(dir, "meta.json"), "utf8")) });
    toExtra = (preds) => mod.toExtra(preds, mod.THRESHOLD);
    versions.classifier = `verbclf (threshold ${mod.THRESHOLD})`;
  } catch (e) { process.stderr.write(`verb classifier unavailable (lexicon only): ${(e && e.message) || e}\n`); clf = null; }
}

function parseOnce(text, extra) {
  py.globals.set("_TEXT", text);
  py.globals.set("_EXTRA", extra ? JSON.stringify(extra) : null);
  return JSON.parse(py.runPython("parse_story(_TEXT, _EXTRA)"));
}
async function parse(text) {
  let ir = parseOnce(text, null);
  if (clf && ir.unknown && ir.unknown.length) {
    const preds = await clf.classify(ir.unknown);
    ir = parseOnce(text, toExtra(preds));
    ir.classified = preds.map((p) => ({ phrase: p.phrase, do: p.do, conf: +p.conf.toFixed(2), rel: p.rel, need: p.need }));
  }
  try { py.globals.set("_IR", JSON.stringify(ir)); ir.unseen = JSON.parse(py.runPython("_px_unseen(_IR)")); } catch (e) { ir.unseen = []; }
  return ir;
}

out({ ready: true, ms: Date.now() - t0, classifier: !!clf, versions });

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
let chain = Promise.resolve();
rl.on("line", (line) => {
  chain = chain.then(async () => {
    let id = null;
    try {
      const msg = JSON.parse(line);
      id = msg.id ?? null;
      if (typeof msg.text !== "string") throw new Error("text must be a string");
      const p0 = performance.now();
      const ir = await parse(msg.text);
      out({ id, ir, ms: Math.round(performance.now() - p0) });
    } catch (e) {
      out({ id, error: String((e && e.message) || e).split("\n").slice(-3).join(" ").slice(0, 500) });
    }
  });
});
rl.on("close", () => chain.then(() => process.exit(0)));
