// node worker_test.mjs [--threads 2] [--batch 1] [--prompts "a;b"]  -> runs simple_planner_worker_fast.js in headless Chrome with the real bundle, prints texts + timings
import http from "node:http"; import fs from "node:fs"; import path from "node:path"; import { createRequire } from "node:module";
const ROOT = path.resolve(new URL("../../..", import.meta.url).pathname);
const A = {}; for (let i = 2; i < process.argv.length; i += 2) A[process.argv[i].replace(/^--/, "")] = process.argv[i + 1];
const require = createRequire(import.meta.url); const puppeteer = require("puppeteer-core");
const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".wasm": "application/wasm", ".onnx": "application/octet-stream" };
const srv = http.createServer((req, res) => { const f = path.join(ROOT, decodeURIComponent(new URL(req.url, "http://x").pathname)); if (!fs.existsSync(f) || fs.statSync(f).isDirectory()) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { "content-type": types[path.extname(f)] || "application/octet-stream", "cache-control": "no-store", "cross-origin-opener-policy": "same-origin", "cross-origin-embedder-policy": "require-corp", "cross-origin-resource-policy": "same-origin" }); fs.createReadStream(f).pipe(res); }).listen(0);
await new Promise((r) => srv.on("listening", r)); const port = srv.address().port, o = `http://localhost:${port}`;
const prompts = (A.prompts || "camels walking past sand dunes at dusk with a campfire;a knight facing a dragon in front of mountains;a wide desert with dunes").split(";");
const fv = "/experiments/scene_graph/fast_v4/";
const qs = new URLSearchParams({ base: `${o}/webapp/models/`, threads: A.threads || 2, batch: A.batch || 1, prompts: JSON.stringify(prompts), ort: `${o}${fv}node_modules/ort1230/dist/`, tjs: `${o}${fv}node_modules/@huggingface/transformers/dist/transformers.min.js` });
const browser = await puppeteer.launch({ executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", headless: true });
const page = await browser.newPage(); const errs = []; page.on("pageerror", (e) => errs.push(e.message)); page.on("console", (m) => { if (m.type() === "error") errs.push(m.text()); });
await page.goto(`${o}${fv}worker_test.html?${qs}`);
await page.waitForFunction(() => window.__result, { timeout: 600000, polling: 500 });
const r = await page.evaluate(() => window.__result);
console.log(JSON.stringify({ error: r.error, ready: r.ready, errs: errs.slice(0, 4) }));
for (const x of r.runs || []) console.log(JSON.stringify({ prompt: x.prompt, nTokens: x.nTokens, steps: x.steps, msPrefill: x.msPrefill, msDecode: x.msDecode, ms: x.ms, prefixLen: x.prefixLen })), console.log(x.texts[0]);
await browser.close(); srv.close(); process.exit(0);
