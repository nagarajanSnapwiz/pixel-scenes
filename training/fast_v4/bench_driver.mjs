// Headless-Chrome driver for webapp/pixel-scene/bench_planner.html (puppeteer-core). Own static server (random port) WITH COOP/COEP so WASM threads work.
//   node bench_driver.mjs [--ort ort1201] [--model <path rel. to project root>] [--threads 2] [--batch 1] [--n 20] [--prefix 1] [--vmap <path>] [--so JSON] [--cfg JSON] [--gen file] [--out results.jsonl] [--steps 1]
// Reports page numbers + peak RSS summed over the whole Chrome process tree (ps), sampled every 200 ms.
import http from "node:http"; import fs from "node:fs"; import path from "node:path"; import { execSync } from "node:child_process"; import { createRequire } from "node:module";
const ROOT = path.resolve(new URL("../../..", import.meta.url).pathname);
const A = {}; for (let i = 2; i < process.argv.length; i += 2) A[process.argv[i].replace(/^--/, "")] = process.argv[i + 1];
const require = createRequire(import.meta.url); const puppeteer = require("puppeteer-core");
const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".wasm": "application/wasm", ".onnx": "application/octet-stream" };
const srv = http.createServer((req, res) => {
  const f = path.join(ROOT, decodeURIComponent(new URL(req.url, "http://x").pathname));
  if (!f.startsWith(ROOT) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) { res.writeHead(404); return res.end("nope"); }
  res.writeHead(200, { "content-type": types[path.extname(f)] || "application/octet-stream", "cache-control": "no-store", "cross-origin-opener-policy": "same-origin", "cross-origin-embedder-policy": "require-corp", "cross-origin-resource-policy": "same-origin", "content-length": fs.statSync(f).size });
  fs.createReadStream(f).pipe(res);
}).listen(0);
await new Promise((r) => srv.on("listening", r)); const port = srv.address().port;
const fp = "/experiments/scene_graph/fast_v4/";
const ortDir = A.ort && A.ort.startsWith("http") ? A.ort : `http://localhost:${port}${fp}node_modules/${A.ort || "ort1201"}/dist/`;
const qs = new URLSearchParams({ ep: A.ep || "wasm", ort: ortDir, model: `http://localhost:${port}/${A.model || "webapp/models/smollm2-scene-v4/onnx/model_int8.onnx"}`, threads: A.threads || 2, batch: A.batch || 1, n: A.n || 20, auto: 1,
  prompts: `http://localhost:${port}${fp}${A.prompts || "prompts20.json"}`, prefix: A.prefix || 0, maxnew: A.maxnew || 300, warm: A.warm ?? 1, gen: A.gen ? 1 : 0, steps: A.steps || 0, skip: A.skip || 0, tokenwise: A.tokenwise || 0 });
if (A.tokenwise) qs.set("tokenwise", "1"); else qs.delete("tokenwise");
if (A.chunks) qs.set("chunks", `http://localhost:${port}/${A.chunks}`);
if (A.vmap) qs.set("vmap", `http://localhost:${port}/${A.vmap}`); if (A.so) qs.set("so", A.so); if (A.cfg) qs.set("cfg", A.cfg); if (A.idle) qs.delete("auto");
const browser = await puppeteer.launch({ protocolTimeout: 0, executablePath: process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", headless: true, args: ["--no-first-run", "--enable-features=SharedArrayBuffer", ...(A.ep === "webgpu" ? ["--enable-unsafe-webgpu"] : [])] });
const pid = browser.process().pid; let peak = 0;
const procs = () => { try { const t = execSync("ps -axo pid=,ppid=,rss=", { encoding: "utf8" }).trim().split("\n").map((l) => l.trim().split(/\s+/).map(Number)); const kids = new Set([pid]); let ch = true; while (ch) { ch = false; for (const [p, pp] of t) if (kids.has(pp) && !kids.has(p)) { kids.add(p); ch = true; } } return t.filter(([p]) => kids.has(p)).map(([, , r]) => r / 1024); } catch { return [0]; } };
const rss = () => procs().reduce((a, b) => a + b, 0);
let peakProc = 0;
const timer = setInterval(() => { const ps = procs(); peak = Math.max(peak, ps.reduce((a, b) => a + b, 0)); peakProc = Math.max(peakProc, ...ps); }, 200);
const T0 = Date.now(); const page = await browser.newPage(); const errs = [];
page.on("error", (e) => errs.push("CRASH " + e.message)); page.on("close", () => errs.push("page closed"));
page.on("pageerror", (e) => errs.push(e.message)); page.on("console", (m) => { if (m.type() === "error") errs.push(m.text()); });
await page.goto(`http://localhost:${port}/webapp/pixel-scene/bench_planner.html?${qs}`);
let r;
if (A.idle) { await new Promise((x) => setTimeout(x, 3000)); r = { idle: true }; } else try { const dl = Date.now() + +(A.timeout || 3000) * 1000; for (;;) { r = await page.evaluate(() => window.__result || null); if (r) break; if (Date.now() > dl) throw new Error("deadline"); await new Promise((x) => setTimeout(x, 1000)); } } catch (e) { r = { error: "timeout/" + e.message + " after " + Math.round((Date.now() - T0) / 1000) + "s", stack: String(e.stack).slice(0, 400) }; }
const finalProcs = procs().sort((a, b) => b - a); clearInterval(timer); peak = Math.max(peak, rss());
await browser.close(); srv.close();
r.peakRssMB = Math.round(peak); r.peakProcMB = Math.round(peakProc); r.finalProcMB = Math.round(finalProcs[0] || 0); r.ortVer = (A.ort || "").replace("ort", ""); r.errs = errs.slice(0, 3); r.tag = A.tag || null;
if (r.gens && A.gen) { fs.writeFileSync(A.gen, r.gens.map((g) => JSON.stringify(g)).join("\n") + "\n"); delete r.gens; }
console.log(JSON.stringify(r)); if (A.out) fs.appendFileSync(A.out, JSON.stringify(r) + "\n");
process.exit(0);
