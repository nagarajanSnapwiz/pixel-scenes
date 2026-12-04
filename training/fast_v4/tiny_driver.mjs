// node tiny_driver.mjs ort1201 ort1230 ...   -> op-support / correctness table in headless Chrome
import http from "node:http"; import fs from "node:fs"; import path from "node:path"; import { createRequire } from "node:module";
const ROOT = path.resolve(new URL("../../..", import.meta.url).pathname);
const require = createRequire(import.meta.url); const puppeteer = require("puppeteer-core");
const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".wasm": "application/wasm" };
const srv = http.createServer((req, res) => { const f = path.join(ROOT, decodeURIComponent(new URL(req.url, "http://x").pathname)); if (!fs.existsSync(f) || fs.statSync(f).isDirectory()) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { "content-type": types[path.extname(f)] || "application/octet-stream", "cross-origin-opener-policy": "same-origin", "cross-origin-embedder-policy": "require-corp" }); fs.createReadStream(f).pipe(res); }).listen(0);
await new Promise((r) => srv.on("listening", r)); const port = srv.address().port;
const browser = await puppeteer.launch({ executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", headless: true });
for (const o of process.argv.slice(2)) {
  const page = await browser.newPage();
  await page.goto(`http://localhost:${port}/experiments/scene_graph/fast_v4/tiny_check.html?ort=${encodeURIComponent(`http://localhost:${port}/experiments/scene_graph/fast_v4/node_modules/${o}/dist/`)}&threads=1`);
  try { await page.waitForFunction(() => window.__result, { timeout: 60000 }); console.log(o, JSON.stringify(await page.evaluate(() => window.__result))); } catch (e) { console.log(o, "timeout"); }
  await page.close();
}
await browser.close(); srv.close(); process.exit(0);
