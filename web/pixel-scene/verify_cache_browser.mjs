// Checks that simple.html keeps its big model files in the Cache API: loads the page twice in one browser profile and counts network bytes
// for model files on each load (the second load should only send small HEAD requests).
//   node webapp/pixel-scene/verify_cache_browser.mjs [--url https://pixel-scenes-v4.surge.sh/pixel-scene/simple.html]
import { createRequire } from 'node:module';
import fs from 'node:fs'; import os from 'node:os'; import path from 'node:path';
const require = createRequire(import.meta.url);
const puppeteer = require('puppeteer-core');
const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => (x.startsWith('--') ? [...a, [x.slice(2), arr[i + 1]]] : a), []));
const url = args.url || 'http://localhost:8765/pixel-scene/simple.html';
const chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'pscache-'));
const browser = await puppeteer.launch({ executablePath: chrome, headless: true, userDataDir });
let fails = 0;
async function load(label) {
  const page = await browser.newPage();
  const cdp = await page.createCDPSession(); await cdp.send('Network.enable');
  const reqs = new Map(); let modelBytes = 0, allBytes = 0, heads = 0;
  cdp.on('Network.requestWillBeSent', (e) => { reqs.set(e.requestId, { url: e.request.url, method: e.request.method }); if (e.request.method === 'HEAD') heads++; });
  cdp.on('Network.loadingFinished', (e) => { const r = reqs.get(e.requestId); allBytes += e.encodedDataLength; if (r && /\.onnx|palette\.bin/.test(r.url) && r.method === 'GET') modelBytes += e.encodedDataLength; });
  const t0 = Date.now();
  await page.goto(url, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__simple && window.__simple.ready && window.__simple.ready.planner && window.__simple.ready.diffuser, { timeout: 300000, polling: 500 });
  const ms = Date.now() - t0;
  const keys = await page.evaluate(async () => { const c = await caches.open('pixel-scene-models-v1'); return (await c.keys()).length; });
  const cs = await page.evaluate(() => ({ plan: window.__simple.load.plan.info.cache, diff: window.__simple.load.diff.info.cache }));
  console.log(`  ${label} cache stats: planner ${JSON.stringify(cs.plan)} diffuser ${JSON.stringify(cs.diff)}`);
  console.log(`${label}: ready in ${(ms / 1000).toFixed(1)}s, model bytes over network ${(modelBytes / 1e6).toFixed(1)} MB, all bytes ${(allBytes / 1e6).toFixed(1)} MB, HEAD checks ${heads}, cached files ${keys}`);
  await page.close();
  return { ms, modelBytes, keys, cs };
}
const a = await load('first load ');
await new Promise((r) => setTimeout(r, 3000));   // let cache.put() finish
const b = await load('second load');
const check = (ok, msg) => { console.log(`${ok ? 'ok:  ' : 'FAIL:'} ${msg}`); if (!ok) fails++; };
check(a.keys >= 11, `first load stored the model files (${a.keys} entries: 10 planner chunks + diffuser model + palette)`);
check(b.modelBytes < 1e6, `second load downloaded no model weights (${(b.modelBytes / 1e6).toFixed(2)} MB)`);
check(b.cs.plan.misses === 0 && b.cs.diff.misses === 0 && b.cs.plan.hits >= 10 && b.cs.diff.hits >= 2, `second load: every model file from cache (planner ${b.cs.plan.hits} hits, diffuser ${b.cs.diff.hits} hits, 0 downloads)`);
check(b.ms < a.ms, `second load was faster (${(a.ms / 1000).toFixed(1)}s -> ${(b.ms / 1000).toFixed(1)}s)`);
await browser.close(); fs.rmSync(userDataDir, { recursive: true, force: true });
console.log(fails ? `${fails} failures` : 'all cache checks passed'); process.exit(fails ? 1 : 0);
