// After one load of simple.html, compare every Cache API entry's stored version with what a fresh HEAD request reports
// (exactly what model_cache.js does on the next visit). "match" = the stored copy will be reused; "unknown" = reused too (HEAD not readable).
import { createRequire } from 'node:module'; import fs from 'node:fs'; import os from 'node:os'; import path from 'node:path';
const require = createRequire(import.meta.url); const puppeteer = require('puppeteer-core');
const url = process.argv[2] || 'http://localhost:8765/pixel-scene/simple.html';
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'psver-'));
const browser = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true, userDataDir: dir });
const page = await browser.newPage();
await page.goto(url, { waitUntil: 'domcontentloaded' });
await page.waitForFunction(() => window.__simple && window.__simple.ready.planner && window.__simple.ready.diffuser, { timeout: 300000, polling: 500 });
await new Promise((r) => setTimeout(r, 3000));
const rows = await page.evaluate(async () => {
  const v = (h) => h.get('etag') || [h.get('last-modified'), h.get('content-length')].filter(Boolean).join('|') || '';
  const c = await caches.open('pixel-scene-models-v1'); const out = [];
  for (const req of await c.keys()) {
    const hit = await c.match(req); const stored = hit.headers.get('x-model-version') || '';
    let now = null; try { const r = await fetch(req.url, { method: 'HEAD', cache: 'no-store' }); now = r.ok ? v(r.headers) : null; } catch {}
    out.push({ file: req.url.replace(/^.*\/(resolve\/main|models)\//, ''), mb: +(Number(hit.headers.get('content-length')) / 1e6).toFixed(1), verdict: now === null || !stored ? 'unknown(reuse)' : now === stored ? 'match(reuse)' : `CHANGED stored=${stored} now=${now}` });
  }
  return out;
});
for (const r of rows) console.log(`${r.verdict.padEnd(16)} ${String(r.mb).padStart(6)} MB  ${r.file}`);
const bad = rows.filter((r) => r.verdict.startsWith('CHANGED'));
const hasDiff = rows.some((r) => /model\.onnx$/.test(r.file)), plan = rows.filter((r) => /model_c\d+\.onnx$/.test(r.file)).length;
console.log(`planner chunks cached: ${plan}/10, diffuser model cached: ${hasDiff}, would re-download: ${bad.length}`);
await browser.close(); fs.rmSync(dir, { recursive: true, force: true });
process.exit(bad.length || plan < 10 || !hasDiff ? 1 : 0);
