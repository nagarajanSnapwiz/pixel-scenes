// Renders aesthetics_grid.html in headless Chrome, prints the summary table and saves full-page screenshots (split into parts).
import { createRequire } from 'node:module'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const here = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url); const puppeteer = require('puppeteer-core');
const url = process.argv[2] || 'http://localhost:8765/pixel-scene/aesthetics_grid.html';
const out = process.argv[3] || path.join(here, 'screens', 'grade');
const browser = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true });
const page = await browser.newPage(); await page.setViewport({ width: 1400, height: 900, deviceScaleFactor: 1 });
const errs = []; page.on('pageerror', (e) => errs.push(e.message)); page.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
await page.goto(url, { waitUntil: 'domcontentloaded' });
await page.waitForFunction(() => document.body.dataset.done, { timeout: 600000, polling: 1000 });
console.log(await page.evaluate(() => document.getElementById('status').textContent));
console.log(await page.evaluate(() => [...document.querySelectorAll('table.sum tr')].map((r) => [...r.children].map((c) => c.textContent).join(' | ')).join('\n')));
const rows = await page.$$('.row');
for (let i = 0; i < rows.length; i += 6) {
  const a = await rows[i].boundingBox(), b = await rows[Math.min(rows.length - 1, i + 5)].boundingBox();
  await page.screenshot({ path: `${out}_${String(i / 6 + 1).padStart(2, '0')}.png`, clip: { x: 0, y: a.y - 4, width: 1400, height: b.y + b.height - a.y + 8 }, captureBeyondViewport: true });
}
await page.screenshot({ path: `${out}_full.png`, fullPage: true });
console.log('errors:', errs.length ? errs.slice(0, 5) : 'none'); await browser.close();
