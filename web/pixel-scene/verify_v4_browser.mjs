// Real-page check of the v4 planner bundle (headless Chrome + puppeteer-core): loads index.html?planner=<id>, runs "Plan" (constrained toggle on) for a few prompts,
// records raw output / tok/s / console errors, parses the output with the page's own parser, and saves canvas screenshots to screens/v4model_<n>_<slug>.png.
// Sprites are the page's built-in placeholder sprites (the m-p1 diffusion model is NOT loaded).
//   node webapp/pixel-scene/verify_v4_browser.mjs [--id smollm2-scene-v4] [--constrain 1|0] [--tag v4model] [--prompts "a;b"]
// Own static server WITHOUT cross-origin isolation => onnxruntime-web WASM runs single-threaded (numThreads = 1).
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
const here = path.dirname(fileURLToPath(import.meta.url));
const webroot = path.resolve(here, '..');
const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => (x.startsWith('--') ? [...a, [x.slice(2), arr[i + 1]]] : a), []));
const id = args.id || 'smollm2-scene-v4', tag = args.tag || 'v4model', constrain = (args.constrain ?? '1') !== '0';
const PROMPTS = args.prompts ? args.prompts.split(';') : ['camels walking past sand dunes at dusk with a campfire', 'a city skyline at night with a lit street lamp', 'a knight facing a dragon in front of mountains', 'a wide desert with dunes'];
const require = createRequire(import.meta.url);
const puppeteer = require('puppeteer-core');
const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const types = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.mjs': 'text/javascript', '.onnx': 'application/octet-stream' };
const server = http.createServer((req, res) => {
  const f = path.join(webroot, decodeURIComponent(new URL(req.url, 'http://x').pathname));
  if (!f.startsWith(webroot) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) { res.writeHead(404); return res.end('nope'); }
  res.writeHead(200, { 'content-type': types[path.extname(f)] || 'application/octet-stream', 'cache-control': 'no-store' });
  fs.createReadStream(f).pipe(res);
}).listen(0);
await new Promise((r) => server.on('listening', r));
const port = server.address().port;
const browser = await puppeteer.launch({ executablePath: chrome, headless: true, args: ['--window-size=1400,1900'] });
const page = await browser.newPage();
await page.setViewport({ width: 1400, height: 1900, deviceScaleFactor: 1 });
const errors = [];
page.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
page.on('console', (m) => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) errors.push('console: ' + m.text()); });
page.on('requestfailed', (r) => { if (/models\//.test(r.url())) errors.push('requestfailed: ' + r.url()); });
await page.goto(`http://localhost:${port}/pixel-scene/index.html?planner=${id}`, { waitUntil: 'networkidle2', timeout: 90000 });
await page.waitForFunction(() => window.__scene && /tuned bundle found/.test(document.getElementById('llmModelPill').textContent), { timeout: 30000 });
const cfg = await page.evaluate(() => window.__scene.planner);
console.log('planner config: tuned=', cfg.tuned, 'spec=', cfg.config.spec, 'dtype=', JSON.stringify(cfg.config.dtype));
await page.evaluate((c) => { document.getElementById('constrainToggle').checked = c; }, constrain);
fs.mkdirSync(path.join(here, 'screens'), { recursive: true });
const results = [];
let n = 0;
for (const prompt of PROMPTS) {
  n++;
  const t0 = Date.now();
  await page.evaluate((p) => { document.getElementById('llmModelPill').textContent = ''; document.getElementById('scenePromptInput').value = p; document.getElementById('btnPlanOnly').click(); }, prompt);
  await page.waitForFunction(() => /tok\/s/.test(document.getElementById('llmModelPill').textContent) || /(Planning Error|unavailable|failed)/i.test((document.getElementById('statusBanner') || {}).textContent || ''), { timeout: 600000, polling: 500 });
  await new Promise((r) => setTimeout(r, 800));
  const info = await page.evaluate(async () => {
    const S = window.__scene;
    const raw = document.getElementById('rawLlmOutput').value;
    const g = S.parseSceneGraph(raw);
    S.state.settings.showGuides = false;
    S.renderAt(4);
    await new Promise((r) => setTimeout(r, 200));
    const lc = S.state.lastCompile;
    return {
      pill: document.getElementById('llmModelPill').textContent, raw, parseErrors: g.errors, nObjs: g.objs.length, nLayers: g.layers.length, nRels: g.rels.length,
      anims: lc ? lc.spec.objects.map((o) => `${o.id}:${o.anim}`) : [], warns: lc ? lc.notes.filter((x) => x.level === 'warn').map((x) => x.text) : [],
      far: lc && lc.spec.bands ? lc.spec.bands.map((b) => b.role || b.kind || '').join(',') : '',
    };
  });
  const slug = prompt.toLowerCase().replace(/[^a-z0-9]+/g, '_').slice(0, 28);
  const file = path.join(here, 'screens', `${tag}_${n}_${slug}.png`);
  await (await page.$('#canvasContainer')).screenshot({ path: file });
  const full = file.replace('.png', '_page.png');
  await page.screenshot({ path: full });
  results.push({ prompt, secs: (Date.now() - t0) / 1000, file: path.relative(webroot, file), ...info });
  console.log(n, prompt, '\n  ', info.pill, '\n  parse errors:', JSON.stringify(info.parseErrors), '| warns:', JSON.stringify(info.warns), '\n' + info.raw.split('\n').map((l) => '    ' + l).join('\n'));
}
console.log('errors:', errors.length ? errors : 'none');
fs.writeFileSync(path.join(here, 'screens', `${tag}_report.json`), JSON.stringify({ id, constrain, errors, results }, null, 1));
await browser.close();
server.close();
