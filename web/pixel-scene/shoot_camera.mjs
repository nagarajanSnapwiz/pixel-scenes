// Camera / parallax screenshots of simple.html (headless Chrome + puppeteer-core, launched like verify_simple_browser.mjs).
//   node web/pixel-scene/shoot_camera.mjs [--url http://localhost:8765/pixel-scene/simple.html] [--prompts "a;b"] [--out docs/camera] [--gif 1]
// Per prompt: a strip of the scene at 5 camera positions (static camera), a follow-mode strip, a check that drag editing still lands
// where the pointer is under a camera offset, and (with --gif 1, needs ffmpeg) an animated GIF of the default pan. Exit 1 on failures.
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
const here = path.dirname(fileURLToPath(import.meta.url));
const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => (x.startsWith('--') ? [...a, [x.slice(2), arr[i + 1]]] : a), []));
const url = args.url || 'http://localhost:8765/pixel-scene/simple.html';
const out = path.resolve(args.out || path.join(here, '..', '..', 'docs', 'camera'));
const PROMPTS = args.prompts ? args.prompts.split(';') : ['a fox runs across a snowy meadow at night', 'a camel near a cactus in the desert at dusk', 'a boat on a lake with mountains'];
const require = createRequire(import.meta.url);
const puppeteer = require('puppeteer-core');
const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const launch = { executablePath: chrome, headless: true, args: ['--window-size=1280,1100'] };
if (args.profile) launch.userDataDir = args.profile;   // keep the model cache between runs
const browser = await puppeteer.launch(launch);
fs.mkdirSync(out, { recursive: true });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const slug = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 40);
let checks = 0, failures = 0;
const check = (c, msg) => { checks++; if (!c) failures++; console.log(c ? 'ok:  ' : 'FAIL:', msg); };
const savePng = (file, dataUrl) => fs.writeFileSync(file, Buffer.from(dataUrl.split(',')[1], 'base64'));

const page = await browser.newPage();
await page.setViewport({ width: 1280, height: 1100 });
const errors = [];
page.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
await page.evaluateOnNewDocument(() => { try { localStorage.setItem('pixelScenes.samples', '1'); } catch (_) { /* */ } });
await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });
const t0 = Date.now();
await page.waitForFunction(() => document.getElementById('overlay').classList.contains('hidden') || document.getElementById('ovErr').textContent, { timeout: 600000, polling: 500 });
console.log(`models ready after ${((Date.now() - t0) / 1000).toFixed(1)}s`);
check(await page.evaluate(() => window.__simple.WORLD_W === 384 && window.__simple.cam.mode === 'pan'), 'default: world 384 px (2x view), camera mode pan');

// grab the native 192x128 canvas of the (single) scene, `scale`x, pixelated
const grab = () => page.evaluate(() => document.querySelector('#grid canvas.scene').toDataURL('image/png'));
async function settle() { await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))); }
async function strip(frames, file, scale = 3) {
  const url = await page.evaluate(async (frames, scale) => {
    const imgs = await Promise.all(frames.map((src) => new Promise((r) => { const i = new Image(); i.onload = () => r(i); i.src = src; })));
    const gap = 4, c = document.createElement('canvas');
    c.width = 192 * scale; c.height = imgs.length * 128 * scale + (imgs.length - 1) * gap;
    const x = c.getContext('2d'); x.fillStyle = '#fff'; x.fillRect(0, 0, c.width, c.height); x.imageSmoothingEnabled = false;
    imgs.forEach((im, k) => x.drawImage(im, 0, k * (128 * scale + gap), 192 * scale, 128 * scale));
    return c.toDataURL('image/png');
  }, frames, scale);
  savePng(file, url);
}

for (const [pi, prompt] of PROMPTS.entries()) {
  const name = `${pi + 1}_${slug(prompt)}`;
  await page.evaluate((p) => { window.__simple.setCamera('pan'); window.__simple.generate(p); }, prompt);
  await page.waitForFunction(() => window.__simple.run.phase === 'done', { timeout: 600000, polling: 500 });
  await page.evaluate(() => document.querySelector('#grid .card .bExp').click());
  await sleep(1200);
  const info = await page.evaluate(() => {
    const sc = window.__simple.scenes[0];
    return { graph: sc.repaired, objs: sc.sortedObjects.map((o) => ({ id: o.id, prompt: o.prompt, x: o.xBox, w: o.trimW, yFoot: o.yFoot, f: +o.parallax.toFixed(2), child: o.isChild })), bands: sc.resolvedBands.map((b) => `${b.id}:${b.prim}`), follow: sc.followId };
  });
  console.log(`\n[${prompt}]\n${info.graph}\nbands ${info.bands.join(' ')}; follow -> ${info.follow}\n` + info.objs.map((o) => `  ${o.id} "${o.prompt}" x=${o.x} w=${o.w} foot=${o.yFoot} f=${o.f}${o.child ? ' (child)' : ''}`).join('\n'));
  // 1. static camera at 5 positions
  const frames = [];
  for (const x of [0, 48, 96, 144, 192]) {
    await page.evaluate((x) => window.__simple.setCamera('static', x), x);
    await settle(); await sleep(60);
    frames.push(await grab());
  }
  await strip(frames, path.join(out, `${name}_positions.png`));
  savePng(path.join(out, `${name}_cam0.png`), frames[0]);
  // the picture must change with the camera, and every frame must be fully painted (no transparent / unpainted columns)
  const stats = await page.evaluate(async (frames) => {
    const res = [];
    for (const src of frames) {
      const im = await new Promise((r) => { const i = new Image(); i.onload = () => r(i); i.src = src; });
      const c = document.createElement('canvas'); c.width = 192; c.height = 128; const x = c.getContext('2d'); x.drawImage(im, 0, 0);
      const d = x.getImageData(0, 0, 192, 128).data; let transparent = 0; for (let i = 3; i < d.length; i += 4) if (d[i] < 255) transparent++;
      res.push({ transparent, sum: d.reduce((a, v, i) => (a + v * ((i % 97) + 1)) % 1000000007, 0) });
    }
    return res;
  }, frames);
  check(stats.every((s) => s.transparent === 0), `${name}: every camera position fully painted`);
  check(new Set(stats.map((s) => s.sum)).size === stats.length, `${name}: each camera position gives a different picture`);
  // 2. follow mode over ~6 s
  await page.evaluate(() => window.__simple.setCamera('follow'));
  const ff = [];
  for (let k = 0; k < 5; k++) { await sleep(1300); ff.push(await grab()); }
  await strip(ff, path.join(out, `${name}_follow.png`), 2);
  // 3. drag editing under a camera offset: open edit mode, camera at 120, drag the follow target 20 px right; it must land under the pointer
  const drag = await page.evaluate(async () => {
    const S = window.__simple, sc = S.scenes[0];
    sc.bEdit.click();
    S.setCamera('static', 120);
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const it = sc.sortedObjects.find((o) => !o.isChild && o.yFoot > 60 && (o.xBox - Math.round(120 * o.parallax)) > 10 && (o.xBox - Math.round(120 * o.parallax) + o.trimW) < 170);
    if (!it) return { skipped: true };
    const rect = sc.canvas.getBoundingClientRect(), k = rect.width / 192;
    const sx = it.xBox - Math.round(120 * it.parallax) + it.trimW / 2, sy = it.yBox + it.trimH / 2;
    return { id: it.id, sx, sy, cx: rect.left + sx * k, cy: rect.top + sy * k, k };
  });
  if (!drag.skipped) {
    await page.mouse.move(drag.cx, drag.cy); await page.mouse.down();
    for (let s = 1; s <= 5; s++) { await page.mouse.move(drag.cx + (20 * drag.k * s) / 5, drag.cy); await sleep(30); }
    await page.mouse.up(); await sleep(300);
    const after = await page.evaluate((id) => { const sc = window.__simple.scenes[0]; const o = sc.sortedObjects.find((x) => x.id === id); return { sx: o.xBox - Math.round(sc.camX * o.parallax) + o.trimW / 2, camX: sc.camX }; }, drag.id);
    check(Math.abs(after.sx - (drag.sx + 20)) <= 4 && after.camX === 120, `${name}: drag under camera 120 moved "${drag.id}" from ${drag.sx.toFixed(1)} to ${after.sx.toFixed(1)} (target ${(drag.sx + 20).toFixed(1)}); camera did not pan`);
    await page.evaluate(() => { const sc = window.__simple.scenes[0]; sc.card.querySelector('.bReset').click(); });
    await sleep(300);
    await page.evaluate(() => { const sc = window.__simple.scenes[0]; sc.card.querySelector('.bDone').click(); });
  } else console.log('drag check skipped (no suitable object in view)');
  await page.evaluate(() => { if (document.querySelector('.grid.has-exp')) document.querySelector('#grid .card .bExp').click(); });
  // 4. GIF of the default pan (camera positions sampled from the pan controller; animation keeps running in real time)
  if (args.gif === '1') {
    const dir = fs.mkdtempSync(path.join(out, '.frames-'));
    await page.evaluate(() => document.querySelector('#grid .card .bExp').click());
    const N = 64;
    for (let k = 0; k < N; k++) {
      // one full sweep 0 -> M -> 0 with the pan's cosine easing
      await page.evaluate((k, N) => { const M = window.__simple.WORLD_W - 192, p = k < N / 2 ? (2 * k) / N : 2 - (2 * k) / N; window.__simple.setCamera('static', (M * (1 - Math.cos(Math.PI * p))) / 2); }, k, N);
      await sleep(125);
      savePng(path.join(dir, `f${String(k).padStart(3, '0')}.png`), await grab());
    }
    try {
      execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', '8', '-i', path.join(dir, 'f%03d.png'), '-vf', 'scale=576:384:flags=neighbor,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=none', path.join(out, `${name}_pan.gif`)]);
      console.log('gif:', path.join(out, `${name}_pan.gif`));
    } catch (e) { console.log('ffmpeg failed:', e.message); }
    fs.rmSync(dir, { recursive: true, force: true });
    await page.evaluate(() => document.querySelector('#grid .card .bExp').click());
  }
}
check(errors.length === 0, `no page errors (${errors.slice(0, 5).join(' | ')})`);
await browser.close();
console.log(`${checks} checks, ${failures} failures; screenshots in ${out}`);
process.exit(failures ? 1 : 0);
