// Sprite-based surroundings screenshots of simple.html (headless Chrome + puppeteer-core, launched like shoot_camera.mjs).
//   node web/pixel-scene/shoot_surround.mjs [--url http://localhost:8765/pixel-scene/simple.html] [--prompts "a;b"] [--stories wolves]
//        [--out docs/surround] [--compare 1] [--profile <chrome profile dir, keeps the model cache>]
// Per prompt: the scene at 3 static camera positions (0, middle, end of the travel) as one strip (<n>_<slug>.png, 3x) plus the scene
// graph / surround captions in surround.txt; with --compare 1 also the same plan with ?surround=0 (<n>_<slug>_off.png). Per story: 3 story
// ticks with different camera positions. Checks: every frame fully painted, no page errors, every surround sprite arrived. Exit 1 on failures.
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
const here = path.dirname(fileURLToPath(import.meta.url));
const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => (x.startsWith('--') ? [...a, [x.slice(2), arr[i + 1]]] : a), []));
const url = args.url || 'http://localhost:8765/pixel-scene/simple.html';
const out = path.resolve(args.out || path.join(here, '..', '..', 'docs', 'surround'));
const PROMPTS = args.prompts ? args.prompts.split(';').filter(Boolean) : [
  'an astronaut walking in crystal mines', 'a robot in a mushroom cave', 'a knight walking through a dark forest', 'a fox in a snowy pine forest',
  'a camel in the desert at dusk', 'a cat in a cozy library room', 'a diver swimming in a coral reef'];
const STORIES = (args.stories ?? 'wolves').split(',').filter(Boolean);
const require = createRequire(import.meta.url);
const puppeteer = require('puppeteer-core');
const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const launch = { executablePath: chrome, headless: true, args: ['--window-size=1280,1100'] };
if (args.profile) launch.userDataDir = args.profile;
const browser = await puppeteer.launch(launch);
fs.mkdirSync(out, { recursive: true });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const slug = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 40);
let checks = 0, failures = 0;
const check = (c, msg) => { checks++; if (!c) failures++; console.log(c ? 'ok:  ' : 'FAIL:', msg); };
const savePng = (file, dataUrl) => fs.writeFileSync(file, Buffer.from(dataUrl.split(',')[1], 'base64'));
const log = [];

async function openPage(q) {
  const page = await browser.newPage();
  await page.setViewport({ width: 1280, height: 1100 });
  page.errors = [];
  page.on('pageerror', (e) => page.errors.push('pageerror: ' + e.message));
  // (a 404 console line is the /api/parse probe of a server started without --parser: expected, the page says so itself)
  page.on('console', (m) => { if (m.type() === 'error' && !/status of 404/.test(m.text())) page.errors.push('console: ' + m.text()); });
  await page.evaluateOnNewDocument(() => { try { localStorage.setItem('pixelScenes.samples', '1'); } catch (_) { /* */ } });
  await page.goto(url + q, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForFunction(() => document.getElementById('overlay').classList.contains('hidden') || document.getElementById('ovErr').textContent, { timeout: 600000, polling: 500 });
  return page;
}
async function strip(page, frames, file, scale = 3) {
  const u = await page.evaluate(async (frames, scale) => {
    const imgs = await Promise.all(frames.map((src) => new Promise((r) => { const i = new Image(); i.onload = () => r(i); i.src = src; })));
    const gap = 4, c = document.createElement('canvas');
    c.width = 192 * scale; c.height = imgs.length * 128 * scale + (imgs.length - 1) * gap;
    const x = c.getContext('2d'); x.fillStyle = '#fff'; x.fillRect(0, 0, c.width, c.height); x.imageSmoothingEnabled = false;
    imgs.forEach((im, k) => x.drawImage(im, 0, k * (128 * scale + gap), 192 * scale, 128 * scale));
    return c.toDataURL('image/png');
  }, frames, scale);
  savePng(file, u);
}
async function painted(page, frames) {
  return page.evaluate(async (frames) => {
    let bad = 0;
    for (const src of frames) {
      const im = await new Promise((r) => { const i = new Image(); i.onload = () => r(i); i.src = src; });
      const c = document.createElement('canvas'); c.width = 192; c.height = 128; const x = c.getContext('2d'); x.drawImage(im, 0, 0);
      const d = x.getImageData(0, 0, 192, 128).data; for (let i = 3; i < d.length; i += 4) if (d[i] < 255) bad++;
    }
    return bad === 0;
  }, frames);
}
const grabFree = (page) => page.evaluate(() => document.querySelector('#grid canvas.scene').toDataURL('image/png'));
async function shootPrompt(page, prompt, file) {
  await page.evaluate((p) => { window.__simple.setCamera('static', 0); window.__simple.generate(p); }, prompt);
  await page.waitForFunction(() => window.__simple.run.phase === 'done', { timeout: 600000, polling: 500 });
  await page.evaluate(() => document.querySelector('#grid .card .bExp').click());
  await sleep(900);
  const info = await page.evaluate(() => {
    const S = window.__simple, sc = S.scenes[0], p = sc.surroundPlan;
    return { graph: sc.repaired, surround: sc.spec.surround || null, M: S.WORLD_W - 192,
      plan: p ? { ground: p.ground.length, far: p.far.length, fore: p.fore.length, ceilBack: p.ceilBack.length, ceilFront: p.ceilFront.length, missing: p.missing } : null };
  });
  const frames = [];
  for (const x of [0, info.M / 2, info.M]) {
    await page.evaluate((x) => window.__simple.setCamera('static', x), x);
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    await sleep(80);
    frames.push(await grabFree(page));
  }
  await strip(page, frames, file);
  await page.evaluate(() => document.querySelector('#grid .card .bExp').click());
  return { info, frames };
}

// ---------------------------------------------------------------- free prompts
const page = await openPage('');
console.log('models ready');
for (const [pi, prompt] of PROMPTS.entries()) {
  const name = `${pi + 1}_${slug(prompt)}`;
  const { info, frames } = await shootPrompt(page, prompt, path.join(out, `${name}.png`));
  const roles = info.surround ? Object.entries(info.surround.roles).map(([r, c]) => `surround ${r}: ${c.join(', ')}`).join('\n') : '(none)';
  log.push(`## ${prompt}\n${info.graph}\n# ${info.surround ? `${info.surround.source} (${info.surround.biome})` : ''}\n${roles}\n# plan ${JSON.stringify(info.plan)}\n`);
  console.log(`\n[${prompt}]\n${info.graph}\n${roles}\nplan ${JSON.stringify(info.plan)}`);
  check(info.plan && info.plan.missing === 0 && info.plan.ground > 0, `${name}: surround plan complete with ground scatter`);
  check(await painted(page, frames), `${name}: every camera position fully painted`);
}
check(page.errors.length === 0, `no page errors (${page.errors.slice(0, 4).join(' | ')})`);
await page.close();

if (args.compare === '1') {
  const off = await openPage('?surround=0');
  for (const [pi, prompt] of PROMPTS.entries()) await shootPrompt(off, prompt, path.join(out, `${pi + 1}_${slug(prompt)}_off.png`));
  check(off.errors.length === 0, `?surround=0: no page errors (${off.errors.slice(0, 4).join(' | ')})`);
  await off.close();
}

// ---------------------------------------------------------------- stories
for (const name of STORIES) {
  const sp = await openPage(`?story=${encodeURIComponent(name)}`);
  await sp.waitForFunction(() => { const s = window.__simple.story; return s && s.ready && s.scenes.every((x) => !x.surroundPlan || !x.surroundPlan.missing); }, { timeout: 600000, polling: 500 });
  const total = await sp.evaluate(() => window.__simple.story.total);
  const frames = [], cams = [];
  for (const u of [0.12, 0.3, 0.75]) {
    const d = await sp.evaluate((T) => window.__simple.seekStory(T), Math.round(total * u));
    cams.push(`${d.si}:${d.camX.toFixed(0)}`);
    frames.push(await sp.evaluate(() => document.querySelector('#grid .card.story canvas').toDataURL('image/png')));
  }
  await strip(sp, frames, path.join(out, `story_${name}.png`));
  const sur = await sp.evaluate(() => window.__simple.story.scenes.map((s) => s.surround && `${s.surround.source} (${s.surround.biome}): ${JSON.stringify(s.surround.roles)}`));
  log.push(`## story ${name}\n${sur.join('\n')}\n# frames (scene:camX) ${cams.join(' ')}\n`);
  console.log(`\n[story ${name}] ${sur.join(' | ')} frames ${cams.join(' ')}`);
  check(await painted(sp, frames), `story ${name}: frames fully painted`);
  check(sp.errors.length === 0, `story ${name}: no page errors (${sp.errors.slice(0, 4).join(' | ')})`);
  await sp.close();
}
fs.writeFileSync(path.join(out, 'surround.txt'), log.join('\n'));
await browser.close();
console.log(`${checks} checks, ${failures} failures; screenshots in ${out}`);
process.exit(failures ? 1 : 0);
