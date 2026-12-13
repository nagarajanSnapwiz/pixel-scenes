// Typed-story captures of simple.html (headless Chrome + puppeteer-core) against `tools/serve.py --parser <animal-rigs>/motion`:
// types each story into "Write a story", presses Play (POST /api/parse -> animal-rigs' spaCy parser), waits for the story to play and
// writes a frame strip (subtitles burnt in with the page's pixel font) and a page screenshot with the "What the parser understood" panel.
//   node web/pixel-scene/shoot_parser.mjs [--url http://localhost:8773/pixel-scene/simple.html] [--out docs/parser] [--profile <chrome dir>]
//                                         [--only name,name]
// Also checks the static-hosting path: with /api/parse answering 404 (request interception) the writer says the parser is missing.
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import { drawSubtitle } from './pixel_font.js';
const here = path.dirname(fileURLToPath(import.meta.url));
const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => (x.startsWith('--') ? [...a, [x.slice(2), arr[i + 1]]] : a), []));
const url = args.url || 'http://localhost:8773/pixel-scene/simple.html';
const out = path.resolve(args.out || path.join(here, '..', '..', 'docs', 'parser'));
const STORIES = [
  { name: 'dialogue', text: 'A cat sits by the river. A dog walks up to the cat and says "Hello there!" The cat replies "Go away, I am fishing." The dog thinks "How rude." Then the dog leaves.' },
  { name: 'unknown_words', text: 'A penguin waddles across the ice. A kangaroo hops next to a dog. The dog barks at the kangaroo and the fox ponders the moon. A horse prances around the field.' },
  { name: 'many_characters', text: 'On the savanna, three zebras, two giraffes, an elephant, a rhino and a hippo graze. A lion and a leopard creep towards them. The zebras gallop away. The elephant trumpets and the lion runs off. The giraffes watch.' },
  { name: 'two_scenes', text: 'In the forest, a fox sneaks towards a sleeping rabbit. The rabbit wakes up and hops away. The fox chases it. Later, at night, the fox sits alone and thinks "Next time."' },
  { name: 'no_animals', text: 'It was a dark and stormy night. The wind howled through the trees and nobody was there.' }
].filter((s) => !args.only || args.only.split(',').includes(s.name));
const require = createRequire(import.meta.url);
const puppeteer = require('puppeteer-core');
const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const launch = { executablePath: chrome, headless: true, protocolTimeout: 0, args: ['--window-size=1280,1400'] };
if (args.profile) launch.userDataDir = args.profile;
const browser = await puppeteer.launch(launch);
fs.mkdirSync(out, { recursive: true });
let checks = 0, failures = 0;
const check = (c, msg) => { checks++; if (!c) failures++; console.log(c ? 'ok:  ' : 'FAIL:', msg); };

// ---- tiny PNG writer (RGBA)
const crcT = new Uint32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
const crc = (b) => { let c = 0xffffffff; for (const x of b) c = crcT[(c ^ x) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
const chunk = (t, d) => { const l = Buffer.alloc(4); l.writeUInt32BE(d.length); const td = Buffer.concat([Buffer.from(t), d]); const c = Buffer.alloc(4); c.writeUInt32BE(crc(td)); return Buffer.concat([l, td, c]); };
function png(w, h, rgba) {
  const raw = Buffer.alloc((w * 4 + 1) * h);
  for (let y = 0; y < h; y++) Buffer.from(rgba.buffer, rgba.byteOffset + y * w * 4, w * 4).copy(raw, y * (w * 4 + 1) + 1);
  const ih = Buffer.alloc(13); ih.writeUInt32BE(w, 0); ih.writeUInt32BE(h, 4); ih[8] = 8; ih[9] = 6;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ih), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}
const W = 192, H = 128, SUB = 14;
function withSubtitle(rgba, text) {
  const o = new Uint8ClampedArray(W * (H + SUB) * 4);
  o.set(rgba);
  const strip = new Uint8ClampedArray(W * SUB * 4);
  for (let i = 0; i < strip.length; i += 4) { strip[i] = 16; strip[i + 1] = 18; strip[i + 2] = 26; strip[i + 3] = 255; }
  drawSubtitle(strip, W, SUB, text);
  o.set(strip, W * H * 4);
  return o;
}
function upscale(rgba, w, h, k) {
  const o = new Uint8ClampedArray(w * k * h * k * 4);
  for (let y = 0; y < h * k; y++) for (let x = 0; x < w * k; x++) { const si = (Math.floor(y / k) * w + Math.floor(x / k)) * 4; o.set(rgba.subarray(si, si + 4), (y * w * k + x) * 4); }
  return o;
}

const page = await browser.newPage();
await page.setViewport({ width: 1280, height: 1400 });
const errors = [];
page.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
const t0 = Date.now();
await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });
await page.waitForFunction(() => window.__simple && window.__simple.parserState.state !== 'checking', { timeout: 60000, polling: 200 });
await page.waitForFunction(() => window.__simple.parserState.state !== 'loading', { timeout: 120000, polling: 300 });
const pst = await page.evaluate(() => ({ ...window.__simple.parserState, msg: document.getElementById('storyMsg').textContent }));
check(pst.state === 'ready', `parser available: ${pst.msg}`);
await page.waitForFunction(() => window.__simple.ready.diffuser && document.getElementById('overlay').classList.contains('hidden'), { timeout: 900000, polling: 500 });
console.log(`sprite model ready, overlay hidden after ${((Date.now() - t0) / 1000).toFixed(1)} s (planner ready: ${await page.evaluate(() => window.__simple.ready.planner)})`);

await page.select('#storyEngine', 'parser');   // the writer's default is the in-browser v5 planner (shoot_v5_live.mjs)
for (const st of STORIES) {
  const s0 = Date.now();
  await page.evaluate(() => { const ta = document.getElementById('storyText'); ta.value = ''; ta.focus(); });
  await page.type('#storyText', st.text, { delay: 0 });
  await page.evaluate(() => { window.__prevStory = window.__simple.story; });
  await page.click('#storyGo');
  await page.waitForFunction(() => { const S = window.__simple.story; return S && S !== window.__prevStory && S.parsed && (S.ready || /failed/.test(document.querySelector('.card.story .status')?.textContent || '')); }, { timeout: 900000, polling: 300 });
  const info = await page.evaluate(() => {
    const S = window.__simple.story, rep = S.report;
    return { ready: S.ready, total: S.total, scenes: S.scenes.length, totals: rep && rep.totals, msg: document.getElementById('storyMsg').textContent,
      lines: [...document.querySelectorAll('.parsed .rep .ln')].map((e) => e.textContent), flags: [...document.querySelectorAll('.parsed .rep .fl')].map((e) => e.dataset.kind + ': ' + e.textContent),
      panelOpen: document.querySelector('.card.story details.parsed').open && !document.querySelector('.card.story details.parsed').hidden,
      speech: S.scenes.flatMap((sc) => sc.tl.speech.map((l) => l.text)) };
  });
  check(info.ready, `${st.name}: typed story parsed and playing after ${((Date.now() - s0) / 1000).toFixed(1)} s (${info.scenes} scene(s), ${(info.total / 12).toFixed(1)} s; ${info.msg})`);
  check(info.panelOpen && info.lines.length >= 1, `${st.name}: "What the parser understood" shows ${info.lines.length} lines, ${info.flags.length} flags`);
  console.log(info.lines.map((l) => '      ' + l).join('\n'));
  if (!info.ready) continue;
  if (st.name === 'unknown_words') {
    check(info.flags.some((f) => /penguin/.test(f)) && info.flags.some((f) => /kangaroo/.test(f)), `${st.name}: unknown species flagged`);
    check(info.flags.some((f) => /^verb: .*ponders/.test(f)), `${st.name}: presence-only verb flagged with its fallback`);
    check(info.flags.some((f) => /^dropped/.test(f)), `${st.name}: sentences without a beat flagged`);
  }
  if (st.name === 'dialogue') check(info.speech.length === 3, `${st.name}: three speech lines (${info.speech.join(' | ')})`);
  if (st.name === 'no_animals') check(info.totals.beats === 0 && info.flags.filter((f) => /^dropped/.test(f)).length === 2, `${st.name}: both sentences flagged, backdrop scene plays`);
  // frames: every 2nd tick
  const frames = [], subs = [];
  for (let T = 0; T < info.total; T += 2) {
    const r = await page.evaluate((T) => { const d = window.__simple.seekStory(T); const c = document.querySelector('.card.story canvas.scene'); return { sub: d.subtitle, px: Array.from(c.getContext('2d').getImageData(0, 0, 192, 128).data) }; }, T);
    frames.push(Uint8ClampedArray.from(r.px)); subs.push(r.sub);
  }
  check(frames.every((f) => { for (let i = 3; i < f.length; i += 4) if (f[i] !== 255) return false; return true; }), `${st.name}: every frame fully painted`);
  check(subs.some(Boolean), `${st.name}: subtitles shown (${new Set(subs).size} distinct)`);
  const pick = Array.from({ length: Math.min(10, frames.length) }, (_, k) => Math.round((k * (frames.length - 1)) / Math.max(1, Math.min(10, frames.length) - 1)));
  const cols = 2, rows = Math.ceil(pick.length / cols), k = 2, cw = W * k, ch = (H + SUB) * k, gap = 4;
  const SW = cols * cw + (cols - 1) * gap, SH = rows * ch + (rows - 1) * gap;
  const strip = new Uint8ClampedArray(SW * SH * 4).fill(255);
  pick.forEach((fi, n) => {
    const img = upscale(withSubtitle(frames[fi], subs[fi]), W, H + SUB, k);
    const X = (n % cols) * (cw + gap), Y = Math.floor(n / cols) * (ch + gap);
    for (let y = 0; y < ch; y++) strip.set(img.subarray(y * cw * 4, (y + 1) * cw * 4), ((Y + y) * SW + X) * 4);
  });
  fs.writeFileSync(path.join(out, `${st.name}_strip.png`), png(SW, SH, strip));
  // the page: writer + picture + panel
  await page.evaluate(() => window.__simple.seekStory(Math.floor(window.__simple.story.total * 0.4)));
  const el = await page.$('main');
  await el.screenshot({ path: path.join(out, `${st.name}_page.png`) });
  console.log('wrote', path.join(out, `${st.name}_strip.png`), path.join(out, `${st.name}_page.png`));
}

// ---- static hosting: /api/parse missing -> a clear message, Play disabled, bundled stories still listed
{
  const p2 = await browser.newPage();
  await p2.setViewport({ width: 1280, height: 900 });
  await p2.setRequestInterception(true);
  p2.on('request', (r) => (r.url().includes('/api/parse') ? r.respond({ status: 404, contentType: 'text/html', body: '<h1>404</h1>' }) : r.continue()));
  await p2.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await p2.waitForFunction(() => window.__simple && window.__simple.parserState.state !== 'checking', { timeout: 60000, polling: 200 });
  await p2.select('#storyEngine', 'parser');
  const s = await p2.evaluate(() => ({ state: window.__simple.parserState.state, msg: document.getElementById('storyMsg').textContent, disabled: document.getElementById('storyGo').disabled, stories: document.querySelectorAll('#storySel option').length }));
  check(s.state === 'off' && /No story parser/.test(s.msg) && s.disabled, `static hosting: "${s.msg}" (Play disabled)`);
  check(s.stories > 1, `static hosting: bundled stories still listed (${s.stories - 1})`);
  await p2.close();
}
check(errors.length === 0, `no page errors (${errors.slice(0, 5).join(' | ')})`);
await browser.close();
console.log(`${checks} checks, ${failures} failures; captures in ${out}`);
process.exit(failures ? 1 : 0);
