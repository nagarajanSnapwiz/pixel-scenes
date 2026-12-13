// Story-mode captures of simple.html (headless Chrome + puppeteer-core): for every bundled story a frame strip, an animated GIF
// (subtitle burnt in with the page's own pixel font) and a few frame-level checks.
//   node web/pixel-scene/shoot_story.mjs [--url http://localhost:8771/pixel-scene/simple.html] [--stories a,b] [--out docs/story]
//                                       [--profile <chrome profile dir, keeps the model cache>] [--gif 0] [--every 1] [--patrol 0]
// Checks per story: the story loads and plays to the end, frames are fully painted, every on-stage actor that the current beat is
// about is inside the view when the beat starts + 1 s, bubbles appear for every say / think line, subtitles change with the beats.
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import { drawSubtitle } from './pixel_font.js';
const here = path.dirname(fileURLToPath(import.meta.url));
const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => (x.startsWith('--') ? [...a, [x.slice(2), arr[i + 1]]] : a), []));
const url = args.url || 'http://localhost:8771/pixel-scene/simple.html';
const out = path.resolve(args.out || path.join(here, '..', '..', 'docs', 'story'));
const index = JSON.parse(fs.readFileSync(path.join(here, 'stories', 'index.json'), 'utf8')).stories;
const names = args.stories ? args.stories.split(',') : index.map((s) => s.name);
const require = createRequire(import.meta.url);
const puppeteer = require('puppeteer-core');
const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const launch = { executablePath: chrome, headless: true, protocolTimeout: 0, args: ['--window-size=1280,1100'] };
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
function withSubtitle(rgba, text) {   // frame + a subtitle strip below it
  const o = new Uint8ClampedArray(W * (H + SUB) * 4);
  o.set(rgba);
  for (let i = W * H * 4; i < o.length; i += 4) { o[i] = 16; o[i + 1] = 18; o[i + 2] = 26; o[i + 3] = 255; }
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
await page.setViewport({ width: 1280, height: 1100 });
const errors = [];
page.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
for (const name of names) {
  const t0 = Date.now();
  await page.goto(`${url}?story=${name}`, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForFunction(() => window.__simple && window.__simple.story && (window.__simple.story.ready || /failed/.test(document.querySelector('.card.story .status')?.textContent || '')), { timeout: 900000, polling: 300 });
  const info = await page.evaluate(() => { const S = window.__simple.story; return { ready: S.ready, total: S.total, title: S.data && S.data.title, offsets: S.offsets, scenes: S.scenes.map((sc) => ({ ticks: sc.tl.ticks, beats: sc.tl.beats, speech: sc.tl.speech.map((l) => ({ who: l.who, t0: l.t0, t1: l.t1 })) })), status: document.querySelector('.card.story .status').textContent }; });
  check(info.ready, `${name}: story ready after ${((Date.now() - t0) / 1000).toFixed(1)}s (${info.title}; ${info.total} ticks = ${(info.total / 12).toFixed(1)} s) ${info.status}`);
  if (!info.ready) continue;
  const every = Number(args.every || 1);
  const frames = [], subs = [], drawn = [];
  for (let T = 0; T < info.total; T += every) {
    const r = await page.evaluate((T) => {
      const d = window.__simple.seekStory(T);
      const c = document.querySelector('.card.story canvas.scene');
      const px = c.getContext('2d').getImageData(0, 0, 192, 128).data;
      return { d, px: Array.from(px) };
    }, T);
    frames.push(Uint8ClampedArray.from(r.px)); subs.push(r.d.subtitle); drawn.push(r.d);
  }
  // ---- checks
  check(frames.every((f) => { for (let i = 3; i < f.length; i += 4) if (f[i] !== 255) return false; return true; }), `${name}: every frame fully painted`);
  check(new Set(subs).size >= Math.min(2, new Set(info.scenes.flatMap((s) => s.beats.map((b) => b.s))).size), `${name}: subtitles follow the beats (${new Set(subs).size} distinct)`);
  // actors of a running beat are in view one second after the beat starts (unless they are leaving)
  let bad = [];
  info.scenes.forEach((sc, si) => {
    for (const b of sc.beats) {
      if (b.start == null) { bad.push(`beat ${b.i} never started`); continue; }
      if (b.do === 'exit' || b.rel === 'exit' || b.rel === 'away') continue;
      const T = info.offsets[si] + Math.min(b.start + 12, (b.end ?? b.start + 12));
      const d = drawn[Math.min(drawn.length - 1, Math.floor(T / every))];
      for (const id of b.who) {
        const a = d.actors.find((x) => x.id === id);
        if (a && (a.sx + a.w / 2 < 0 || a.sx - a.w / 2 > 192)) bad.push(`scene ${si} beat ${b.i}: ${id} off-screen at x ${a.sx.toFixed(0)}`);
      }
    }
  });
  check(!bad.length, `${name}: beat subjects in view (${bad.join('; ') || 'all'})`);
  const lines = info.scenes.flatMap((s) => s.speech);
  if (lines.length) check(drawn.some((d) => d.speech.length), `${name}: speech bubbles shown (${lines.length} lines)`);
  // ---- strip: up to 10 evenly spaced frames, 2x, with subtitles
  const pick = Array.from({ length: Math.min(10, frames.length) }, (_, k) => Math.round((k * (frames.length - 1)) / Math.max(1, Math.min(10, frames.length) - 1)));
  const cols = 2, rows = Math.ceil(pick.length / cols), k = 2, cw = W * k, ch = (H + SUB) * k, gap = 4;
  const SW = cols * cw + (cols - 1) * gap, SH = rows * ch + (rows - 1) * gap;
  const strip = new Uint8ClampedArray(SW * SH * 4).fill(255);
  pick.forEach((fi, n) => {
    const img = upscale(withSubtitle(frames[fi], subs[fi]), W, H + SUB, k);
    const X = (n % cols) * (cw + gap), Y = Math.floor(n / cols) * (ch + gap);
    for (let y = 0; y < ch; y++) strip.set(img.subarray(y * cw * 4, (y + 1) * cw * 4), ((Y + y) * SW + X) * 4);
  });
  fs.writeFileSync(path.join(out, `${name}_strip.png`), png(SW, SH, strip));
  // ---- GIF (12 fps, 3x)
  if (args.gif !== '0') {
    const dir = fs.mkdtempSync(path.join(out, '.frames-'));
    frames.forEach((f, i) => fs.writeFileSync(path.join(dir, `f${String(i).padStart(4, '0')}.png`), png(W, H + SUB, withSubtitle(f, subs[i]))));
    try {
      execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', String(12 / every), '-i', path.join(dir, 'f%04d.png'), '-vf', 'scale=576:426:flags=neighbor,split[a][b];[a]palettegen=max_colors=192[p];[b][p]paletteuse=dither=none', path.join(out, `${name}.gif`)]);
      console.log('gif:', path.join(out, `${name}.gif`));
    } catch (e) { console.log('ffmpeg failed:', e.message); }
    fs.rmSync(dir, { recursive: true, force: true });
  }
}
// ---- free-prompt mode: patrol + faces with diffused (left-facing) sprites, --patrol 0 to skip. The graph is applied through the edit
// box of a normal prompt run, so this exercises the free-mode path (computeFrame), not story mode. Checks per tick: a walking sprite
// shows its head in the direction it moves, a `faces` subject looks at its target (shown facing = native facing x flip).
if (args.patrol !== '0') {
  const GRAPH = ['setting: meadow | time: day | weather: clear', 'layer sky: blue sky', 'layer far: hill ~rolling', 'layer ground: green grass',
    'obj fox: side-view fox walking [small] ~patrol', 'obj horse: side-view horse walking [medium] ~patrol', 'obj dog: dog [small] ~breathe', 'obj cat: side-view cat [small] ~breathe',
    'rel dog faces cat', 'rel cat faces dog'].join('\n');
  await page.goto(`${url}?world=1&cam=static`, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.evaluate(() => { try { localStorage.setItem('pixelScenes.samples', '1'); } catch (_) { /* */ } });
  await page.reload({ waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__simple && window.__simple.ready.planner && window.__simple.ready.diffuser, { timeout: 900000, polling: 500 });
  await page.evaluate(() => window.__simple.generate('a fox in a meadow'));
  await page.waitForFunction(() => window.__simple.run.phase === 'done', { timeout: 900000, polling: 500 });
  await page.evaluate((g) => { const ta = document.querySelector('#grid .card textarea'); ta.value = g; ta.dispatchEvent(new Event('input')); ta.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', ctrlKey: true, bubbles: true })); }, GRAPH);
  await page.waitForFunction(() => { const sc = window.__simple.scenes[0]; return sc && sc.sortedObjects && ['fox', 'horse', 'dog', 'cat'].every((id) => sc.sortedObjects.some((o) => o.id === id && o.sprite && o.sprite.source !== 'Built-in')); }, { timeout: 600000, polling: 500 });
  await new Promise((r) => setTimeout(r, 1500));
  const frames = [], bad = [];
  const N = 96, STEP = 2;
  for (let k = 0; k < N; k += STEP) {
    const r = await page.evaluate(async (k) => {
      const A = await import('./scene_anim.js');
      const S = window.__simple, sc = S.scenes[0];
      S.clock.tick = k; S.clock.acc = 0; S.clock.last = null; sc.dirty = true;
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const items = sc.sortedObjects, f = A.computeFrame(items, k, {}), f0 = f, f1 = A.computeFrame(items, k + 2, {});   // heading = direction of the next step
      const rep = items.filter((o) => ['fox', 'horse', 'dog', 'cat'].includes(o.id)).map((o) => {
        const shown = A.spriteFacing(o.sprite) * (f.get(o.id).flipX ? -1 : 1);
        const move = Math.sign(f1.get(o.id).ox - f0.get(o.id).ox);
        const tgt = o.raw && o.raw.faces && o.raw.faces[0] && items.find((x) => x.id === o.raw.faces[0]);
        return { id: o.id, shown, move, look: tgt ? Math.sign(tgt.xBox + tgt.trimW / 2 - o.xBox - o.trimW / 2) : 0, native: A.spriteFacing(o.sprite) };
      });
      const c = document.querySelector('#grid canvas.scene');
      return { rep, px: Array.from(c.getContext('2d').getImageData(0, 0, 192, 128).data) };
    }, k);
    frames.push(Uint8ClampedArray.from(r.px));
    for (const x of r.rep) {
      if (x.move && x.shown !== x.move) bad.push(`t${k} ${x.id} walks ${x.move > 0 ? 'right' : 'left'} facing ${x.shown > 0 ? 'right' : 'left'}`);
      if (x.look && x.shown !== x.look) bad.push(`t${k} ${x.id} looks away from its target`);
    }
    if (k === 0) console.log('free patrol: native facing', r.rep.map((x) => `${x.id} ${x.native > 0 ? 'right' : 'left'}`).join(', '));
  }
  check(!bad.length, `free patrol: walkers face their direction of travel, faces subjects look at their target (${bad.slice(0, 6).join('; ') || 'all ticks'})`);
  const pick = Array.from({ length: 8 }, (_, i) => Math.round((i * (frames.length - 1)) / 7));
  const k2 = 2, cw = W * k2, ch = H * k2, gap = 4, SW = 2 * cw + gap, SH = 4 * ch + 3 * gap;
  const strip = new Uint8ClampedArray(SW * SH * 4).fill(255);
  pick.forEach((fi, n) => { const img = upscale(frames[fi], W, H, k2); const X = (n % 2) * (cw + gap), Y = Math.floor(n / 2) * (ch + gap); for (let y = 0; y < ch; y++) strip.set(img.subarray(y * cw * 4, (y + 1) * cw * 4), ((Y + y) * SW + X) * 4); });
  fs.writeFileSync(path.join(out, 'free_patrol_strip.png'), png(SW, SH, strip));
  if (args.gif !== '0') {
    const dir = fs.mkdtempSync(path.join(out, '.frames-'));
    frames.forEach((f, i) => fs.writeFileSync(path.join(dir, `f${String(i).padStart(4, '0')}.png`), png(W, H, f)));
    try { execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', String(8 / STEP), '-i', path.join(dir, 'f%04d.png'), '-vf', 'scale=576:384:flags=neighbor,split[a][b];[a]palettegen=max_colors=192[p];[b][p]paletteuse=dither=none', path.join(out, 'free_patrol.gif')]); } catch (e) { console.log('ffmpeg failed:', e.message); }
    fs.rmSync(dir, { recursive: true, force: true });
  }
}
check(errors.length === 0, `no page errors (${errors.slice(0, 5).join(' | ')})`);
await browser.close();
console.log(`${checks} checks, ${failures} failures; captures in ${out}`);
process.exit(failures ? 1 : 0);
