// v5 captures of simple.html (headless Chrome + puppeteer-core): for v5 gold sample stories (stories/v5_gold_sample.json, ?v5gold=<n>)
// a frame strip (16 frames), an animated GIF (subtitle burnt in) and frame-level checks.
//   node web/pixel-scene/shoot_v5.mjs [--url http://localhost:8776/pixel-scene/simple.html] [--gold 0,3,5] [--out docs/v5]
//                                    [--profile <chrome profile dir, keeps the model cache>] [--gif 0] [--every 1] [--frames 16]
// Checks per story: it loads and plays to the end, frames are fully painted, the panel lists every beat, beat subjects are in view a
// second into their beat (unless leaving / gone), say / think lines show bubbles, no page errors.
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import { drawSubtitle } from './pixel_font.js';
const here = path.dirname(fileURLToPath(import.meta.url));
const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => (x.startsWith('--') ? [...a, [x.slice(2), arr[i + 1]]] : a), []));
const url = args.url || 'http://localhost:8776/pixel-scene/simple.html';
const out = path.resolve(args.out || path.join(here, '..', '..', 'docs', 'v5'));
const gold = JSON.parse(fs.readFileSync(path.join(here, 'stories', 'v5_gold_sample.json'), 'utf8')).stories;
const picks = args.gold ? args.gold.split(',').map(Number) : gold.map((_, i) => i);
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
for (const gi of picks) {
  const g = gold[gi], name = `${String(gi).padStart(2, '0')}_${g.sid}`;
  const t0 = Date.now();
  await page.goto(`${url}?v5gold=${gi}`, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForFunction(() => window.__simple && window.__simple.story && window.__simple.story.v5 && (window.__simple.story.ready || /failed/.test(document.querySelector('.card.story .status')?.textContent || '')), { timeout: 900000, polling: 300 });
  const info = await page.evaluate(() => { const S = window.__simple.story; return { ready: S.ready, total: S.total, title: S.data && S.data.title, offsets: S.offsets, report: S.report && S.report.totals,
    scenes: S.scenes.map((sc) => ({ ticks: sc.tl.ticks, beats: sc.tl.beats, speech: sc.tl.speech.map((l) => ({ who: l.who, t0: l.t0, t1: l.t1 })) })), status: document.querySelector('.card.story .status').textContent,
    panelRows: document.querySelectorAll('.card.story .parsed .rep .ln').length }; });
  check(info.ready, `${name}: v5 story ready after ${((Date.now() - t0) / 1000).toFixed(1)}s (${info.title}; ${info.total} ticks = ${(info.total / 12).toFixed(1)} s) ${info.status}`);
  if (!info.ready) continue;
  const nBeats = info.scenes.reduce((a, s) => a + s.beats.length, 0);
  check(info.report && info.report.beats === nBeats && info.panelRows >= nBeats, `${name}: panel lists all ${nBeats} beats (${info.panelRows} rows)`);
  const every = Number(args.every || 1);
  const frames = [], subs = [], drawn = [];
  for (let T = 0; T < info.total; T += every) {
    const r = await page.evaluate((T) => {
      const d = window.__simple.seekStory(T);
      const c = document.querySelector('.card.story canvas.scene');
      return { d, px: Array.from(c.getContext('2d').getImageData(0, 0, 192, 128).data) };
    }, T);
    frames.push(Uint8ClampedArray.from(r.px)); subs.push(r.d.subtitle); drawn.push(r.d);
  }
  check(frames.every((f) => { for (let i = 3; i < f.length; i += 4) if (f[i] !== 255) return false; return true; }), `${name}: every frame fully painted`);
  let bad = [];
  info.scenes.forEach((sc, si) => {
    for (const b of sc.beats) {
      if (b.start == null) { bad.push(`beat ${b.i} never started`); continue; }
      if (['exit', 'vanish', 'fly', 'swim', 'drive', 'roll'].includes(b.motion) || b.rel === 'away' || b.rel === 'flee') continue;
      const T = info.offsets[si] + Math.min(b.start + 12, (b.end ?? b.start + 12));
      const d = drawn[Math.min(drawn.length - 1, Math.floor(T / every))];
      for (const id of b.who) {
        const a = d.actors.find((x) => x.id === id);
        if (a && (a.sx + a.w / 2 < 0 || a.sx - a.w / 2 > 192)) bad.push(`scene ${si} beat ${b.i} (${b.motion}): ${id} off-screen at x ${a.sx.toFixed(0)}`);
      }
    }
  });
  check(!bad.length, `${name}: beat subjects in view (${bad.join('; ') || 'all'})`);
  const lines = info.scenes.flatMap((s) => s.speech);
  if (lines.length) check(drawn.some((d) => d.speech.length), `${name}: speech bubbles shown (${lines.length} lines)`);
  // ---- strip: N evenly spaced frames, 2x, with subtitles, 4 columns
  const NF = Math.min(Number(args.frames || 16), frames.length);
  const pick = Array.from({ length: NF }, (_, k) => Math.round((k * (frames.length - 1)) / Math.max(1, NF - 1)));
  const cols = 4, rows = Math.ceil(pick.length / cols), k = 2, cw = W * k, ch = (H + SUB) * k, gap = 4;
  const SW = cols * cw + (cols - 1) * gap, SH = rows * ch + (rows - 1) * gap;
  const strip = new Uint8ClampedArray(SW * SH * 4).fill(255);
  pick.forEach((fi, n) => {
    const img = upscale(withSubtitle(frames[fi], subs[fi]), W, H + SUB, k);
    const X = (n % cols) * (cw + gap), Y = Math.floor(n / cols) * (ch + gap);
    for (let y = 0; y < ch; y++) strip.set(img.subarray(y * cw * 4, (y + 1) * cw * 4), ((Y + y) * SW + X) * 4);
  });
  fs.writeFileSync(path.join(out, `${name}_strip.png`), png(SW, SH, strip));
  if (args.gif !== '0') {
    const dir = fs.mkdtempSync(path.join(out, '.frames-'));
    frames.forEach((f, i) => fs.writeFileSync(path.join(dir, `f${String(i).padStart(4, '0')}.png`), png(W, H + SUB, withSubtitle(f, subs[i]))));
    try {
      execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', String(12 / every), '-i', path.join(dir, 'f%04d.png'), '-vf', 'scale=576:426:flags=neighbor,split[a][b];[a]palettegen=max_colors=192[p];[b][p]paletteuse=dither=none', path.join(out, `${name}.gif`)]);
      console.log('gif:', path.join(out, `${name}.gif`));
    } catch (e) { console.log('ffmpeg failed:', e.message); }
    fs.rmSync(dir, { recursive: true, force: true });
  }
  if (args.panel !== '0') { const el = await page.$('.card.story'); if (el) await el.screenshot({ path: path.join(out, `${name}_panel.png`) }); }
}
check(errors.length === 0, `no page errors (${errors.slice(0, 5).join(' | ')})`);
await browser.close();
console.log(`${checks} checks, ${failures} failures; captures in ${out}`);
process.exit(failures ? 1 : 0);
