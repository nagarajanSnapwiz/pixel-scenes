// End-to-end check of the in-browser v5 story planner in simple.html (headless Chrome + puppeteer-core): typed story -> "Play" (engine
// "In-browser model (v5)") -> v5 bundle loaded lazily (the v4 worker is swapped out) -> streamed generation -> scene built -> animation.
//   node web/pixel-scene/shoot_v5_live.mjs [--url http://localhost:8777/pixel-scene/simple.html] [--out docs/v5_live]
//        [--profile <chrome profile dir: keeps the model cache between runs>] [--only name1,name2] [--prompt 0]
// Per story: <name>_1_typed.png (the text box), <name>_2_planning.png (mid-generation: progress line), <name>_3_strip.png (12 frames with
// subtitles), <name>_4_page.png (picture + "What the model understood"). Plus timings.json: page load, planner loads / swaps, prefill,
// ms/token, total per story, the v4 prompt before and after, and memory (OS RSS of the Chrome processes, sampled every 250 ms, and
// the RSS right when each story became playable). Exit code 1 on a failed check.
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import { drawSubtitle } from './pixel_font.js';
const here = path.dirname(fileURLToPath(import.meta.url));
const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => (x.startsWith('--') ? [...a, [x.slice(2), arr[i + 1]]] : a), []));
const url = args.url || 'http://localhost:8777/pixel-scene/simple.html';
const out = path.resolve(args.out || path.join(here, '..', '..', 'docs', 'v5_live'));
const require = createRequire(import.meta.url);
const puppeteer = require('puppeteer-core');
const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const launch = { executablePath: chrome, headless: true, protocolTimeout: 0, args: ['--window-size=1280,1400', '--enable-precise-memory-info'] };
if (args.profile) launch.userDataDir = args.profile;
fs.mkdirSync(out, { recursive: true });
let checks = 0, failures = 0;
const check = (c, msg) => { checks++; if (!c) failures++; console.log(c ? 'ok:  ' : 'FAIL:', msg); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// five 5-sentence stories (natural children's book, dialogue, non-animal cast, two more), one long 2-scene story, one no-action text
const STORIES = [
  { name: 'childrens_book', kind: 'five', text: 'Once upon a time, a little brown bear lived at the edge of a sunny meadow. One morning she found a red ball lying in the grass. She rolled the ball toward her friend the rabbit. The rabbit hopped after it and pushed it back to the bear. They played together until the sun went down.' },
  { name: 'dialogue', kind: 'five', text: 'In the garden, a cat sat beside a small pond. A frog jumped onto a lily pad. "Good morning!" said the frog. "Do you want to play?" asked the cat. The frog laughed and swam away.' },
  { name: 'robot_astronaut', kind: 'five', text: 'On the surface of the moon, an astronaut stepped out of her rocket. A small robot rolled down the ramp behind her. The robot picked up a shiny rock and gave it to the astronaut. The astronaut waved at the earth in the dark sky. Then they both walked back to the rocket.' },
  { name: 'otter_river', kind: 'five', text: 'By a quiet river, an otter floated on its back. A heron stood still in the shallow water. Suddenly a fish jumped out of the river. The heron chased the fish, but the otter caught it first. The otter swam to the bank and ate the fish.' },
  { name: 'fox_snow', kind: 'five', text: 'On a snowy hill, a fox crept toward a sleeping rabbit. The rabbit woke up and ran into the forest. The fox followed it between the pine trees. An owl watched them from a high branch. At last the rabbit hid in a hollow log and the fox gave up.' },
  { name: 'farm_two_scenes', kind: 'long', text: 'In a busy farmyard, a pig rolled in the mud while a hen pecked at the corn. A dog barked at the hen and chased her around the barn. The farmer came out and called the dog. Later that night, the dog slept by the fire in the farmhouse kitchen. A cat crept across the table. The cat knocked a cup onto the floor. The dog woke up and barked at the cat.' },
  { name: 'no_action', kind: 'guard', text: 'It was a calm and quiet afternoon. Everything felt peaceful and still.' }
];
const PROMPT = 'a red barn on a green hill';
const only = args.only ? new Set(args.only.split(',')) : null;

// ---- tiny PNG writer (RGBA) + strip helpers (as shoot_v5.mjs)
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

// ---- memory: RSS of every process of this Chrome (browser + GPU + renderer + utility), sampled; the renderer holds the page and its workers
const browser = await puppeteer.launch(launch);
const rootPid = browser.process().pid;
function chromeRss() {
  const rows = execFileSync('ps', ['-A', '-o', 'pid=,ppid=,rss=,command=']).toString().trim().split('\n').map((l) => { const m = /^\s*(\d+)\s+(\d+)\s+(\d+)\s+(.*)$/.exec(l); return m && { pid: +m[1], ppid: +m[2], rss: +m[3] * 1024, cmd: m[4] }; }).filter(Boolean);
  const kids = new Map(); for (const r of rows) { if (!kids.has(r.ppid)) kids.set(r.ppid, []); kids.get(r.ppid).push(r); }
  const tree = []; const walk = (pid) => { for (const r of kids.get(pid) || []) { tree.push(r); walk(r.pid); } };
  const root = rows.find((r) => r.pid === rootPid); if (root) tree.push(root); walk(rootPid);
  const renderer = tree.filter((r) => /--type=renderer/.test(r.cmd)).reduce((a, r) => Math.max(a, r.rss), 0);
  return { total: tree.reduce((a, r) => a + r.rss, 0), renderer };
}
const mem = { phase: 'load', peaks: {}, samples: [] };
const memTimer = setInterval(() => {
  try {
    const m = chromeRss(); mem.samples.push({ t: Date.now(), phase: mem.phase, ...m });
    const p = mem.peaks[mem.phase] || (mem.peaks[mem.phase] = { total: 0, renderer: 0 });
    p.total = Math.max(p.total, m.total); p.renderer = Math.max(p.renderer, m.renderer);
  } catch { /* ps hiccup */ }
}, 250);
const MB = (b) => Math.round(b / 1e6);

const page = await browser.newPage();
await page.setViewport({ width: 1280, height: 1400 });
const errors = [];
page.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
const timings = { url, when: new Date().toISOString(), env: null, load: null, prompts: [], stories: [], memory: {} };
const phaseEnd = async (name) => { timings.memory[name] = { rssPeak: mem.peaks[name] && { totalMB: MB(mem.peaks[name].total), rendererMB: MB(mem.peaks[name].renderer) } }; console.log(`memory peak in ${name}:`, JSON.stringify(timings.memory[name].rssPeak)); };

// ---- 1. page load (v4 planner + diffuser)
const t0 = Date.now();
await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });
await page.waitForFunction(() => window.__simple && window.__simple.ready.diffuser && window.__simple.ready.planner, { timeout: 900000, polling: 200 });
timings.load = { pageReadyMs: Date.now() - t0, ...(await page.evaluate(() => ({ loadedMs: window.__simple.loadedMs, planner: window.__simple.plannerSlot.loads, diffuserMs: window.__simple.load.diff.info && window.__simple.load.diff.info.loadMs, threads: window.__simple.THREADS, coi: window.__simple.crossOriginIsolated, hc: navigator.hardwareConcurrency }))) };
console.log('loaded:', JSON.stringify(timings.load));
check(timings.load.coi, 'page is crossOriginIsolated (wasm threads)');
check(await page.evaluate(() => document.getElementById('storyEngine').value === 'v5' && !document.getElementById('storyGo').disabled), 'story engine defaults to "In-browser model (v5)", Play enabled');
await phaseEnd('load');

// ---- 2. v4 prompt (1 sample)
async function runPrompt(label) {
  mem.phase = label;
  await page.evaluate(() => { const b = document.querySelector('#seg button[data-n="1"]'); if (b) b.click(); });
  const s0 = Date.now();
  await page.evaluate((p) => { document.getElementById('prompt').value = p; document.getElementById('go').click(); }, PROMPT);
  await page.waitForFunction(() => window.__simple.run.phase === 'done' || /error/.test(document.getElementById('summary').textContent), { timeout: 600000, polling: 100 });
  const r = await page.evaluate(() => ({ planner: window.__simple.plannerSlot.id, msg: window.__simple.run.plannerMsg, totalMs: window.__simple.run.totalMs, loads: window.__simple.plannerSlot.loads, raw: window.__simple.scenes[0] && window.__simple.scenes[0].raw }));
  const m = r.msg || {};
  const row = { label, planner: r.planner, wallMs: Date.now() - s0, totalMs: Math.round(r.totalMs || 0), msPrefill: m.msPrefill, msDecode: m.msDecode, steps: m.steps, tokens: m.nTokens && m.nTokens[0], msPerTok: m.msDecode / Math.max(1, (m.steps || 1) - 1), planMs: m.ms, swapLoad: r.loads.length > 1 ? r.loads.at(-1) : null };
  timings.prompts.push(row);
  console.log(`prompt (${label}):`, JSON.stringify(row));
  check(r.planner === 'smollm2-scene-v4-fast' && m.steps > 0, `${label}: "${PROMPT}" planned by v4 (${row.tokens} tokens, ${row.msPerTok.toFixed(1)} ms/token)`);
  await page.screenshot({ path: path.join(out, `prompt_${label}.png`) });
  await phaseEnd(label);
}
if (args.prompt !== '0') await runPrompt('v4_prompt_first');

// ---- 3. stories
for (const st of STORIES) {
  if (only && !only.has(st.name)) continue;
  mem.phase = 'story_' + st.name;
  await page.evaluate(() => { const ta = document.getElementById('storyText'); ta.value = ''; ta.scrollIntoView({ block: 'start' }); });
  await page.type('#storyText', st.text, { delay: 0 });
  const main = await page.$('main');
  await main.screenshot({ path: path.join(out, `${st.name}_1_typed.png`), clip: await page.evaluate(() => { const r = document.getElementById('writer').getBoundingClientRect(); return { x: 0, y: Math.max(0, r.top + scrollY - 70), width: 1280, height: r.height + 110 }; }) });
  await page.evaluate(() => { window.__prevStory = window.__simple.story; window.__ststat = []; });
  const s0 = Date.now();
  await page.click('#storyGo');
  let planningShot = false, statuses = [];
  for (;;) {
    const s = await page.evaluate(() => { const S = window.__simple.story; const el = document.querySelector('.card.story .status'); return { st: el ? el.textContent : '', ready: !!(S && S !== window.__prevStory && S.ready), failed: /failed/.test(el ? el.textContent : ''), busy: window.__simple.v5Run.busy }; });
    if (s.st && statuses[statuses.length - 1] !== s.st) statuses.push(s.st);
    const tok = /: (\d+) tokens/.exec(s.st);
    if (!planningShot && tok && Number(tok[1]) >= 60) { await page.screenshot({ path: path.join(out, `${st.name}_2_planning.png`), clip: { x: 0, y: 0, width: 1280, height: 1100 } }); planningShot = true; }
    if (s.ready || s.failed) break;
    if (Date.now() - s0 > 600000) { console.log('timeout'); break; }
    await sleep(100);
  }
  const memAtReady = chromeRss();   // before the frame capture below (its page-side garbage inflates the renderer)
  const info = await page.evaluate(() => {
    const S = window.__simple.story, rep = S.report, p = window.__simple.v5Run.stats.at(-1);
    return { ready: S.ready, total: S.total, scenes: S.scenes.length, totals: rep && rep.totals, noActions: !!S.noActions, title: S.data && S.data.title,
      planned: p && (({ raw, ...x }) => x)(p), raw: p && p.raw, loads: window.__simple.plannerSlot.loads, planner: window.__simple.plannerSlot.id,
      lines: [...document.querySelectorAll('.parsed .rep .ln')].map((e) => e.textContent), fallbackBtn: !!document.querySelector('.parsed .rep .noact .bParser'),
      speech: S.scenes.flatMap((sc) => sc.tl.speech.map((l) => l.text)), status: document.querySelector('.card.story .status').textContent };
  });
  const row = { ...(info.planned || {}), name: st.name, kind: st.kind, clickToPlayMs: Date.now() - s0, scenes: info.scenes, beats: info.totals && info.totals.beats, other: info.totals && info.totals.other, droppedLines: info.totals && info.totals.droppedLines, swapLoad: info.planned && info.planned.loadMs ? info.loads.at(-1) : null, memAtReady: { totalMB: MB(memAtReady.total), rendererMB: MB(memAtReady.renderer) } };
  timings.stories.push(row);
  console.log(`story ${st.name}: ${JSON.stringify(row)}`);
  console.log('  statuses:', JSON.stringify(statuses.filter((x, i, a) => i < 3 || i > a.length - 4)));
  console.log(info.raw.split('\n').map((l) => '    | ' + l).join('\n'));
  console.log(info.lines.map((l) => '      ' + l).join('\n'));
  fs.writeFileSync(path.join(out, `${st.name}_plan.txt`), `${st.text}\n\n${info.raw}\n`);
  check(info.planner === 'smollm2-scene-v5-fast', `${st.name}: planned by the v5 bundle`);
  check(statuses.some((x) => /Planning with the in-browser model \(v5\): \d+ tokens · \d+ tok\/s/.test(x)), `${st.name}: progress line with tokens and tok/s`);
  if (st.kind === 'guard') {
    check(info.noActions ? info.fallbackBtn : info.totals && info.totals.beats > 0, `${st.name}: ${info.noActions ? '"the model found no actions" shown with the parser fallback button' : `the model found ${info.totals && info.totals.beats} beats (guard not needed)`}`);
    const el = await page.$('.card.story'); if (el) await el.screenshot({ path: path.join(out, `${st.name}_4_page.png`) });
    await phaseEnd(mem.phase);
    continue;
  }
  check(info.ready && info.totals.beats > 0, `${st.name}: playing after ${(row.clickToPlayMs / 1000).toFixed(1)} s with ${info.totals && info.totals.beats} beats in ${info.scenes} scene(s), ${(info.total / 12).toFixed(1)} s of animation`);
  if (st.kind === 'long') check(info.scenes >= 2, `${st.name}: two scenes (${info.scenes})`);
  if (st.name === 'dialogue') check(info.speech.length >= 1, `${st.name}: speech bubbles (${info.speech.join(' | ')})`);
  check(planningShot, `${st.name}: mid-generation screenshot taken`);
  if (!info.ready) { await phaseEnd(mem.phase); continue; }
  const frames = [], subs = [];
  for (let T = 0; T < info.total; T += 2) {
    const r = await page.evaluate((T) => {
      const d = window.__simple.seekStory(T); const c = document.querySelector('.card.story canvas.scene'); const px = c.getContext('2d').getImageData(0, 0, 192, 128).data;
      let b = ''; for (let i = 0; i < px.length; i += 8192) b += String.fromCharCode.apply(null, px.subarray(i, i + 8192));
      return { sub: d.subtitle, px: btoa(b) };
    }, T);
    frames.push(new Uint8ClampedArray(Buffer.from(r.px, 'base64'))); subs.push(r.sub);
  }
  check(frames.every((f) => { for (let i = 3; i < f.length; i += 4) if (f[i] !== 255) return false; return true; }), `${st.name}: every frame fully painted`);
  const NF = Math.min(12, frames.length);
  const pick = Array.from({ length: NF }, (_, k) => Math.round((k * (frames.length - 1)) / Math.max(1, NF - 1)));
  const cols = 4, rows = Math.ceil(pick.length / cols), k = 2, cw = W * k, ch = (H + SUB) * k, gap = 4;
  const SW = cols * cw + (cols - 1) * gap, SH = rows * ch + (rows - 1) * gap;
  const strip = new Uint8ClampedArray(SW * SH * 4).fill(255);
  pick.forEach((fi, n) => {
    const img = upscale(withSubtitle(frames[fi], subs[fi]), W, H + SUB, k);
    const X = (n % cols) * (cw + gap), Y = Math.floor(n / cols) * (ch + gap);
    for (let y = 0; y < ch; y++) strip.set(img.subarray(y * cw * 4, (y + 1) * cw * 4), ((Y + y) * SW + X) * 4);
  });
  fs.writeFileSync(path.join(out, `${st.name}_3_strip.png`), png(SW, SH, strip));
  await page.evaluate(() => window.__simple.seekStory(Math.floor(window.__simple.story.total * 0.45)));
  const card = await page.$('.card.story');
  await card.screenshot({ path: path.join(out, `${st.name}_4_page.png`) });
  await phaseEnd(mem.phase);
}

// ---- 4. back to a free prompt: v5 is swapped out, v4 back in
if (args.prompt !== '0') await runPrompt('v4_prompt_after_stories');
clearInterval(memTimer);
const peak = (k) => MB(Math.max(...mem.samples.map((s) => s[k])));
timings.memory.peak = { chromeTotalMB: peak('total'), rendererMB: peak('renderer') };
timings.memory.timeline = mem.samples.filter((_, i) => i % 4 === 0).map((s) => ({ t: s.t - mem.samples[0].t, phase: s.phase, totalMB: MB(s.total), rendererMB: MB(s.renderer) }));
console.log('peak memory:', JSON.stringify(timings.memory.peak));
check(errors.length === 0, `no page errors (${errors.slice(0, 5).join(' | ')})`);
fs.writeFileSync(path.join(out, 'timings.json'), JSON.stringify(timings, null, 1));
await browser.close();
console.log(`${checks} checks, ${failures} failures; captures in ${out}`);
process.exit(failures ? 1 : 0);
