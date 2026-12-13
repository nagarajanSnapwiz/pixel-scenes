// Deployed-site check (headless Chrome + puppeteer-core; NOT part of `npm test`): the landing page, story.html and simple.html on a
// static host such as GitHub Pages (COOP/COEP from coi-serviceworker.js) or the local dev server.
//   node web/pixel-scene/verify_pages.mjs [--base https://nagarajansnapwiz.github.io/pixel-scenes/] [--out docs/deploy]
//        [--story "Robot and astronaut"] [--prompt "a red barn on a green hill"] [--profile <chrome dir>]
// Checks: landing links resolve and open the two pages; story.html is crossOriginIsolated, loads the v5 bundle, plays one example story
// end to end (plan -> sprites -> frames advance, "What the model understood" filled, parser engine hidden without /api/parse); simple.html
// generates one prompt; no console errors / failed requests on any page. Screenshots + timings.json in --out. Exit code 1 on a failed check.
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
const here = path.dirname(fileURLToPath(import.meta.url));
const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => (x.startsWith('--') ? [...a, [x.slice(2), arr[i + 1]]] : a), []));
const base = (args.base || 'https://nagarajansnapwiz.github.io/pixel-scenes/').replace(/\/?$/, '/');
const out = path.resolve(args.out || path.join(here, '..', '..', 'docs', 'deploy'));
const STORY = args.story || 'Robot and astronaut';
const PROMPT = args.prompt || 'a red barn on a green hill';
const require = createRequire(import.meta.url);
const puppeteer = require('puppeteer-core');
const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const launch = { executablePath: chrome, headless: true, protocolTimeout: 0, args: ['--window-size=1280,1400'] };
if (args.profile) launch.userDataDir = args.profile;
fs.mkdirSync(out, { recursive: true });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let checks = 0, failures = 0;
const check = (c, msg) => { checks++; if (!c) failures++; console.log(c ? 'ok:  ' : 'FAIL:', msg); };
const T = { base, when: new Date().toISOString() };

const browser = await puppeteer.launch(launch);
async function openPage() {
  const page = await browser.newPage();
  await page.setViewport({ width: 1280, height: 1400, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
  page.on('console', (m) => {   // (GET /api/parse is the parser probe: a 404 there just means "no parser on this server"; it is skipped on *.github.io)
    const u = (m.location() || {}).url || '';
    if (m.type() === 'error' && !(/\/api\/parse$/.test(u) && /404/.test(m.text()))) errors.push('console: ' + m.text().slice(0, 300) + (u ? ' @ ' + u.slice(0, 140) : ''));
  });
  page.on('requestfailed', (r) => { const t = (r.failure() || {}).errorText || ''; if (!/ERR_ABORTED/.test(t)) errors.push('requestfailed: ' + r.url().slice(0, 140) + ' ' + t); });
  page.on('response', (r) => { if (r.status() >= 400 && !/\/api\/parse$/.test(r.url())) errors.push('http ' + r.status() + ' ' + r.url().slice(0, 140)); });
  page.errors = errors;
  return page;
}
// the page reloads itself once when coi-serviceworker first takes control: wait for the app handle on the isolated page
async function bootApp(page, url) {
  const t0 = Date.now();
  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 120000 });
  for (;;) {
    const s = await page.evaluate(() => ({ coi: self.crossOriginIsolated, app: !!window.__simple })).catch(() => null);   // (null while navigating)
    if (s && s.coi && s.app) return Date.now() - t0;
    if (Date.now() - t0 > 60000) return null;
    await sleep(200);
  }
}
async function waitFor(page, fn, ms, arg) {
  const t0 = Date.now();
  for (;;) {
    const v = await page.evaluate(fn, arg).catch(() => null);
    if (v) return v;
    if (Date.now() - t0 > ms) return null;
    await sleep(250);
  }
}

// ---------------------------------------------------------------------------------------------- 1. landing page
{
  const page = await openPage();
  const r = await page.goto(base, { waitUntil: 'load', timeout: 60000 });
  check(r && r.ok(), `landing ${base} -> HTTP ${r && r.status()}`);
  await sleep(300);
  const links = await page.evaluate(() => [...document.querySelectorAll('a.card')].map((a) => ({ text: a.querySelector('h2').textContent, href: a.href })));
  console.log('links:', JSON.stringify(links));
  check(links.some((l) => /Scene from a prompt/.test(l.text) && /pixel-scene\/simple\.html$/.test(l.href)), 'landing links "Scene from a prompt" -> pixel-scene/simple.html');
  check(links.some((l) => /Story → animation \(v5 model\)/.test(l.text) && /pixel-scene\/story\.html$/.test(l.href)), 'landing links "Story → animation (v5 model)" -> pixel-scene/story.html');
  for (const l of links) { const s = await page.evaluate(async (u) => (await fetch(u, { method: 'HEAD' })).status, l.href); check(s === 200, `${l.href} -> HTTP ${s}`); }
  check(await page.evaluate(() => document.getElementById('title').width > 20), 'pixel title drawn');
  await page.screenshot({ path: path.join(out, 'landing.png') });
  await Promise.all([page.waitForNavigation({ waitUntil: 'domcontentloaded' }), page.click('a.card[href$="story.html"]')]);
  check(/story\.html$/.test(page.url()), `clicking the story card opens ${page.url()}`);
  check(page.errors.length === 0, `landing: no console errors (${page.errors.join(' | ')})`);
  await page.close();
}

// ---------------------------------------------------------------------------------------------- 2. story.html: v5 bundle + one example story
{
  const page = await openPage();
  const url = base + 'pixel-scene/story.html';
  const boot = await bootApp(page, url);
  check(boot != null, `story.html is crossOriginIsolated (coi-serviceworker) after ${boot} ms`);
  const t0 = Date.now();
  const diff = await waitFor(page, () => document.getElementById('overlay').classList.contains('hidden') && window.__simple.diffuserMs, 600000);
  const tOverlay = Date.now() - t0;
  const plan = await waitFor(page, () => window.__simple.plannerSlot.ready && window.__simple.plannerSlot.loads[0], 600000);
  const env = await page.evaluate(() => ({ threads: window.__simple.THREADS, plannerId: window.__simple.plannerSlot.id, cache: window.__simple.load.plan.info && window.__simple.load.plan.info.cache, loadedMs: window.__simple.loadedMs, diffuserMs: window.__simple.diffuserMs,
    engineHidden: document.getElementById('storyEngine').hidden, parser: window.__simple.parserState.state, examples: [...document.querySelectorAll('#examples button')].map((b) => b.textContent), backLinks: [...document.querySelectorAll('.nav a')].map((a) => a.getAttribute('href')) }));
  console.log('story env:', JSON.stringify(env));
  check(env.plannerId === 'smollm2-scene-v5-fast' && !!plan, `v5 planner loaded from the site (${plan && plan.ms} ms, cache ${JSON.stringify(env.cache)})`);
  check(env.examples.length >= 5, `${env.examples.length} example stories`);
  check(env.engineHidden && env.parser === 'off', `parser engine hidden without /api/parse (state ${env.parser})`);
  check(env.backLinks.includes('simple.html') && env.backLinks.includes('../'), 'links back to simple.html and home');
  T.story = { bootMs: boot, overlayHiddenMs: tOverlay, diffuserMs: env.diffuserMs, plannerLoadMs: plan && plan.ms, pageLoadedMs: env.loadedMs, threads: env.threads, plannerCache: env.cache };
  await page.screenshot({ path: path.join(out, 'story_loaded.png') });
  const tc = Date.now();
  const clicked = await page.evaluate((label) => { const b = [...document.querySelectorAll('#examples button')].find((x) => x.textContent === label); if (!b) return false; b.click(); return true; }, STORY);
  check(clicked, `clicked example "${STORY}"`);
  const ready = await waitFor(page, () => { const S = window.__simple.story; return S && S.ready && window.__simple.v5Run.stats.length > 0 && !window.__simple.v5Run.busy; }, 300000);
  const playMs = Date.now() - tc;
  check(!!ready, `story planned and playable in ${(playMs / 1000).toFixed(1)} s`);
  await sleep(4000);
  const st = await page.evaluate(() => {
    const S = window.__simple.story, p = window.__simple.v5Run.stats[0];
    const cv = document.querySelector('#grid .card.story canvas'), d = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data;
    const cols = new Set(); for (let i = 0; i < d.length; i += 64) cols.add((d[i] << 16) | (d[i + 1] << 8) | d[i + 2]);
    return { T: S.T, total: S.total, scenes: S.scenes.length, colors: cols.size, sub: document.querySelector('#grid .subtitle').textContent, panel: document.querySelector('details.parsed summary').textContent, panelHidden: document.querySelector('details.parsed').hidden,
      rep: document.querySelector('details.parsed .rep').innerText.slice(0, 400), tokens: p.tokens, planMs: p.planMs, msPerTok: p.msPerTok, playableMs: p.playableMs, loadMs: p.loadMs, beats: S.report && S.report.totals.beats };
  });
  console.log('story run:', JSON.stringify(st));
  check(st.T > 10 && st.total > st.T - 1, `animation advances (T ${st.T.toFixed(1)} of ${st.total})`);
  check(st.colors > 8, `canvas drawn (${st.colors} colours sampled)`);
  check(!st.panelHidden && st.panel === 'What the model understood' && st.beats > 0, `"What the model understood" shows ${st.beats} beats`);
  T.story.run = { story: STORY, clickToPlayableMs: playMs, planMs: st.planMs, tokens: st.tokens, tokPerS: Math.round(1000 / st.msPerTok), playableMs: st.playableMs, scenes: st.scenes, beats: st.beats, seconds: +(st.total / 12).toFixed(1) };
  await page.screenshot({ path: path.join(out, 'story_playing.png'), fullPage: true });
  check(page.errors.length === 0, `story.html: no console errors (${page.errors.join(' | ')})`);
  await page.close();
}

// ---------------------------------------------------------------------------------------------- 3. simple.html: one prompt
{
  const page = await openPage();
  const url = base + 'pixel-scene/simple.html?n=1';
  await page.evaluateOnNewDocument(() => { try { localStorage.setItem('pixelScenes.samples', '1'); } catch (_) { /* */ } });
  const boot = await bootApp(page, url);
  check(boot != null, `simple.html is crossOriginIsolated after ${boot} ms`);
  const loaded = await waitFor(page, () => window.__simple.loadedMs, 600000);
  check(!!loaded, `simple.html models loaded in ${loaded} ms`);
  const hasLink = await page.evaluate(() => [...document.querySelectorAll('.nav a')].some((a) => /story\.html$/.test(a.getAttribute('href'))));
  check(hasLink, 'simple.html header links to story.html');
  const tg = Date.now();
  await page.evaluate((p) => { document.getElementById('prompt').value = p; document.getElementById('go').click(); }, PROMPT);
  const done = await waitFor(page, () => window.__simple.run.phase === 'done' && { totalMs: Math.round(window.__simple.run.totalMs), plan: window.__simple.run.plannerMsg && window.__simple.run.plannerMsg.ms, shown: window.__simple.scenes.every((s) => s.shown) }, 300000);
  await sleep(1500);
  check(done && done.shown, `prompt "${PROMPT}" -> scene in ${((Date.now() - tg) / 1000).toFixed(1)} s (${JSON.stringify(done)})`);
  T.simple = { bootMs: boot, loadedMs: loaded, prompt: PROMPT, ...(done || {}) };
  await page.screenshot({ path: path.join(out, 'simple_prompt.png') });
  check(page.errors.length === 0, `simple.html: no console errors (${page.errors.join(' | ')})`);
  await page.close();
}

await browser.close();
fs.writeFileSync(path.join(out, 'timings.json'), JSON.stringify(T, null, 1));
console.log(JSON.stringify(T, null, 1));
console.log(`${checks} checks, ${failures} failures`);
process.exit(failures ? 1 : 0);
