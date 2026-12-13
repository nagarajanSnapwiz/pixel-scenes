// Real-page check of simple.html (headless Chrome + puppeteer-core) against the COOP/COEP dev server (default http://localhost:8765).
//   nice node webapp/pixel-scene/verify_simple_browser.mjs [--url http://localhost:8765/pixel-scene/simple.html] [--prompts "a;b"] [--tag simple] [--nomobile 1]
// Covers: loading overlay, empty page after load (no blank cards), N=4 run with live progress (Planning -> Diffusing -> Done) and skeleton
// cards, expand + Escape, edit mode (change a caption -> new sprite diffused -> re-render; drag an object; persistence across Apply; Reset;
// Done), an N=1 run, and a 390x844 touch viewport whose default is N=1. Screens: screens/<tag>2_{progress,n4,expanded,edit,mobile}.png.
// Plus the original per-prompt screenshots screens/<tag>_<n>_<slug>.png and timings. Exit code 1 on any failed check.
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
const here = path.dirname(fileURLToPath(import.meta.url));
const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => (x.startsWith('--') ? [...a, [x.slice(2), arr[i + 1]]] : a), []));
const url = args.url || 'http://localhost:8765/pixel-scene/simple.html', tag = args.tag || 'simple';
const PROMPTS = args.prompts ? args.prompts.split(';') : ['camels walking past sand dunes at dusk with a campfire', 'a knight facing a dragon in front of mountains'];
const require = createRequire(import.meta.url);
const puppeteer = require('puppeteer-core');
const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const browser = await puppeteer.launch({ executablePath: chrome, headless: true, args: ['--window-size=1280,1500'] });
fs.mkdirSync(path.join(here, 'screens'), { recursive: true });
const shotPath = (name) => path.join(here, 'screens', `${tag}2_${name}.png`);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let checks = 0, failures = 0;
const check = (cond, msg) => { checks++; if (!cond) { failures++; console.log('FAIL:', msg); } else console.log('ok:  ', msg); };

async function openPage(context, viewport) {
  const page = await context.newPage();
  await page.setViewport(viewport);
  const errors = [];
  page.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
  page.on('console', (m) => { const t = m.text(); if (m.type() === 'error') errors.push(m.type() + ': ' + t); if (args.verbose) console.log('[console]', m.type(), t.slice(0, 200)); });
  page.on('response', (r) => { if (r.status() >= 400) errors.push('http ' + r.status() + ' ' + r.url().slice(0, 140)); });
  page.on('requestfailed', (r) => errors.push('requestfailed: ' + r.url().slice(0, 120) + ' ' + ((r.failure() || {}).errorText || '')));
  page.errors = errors;
  return page;
}

async function loadModels(page, shotLoading) {
  const t0 = Date.now();
  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });
  let shot = !shotLoading;
  for (;;) {
    const s = await page.evaluate(() => ({ pct: document.getElementById('ovPct').textContent, mb: document.getElementById('ovMb').textContent, hidden: document.getElementById('overlay').classList.contains('hidden'), err: document.getElementById('ovErr').textContent, plan: document.querySelector('#mPlan .st').textContent, diff: document.querySelector('#mDiff .st').textContent }));
    if (!shot && /^(\d+)%$/.test(s.pct) && Number(s.pct.slice(0, -1)) >= 25 && !s.hidden) { await page.screenshot({ path: path.join(here, 'screens', `${tag}_loading.png`) }); shot = true; console.log('overlay shot at', JSON.stringify(s)); }
    if (s.hidden) { console.log(`overlay hidden after ${((Date.now() - t0) / 1000).toFixed(1)}s`); return true; }
    if (s.err) { console.log('LOAD ERROR', JSON.stringify(s)); return false; }
    if (Date.now() - t0 > 300000) { console.log('timeout', JSON.stringify(s)); return false; }
    await sleep(400);
  }
}

// Start a generation and sample the page while it runs: progress texts seen, skeleton-card sanity, a mid-run screenshot.
async function generateAndWatch(page, prompt, { shotName } = {}) {
  await page.evaluate(() => {   // record every distinct progress text (the page may move through phases faster than we poll)
    window.__ptexts = [];
    const el = document.getElementById('ptext');
    const rec = () => { const t = el.textContent; if (t && window.__ptexts[window.__ptexts.length - 1] !== t) window.__ptexts.push(t); };
    new MutationObserver(rec).observe(el, { childList: true, characterData: true, subtree: true });
  });
  await page.evaluate((p) => { document.getElementById('prompt').value = p; document.getElementById('go').click(); }, prompt);
  const seen = { blank: [], midShot: false, skeletonSeen: false, barPcts: [], maxSkelH: 0, progressVisible: false };
  const t0 = Date.now();
  for (;;) {
    const s = await page.evaluate(() => {
      const prog = document.getElementById('progress');
      const cards = [...document.querySelectorAll('#grid .card')].map((c) => {
        const cv = c.querySelector('canvas'), r = c.getBoundingClientRect();
        return { has: c.classList.contains('has-canvas'), canvasShown: getComputedStyle(cv).display !== 'none', canvasH: cv.getBoundingClientRect().height, h: r.height, status: c.querySelector('.status').innerText, live: c.querySelector('.live').textContent.length };
      });
      return { phase: window.__simple.run.phase, visible: !prog.hidden && prog.getBoundingClientRect().height > 0, text: document.getElementById('ptext').textContent, pct: parseFloat(document.getElementById('pbar').style.width) || 0, cards, summaryErr: /error/.test(document.getElementById('summary').textContent) };
    });
    if (s.visible && s.phase !== 'done') seen.progressVisible = true;
    if (s.phase !== 'done') seen.barPcts.push(s.pct);
    for (const c of s.cards) {
      if (!c.has) {   // a card without its first render must be a compact skeleton: no canvas, but progress text
        seen.skeletonSeen = true; seen.maxSkelH = Math.max(seen.maxSkelH, c.h);
        if (c.canvasShown || c.canvasH > 4 || !/Planning|Diffusing/.test(c.status)) seen.blank.push(c);
      }
    }
    const tok = /Planning… (\d+)\//.exec(s.text);
    if (shotName && !seen.midShot && tok && Number(tok[1]) >= 12 && s.cards.length) { await page.screenshot({ path: shotPath(shotName) }); seen.midShot = true; console.log('progress shot at:', s.text); }
    if (s.phase === 'done' || s.summaryErr) break;
    if (Date.now() - t0 > 400000) { console.log('generation timeout'); break; }
    await sleep(120);
  }
  await sleep(1200);   // last rebuild + frames
  seen.texts = await page.evaluate(() => window.__ptexts.slice());
  return seen;
}

const ctx1 = browser.defaultBrowserContext();
const page = await openPage(ctx1, { width: 1280, height: 1500, deviceScaleFactor: 1 });
if (!(await loadModels(page, true))) { await browser.close(); process.exit(1); }
console.log('env:', JSON.stringify(await page.evaluate(() => ({ coi: window.__simple.crossOriginIsolated, threads: window.__simple.THREADS, hc: navigator.hardwareConcurrency, loadedMs: window.__simple.loadedMs, plan: window.__simple.load.plan.info, diff: window.__simple.load.diff.info && { backend: window.__simple.load.diff.info.backend, loadMs: window.__simple.load.diff.info.loadMs } }))));

// ---------------------------------------------------------------------------------------------- 1. after load: just the prompt area
const idle = await page.evaluate(() => ({ cards: document.querySelectorAll('#grid .card').length, gridH: document.getElementById('grid').getBoundingClientRect().height, canvases: [...document.querySelectorAll('canvas')].filter((c) => c.getBoundingClientRect().height > 0).length, progHidden: document.getElementById('progress').hidden, n: window.__simple.sampleCount, seg: [...document.querySelectorAll('#seg button')].map((b) => b.getAttribute('aria-pressed')) }));
check(idle.cards === 0 && idle.gridH === 0 && idle.canvases === 0, `no blank grid/canvas before generation (cards=${idle.cards} gridH=${idle.gridH})`);
check(idle.progHidden, 'progress hidden while idle');
check(idle.n === 4 && idle.seg.join() === 'false,false,false,true', `desktop default is 4 samples (${idle.n})`);

// ---------------------------------------------------------------------------------------------- 2. N=4 run with progress
let n = 0;
const p1 = PROMPTS[0];
const tg = Date.now();
const w4 = await generateAndWatch(page, p1, { shotName: 'progress' });
console.log('progress texts:', JSON.stringify(w4.texts.filter((t, i, a) => i < 6 || i > a.length - 4)), `(${w4.texts.length} distinct)`);
check(w4.progressVisible, 'progress bar visible during generation');
check(w4.texts.some((t) => /^Planning… \d+\/~\d+ tokens/.test(t)), 'live "Planning… k/~N tokens" text');
check(w4.texts.some((t) => /Diffusing sprites \d+\/\d+/.test(t)) || w4.texts.some((t) => /sprites \d+\/\d+/.test(t)), 'sprite diffusion progress shown');
check(/^Done in /.test(w4.texts[w4.texts.length - 1] || ''), 'final text is "Done in ..."');
check(w4.barPcts.every((v, i, a) => i === 0 || v >= a[i - 1]), 'progress bar is monotonic');
check(w4.skeletonSeen, 'skeleton cards were shown while planning');
check(w4.blank.length === 0, `no blank cards before first render (${w4.blank.length} violations; max skeleton height ${Math.round(w4.maxSkelH)}px)`);
check(w4.maxSkelH < 260, 'skeleton cards are compact');
const r4 = await page.evaluate(() => {
  const S = window.__simple;
  return {
    phase: S.run.phase, totalMs: Math.round(S.run.totalMs || 0), planner: S.run.plannerMsg, requested: S.run.requested, newly: S.run.newlyDiffused, reused: S.run.reused, prefetchOnly: S.run.prefetchOnly, summary: document.getElementById('summary').innerText,
    cls: document.getElementById('grid').className, shown: [...document.querySelectorAll('#grid .card')].map((c) => c.classList.contains('has-canvas')),
    cols: getComputedStyle(document.getElementById('grid')).gridTemplateColumns.split(' ').length,
    scenes: S.scenes.map((s) => ({ planMs: s.planMs, spritesMs: s.spritesMs, need: [...s.need], refs: s.refs, objs: s.sortedObjects.length, bands: s.resolvedBands.map((b) => b.id), meta: s.meta, status: s.statusEl.innerText.replace(/\n/g, ' | '), text: s.repaired, notes: s.notes.filter((x) => x.level === 'warn').map((x) => x.text) }))
  };
});
check(r4.phase === 'done' && r4.scenes.length === 4 && r4.shown.every(Boolean), 'N=4: four rendered cards');
check(r4.cls.includes('n4') && r4.cols === 2, 'N=4 lays out as 2 columns');
for (const d of await page.$$('details')) await d.evaluate((e) => { e.open = true; });
await page.screenshot({ path: shotPath('n4'), fullPage: true });
await page.screenshot({ path: path.join(here, 'screens', `${tag}_1_${p1.toLowerCase().replace(/[^a-z0-9]+/g, '_').slice(0, 30)}.png`), fullPage: true });
for (const d of await page.$$('details')) await d.evaluate((e) => { e.open = false; });
console.log(`\n=== "${p1}"  wall ${((Date.now() - tg) / 1000).toFixed(1)}s  phase=${r4.phase}  total=${r4.totalMs}ms`);
console.log('planner:', JSON.stringify(r4.planner));
console.log(`sprites requested=${r4.requested} newly diffused=${r4.newly} reused=${r4.reused} prefetch-unused=${r4.prefetchOnly}`);
console.log(r4.summary.replace(/\n/g, '\n  '));
r4.scenes.forEach((s, i) => console.log(`-- scene ${i + 1}: ${s.status}  objs=${s.objs} bands=${s.bands} ${s.meta.time}/${s.meta.weather} refs=${s.refs}\n${s.text.split('\n').map((l) => '     ' + l).join('\n')}${s.notes.length ? '\n     WARN: ' + s.notes.join('; ') : ''}`));
console.log('distinct plan texts:', new Set(r4.scenes.map((s) => s.text)).size, '/ 4');

// ---------------------------------------------------------------------------------------------- 3. expand + close
const card2 = (await page.$$('#grid .card'))[1];
const tickBefore = await page.evaluate(() => ({ tick: window.__simple.clock.tick, last: window.__simple.scenes[1].lastTick }));
await (await card2.$('.bExp')).click();
await sleep(1500);
const ex = await page.evaluate(() => {
  const cards = [...document.querySelectorAll('#grid .card')];
  const c = cards[1].getBoundingClientRect(), cv = cards[1].querySelector('canvas').getBoundingClientRect();
  return { gridCls: document.getElementById('grid').className, others: cards.filter((x, i) => i !== 1).every((x) => getComputedStyle(x).display === 'none'), cardW: c.width, canvasW: cv.width, btn: cards[1].querySelector('.bExp').textContent, tick: window.__simple.clock.tick, last: window.__simple.scenes[1].lastTick };
});
check(/has-exp/.test(ex.gridCls) && ex.others, 'expand: one card takes over the grid');
check(ex.canvasW > 450, `expanded canvas is large (${Math.round(ex.canvasW)}px)`);
check(ex.btn === 'Close' && ex.last > tickBefore.last && ex.tick > tickBefore.tick, `expand: animation keeps running (scene tick ${tickBefore.last} -> ${ex.last})`);
await page.screenshot({ path: shotPath('expanded') });
await page.keyboard.press('Escape');
await sleep(200);
const cl = await page.evaluate(() => ({ cls: document.getElementById('grid').className, shown: [...document.querySelectorAll('#grid .card')].filter((c) => getComputedStyle(c).display !== 'none').length }));
check(!/has-exp/.test(cl.cls) && cl.shown === 4, 'Escape closes the expanded card');
await (await card2.$('.bExp')).click(); await sleep(300);
await (await card2.$('.bExp')).click(); await sleep(200);   // Close button
check(await page.evaluate(() => !document.getElementById('grid').classList.contains('has-exp')), 'Close button closes the expanded card');

// ---------------------------------------------------------------------------------------------- 4. edit mode on sample 1
const card1 = (await page.$$('#grid .card'))[0];
const before = await page.evaluate(() => { const S = window.__simple; return { raws: S.scenes.map((s) => s.raw), objs: S.scenes[0].spec.objects.map((o) => ({ id: o.id, prompt: o.prompt, isChild: !!o.parent })), spriteN: S.sprites.size, keys: [...S.sprites.keys()] }; });
await (await card1.$('.bEdit')).click();
await sleep(400);
const ed0 = await page.evaluate(() => { const c = document.querySelector('#grid .card'); const ta = c.querySelector('textarea'); return { editing: c.classList.contains('editing'), expanded: c.classList.contains('expanded'), ta: ta.value, vis: ta.getBoundingClientRect().height > 40, touch: getComputedStyle(c.querySelector('canvas')).touchAction }; });
check(ed0.editing && ed0.expanded && ed0.vis && ed0.ta.trim().length > 20, 'Edit opens the expanded card with the scene-graph textarea');
check(ed0.touch === 'none', 'canvas has touch-action: none while editing');
// change the first object's caption to a word nobody has diffused yet
const used = new Set(before.keys);
const cand = ['lighthouse', 'windmill', 'rocket', 'robot', 'penguin', 'fountain', 'anchor'].find((w) => !used.has(w)) || 'lighthouse';
const m = /^(\s*obj\s+[^:\n]+:\s*)([^\[~\n]+?)(\s*(?:\[|~|$))/m.exec(ed0.ta);
check(!!m, 'found an obj line to edit: ' + (m && m[0].trim()));
const newText = ed0.ta.replace(m[0], m[1] + cand + m[3]);
await page.evaluate((t) => { const ta = document.querySelector('#grid .card textarea'); ta.value = t; ta.dispatchEvent(new Event('input', { bubbles: true })); }, newText);
await page.focus('#grid .card textarea');
await page.keyboard.down('Control'); await page.keyboard.press('Enter'); await page.keyboard.up('Control');   // Ctrl+Enter applies
await page.waitForFunction((w) => { const S = window.__simple, s = S.scenes[0]; return s.spec && s.spec.objects.some((o) => o.prompt === w) && S.sprites.has(w) && [...s.need].every((k) => S.sprites.has(k)); }, { timeout: 120000, polling: 200 }, cand).catch(() => {});
await sleep(1000);
const ed1 = await page.evaluate((w) => {
  const S = window.__simple, s = S.scenes[0];
  return { hasObj: s.spec.objects.some((o) => o.prompt === w), hasSprite: S.sprites.has(w), pending: [...s.need].filter((k) => !S.sprites.has(k)), laid: s.sortedObjects.some((o) => o.prompt === w), others: S.scenes.slice(1).map((x) => x.raw), msgs: s.msgEl.innerText, title: s.h2.textContent };
}, cand);
check(ed1.hasObj && ed1.laid, `Apply: scene recompiled with new caption "${cand}"`);
check(ed1.hasSprite && ed1.pending.length === 0, 'Apply: new caption diffused once and re-rendered');
check(JSON.stringify(ed1.others) === JSON.stringify(before.raws.slice(1)), 'edit left the other samples untouched');
check(/edited/.test(ed1.title), 'card title marks the sample as edited');
// parse error feedback
await page.evaluate(() => { const ta = document.querySelector('#grid .card textarea'); ta.value += '\nthis line is garbage ###\nobj zz: '; ta.dispatchEvent(new Event('input', { bubbles: true })); });
await (await card1.$('.bApply')).click(); await sleep(500);
const msgs = await page.evaluate(() => document.querySelector('#grid .card .msgs').innerText);
check(msgs.trim().length > 0, 'bad lines produce inline notes: ' + JSON.stringify(msgs.slice(0, 120)));
// restore the good text
await page.evaluate((t) => { const ta = document.querySelector('#grid .card textarea'); ta.value = t; ta.dispatchEvent(new Event('input', { bubbles: true })); }, newText);
await (await card1.$('.bApply')).click(); await sleep(500);
await page.screenshot({ path: shotPath('edit') });

// drag a root object by real pointer events
const pickRoot = () => page.evaluate(() => {
  const s = window.__simple.scenes[0], cv = s.canvas, r = cv.getBoundingClientRect();
  // the largest root that is fully in view under the (held) edit camera: a pan may have stopped anywhere when Edit was pressed
  const inView = (o) => { const x = o.xBox - Math.round((s.camX || 0) * (o.parallax || 0)); return x >= 0 && x + o.trimW <= 192; };
  const roots = s.sortedObjects.filter((o) => !o.isChild && o.trimW > 4).sort((a, b) => b.trimW * b.trimH - a.trimW * a.trimH);
  const it = roots.find(inView) || roots[0];
  const kids = s.sortedObjects.filter((o) => o.isChild && o.parent && o.parent.id === it.id).map((o) => ({ id: o.id, xBox: o.xBox, yBox: o.yBox }));
  const k = r.width / 192;
  const shift = Math.round((s.camX || 0) * (it.parallax || 0));   // drawn position under the camera (held still while editing)
  return { id: it.id, xBox: it.xBox, yBox: it.yBox, kids, sx: r.left + (it.xBox - shift + it.trimW / 2) * k, sy: r.top + (it.yBox + it.trimH * 0.6) * k, k };
});
const pick = await pickRoot();
await page.mouse.move(pick.sx, pick.sy);
await page.mouse.down();
const dx = Math.round(pick.k * 18), dy = Math.round(pick.k * 6);
await page.mouse.move(pick.sx + dx / 2, pick.sy + dy / 2, { steps: 4 });
await page.mouse.move(pick.sx + dx, pick.sy + dy, { steps: 4 });
await page.mouse.up();
await sleep(400);
const dr = await page.evaluate((id) => { const s = window.__simple.scenes[0], it = s.sortedObjects.find((o) => o.id === id); return { xBox: it.xBox, yBox: it.yBox, ov: [...s.overrides.entries()].map(([k, v]) => [k, v.f]), kids: s.sortedObjects.filter((o) => o.isChild && o.parent && o.parent.id === id).map((o) => ({ id: o.id, xBox: o.xBox, yBox: o.yBox })) }; }, pick.id);
console.log('drag:', JSON.stringify({ from: [pick.xBox, pick.yBox], to: [dr.xBox, dr.yBox], ov: dr.ov }));
check(dr.xBox !== pick.xBox || dr.yBox !== pick.yBox, `drag moved "${pick.id}" (${pick.xBox},${pick.yBox}) -> (${dr.xBox},${dr.yBox})`);
check(dr.ov.length === 1 && dr.ov[0][0] === pick.id, 'drag is remembered by object id');
if (pick.kids.length) check(dr.kids.every((k, i) => k.xBox !== pick.kids[i].xBox || k.yBox !== pick.kids[i].yBox), 'children moved with their parent');
// persistence across a re-apply of the same text, then loss on Reset
await (await card1.$('.bApply')).click(); await sleep(600);
const dr2 = await page.evaluate((id) => { const s = window.__simple.scenes[0], it = s.sortedObjects.find((o) => o.id === id); return { xBox: it.xBox, yBox: it.yBox }; }, pick.id);
check(dr2.xBox === dr.xBox && dr2.yBox === dr.yBox, 'moves persist across re-render (Apply of same text)');
await page.screenshot({ path: shotPath('edit_dragged') });
await (await card1.$('.bReset')).click(); await sleep(1500);
const rs = await page.evaluate(() => { const s = window.__simple.scenes[0]; return { raw: s.raw === s.genRaw, ov: s.overrides.size, ta: s.taEl.value === (s.repaired || s.raw), title: s.h2.textContent }; });
check(rs.raw && rs.ov === 0 && rs.ta && !/edited/.test(rs.title), 'Reset returns to the generated plan');
// make one more edit + drag, then Done keeps it
const pick2 = await pickRoot();   // Reset may bring back other objects (the edit changed a caption / count)
await page.mouse.move(pick2.sx, pick2.sy); await page.mouse.down(); await page.mouse.move(pick2.sx - dx, pick2.sy, { steps: 4 }); await page.mouse.up(); await sleep(300);
await (await card1.$('.bDone')).click(); await sleep(400);
const dn = await page.evaluate(() => { const s = window.__simple.scenes[0]; return { closed: !document.getElementById('grid').classList.contains('has-exp') && !s.card.classList.contains('editing'), ov: s.overrides.size, title: s.h2.textContent, ticking: s.lastTick }; });
check(dn.closed && dn.ov === 1 && /edited/.test(dn.title), 'Done closes edit mode and keeps the edit');
await page.screenshot({ path: shotPath('after_done') });

// ---------------------------------------------------------------------------------------------- 5. N=1 run
await page.click('#seg button[data-n="1"]');
check(await page.evaluate(() => { try { return localStorage.getItem('pixelScenes.samples') === '1'; } catch (_) { return false; } }), 'choice remembered in localStorage');
const p2 = PROMPTS[1] || PROMPTS[0];
const tg2 = Date.now();
const w1 = await generateAndWatch(page, p2, {});
const r1 = await page.evaluate(() => { const S = window.__simple; const c = [...document.querySelectorAll('#grid .card')]; return { phase: S.run.phase, n: c.length, cls: document.getElementById('grid').className, w: c[0].getBoundingClientRect().width, planner: S.run.plannerMsg, scene: { objs: S.scenes[0].sortedObjects.length, text: S.scenes[0].repaired } }; });
check(r1.phase === 'done' && r1.n === 1 && r1.cls.includes('n1') && r1.scene.objs > 0, `N=1: single rendered card (${Math.round(r1.w)}px wide)`);
check(r1.planner && r1.planner.nTokens.length === 1, 'N=1: planner batch size is 1 (greedy only)');
check(w1.blank.length === 0, 'N=1: no blank cards while planning');
await page.screenshot({ path: shotPath('n1'), fullPage: true });
console.log(`\n=== "${p2}" N=1 wall ${((Date.now() - tg2) / 1000).toFixed(1)}s\n${r1.scene.text}`);
const pageErrors = page.errors.slice();

// ---------------------------------------------------------------------------------------------- 6. mobile (fresh context -> no saved choice -> default 1)
if (!args.nomobile) {
  const ctx2 = await browser.createBrowserContext();
  const mp = await openPage(ctx2, { width: 390, height: 844, deviceScaleFactor: 2, isMobile: true, hasTouch: true });
  if (await loadModels(mp, false)) {
    const mi = await mp.evaluate(() => ({ n: window.__simple.sampleCount, coarse: matchMedia('(pointer: coarse)').matches, cards: document.querySelectorAll('#grid .card').length }));
    check(mi.n === 1 && mi.cards === 0, `mobile default is 1 sample, empty grid (coarse=${mi.coarse})`);
    const wm = await generateAndWatch(mp, PROMPTS[0], {});
    const mr = await mp.evaluate(() => { const c = document.querySelector('#grid .card'); return { phase: window.__simple.run.phase, cards: document.querySelectorAll('#grid .card').length, w: c.getBoundingClientRect().width, scrollW: document.scrollingElement.scrollWidth, innerW: innerWidth, cols: getComputedStyle(document.getElementById('grid')).gridTemplateColumns.split(' ').length }; });
    check(mr.phase === 'done' && mr.cards === 1 && mr.scrollW <= mr.innerW + 1, `mobile: 1 card, no horizontal scroll (scrollW ${mr.scrollW} / ${mr.innerW})`);
    check(wm.blank.length === 0, 'mobile: no blank cards while planning');
    await mp.screenshot({ path: shotPath('mobile'), fullPage: true });
    // edit on touch: open edit, check layout fits
    await (await mp.$('#grid .card .bEdit')).tap(); await sleep(500);
    const me = await mp.evaluate(() => ({ scrollW: document.scrollingElement.scrollWidth, innerW: innerWidth, touch: getComputedStyle(document.querySelector('#grid .card canvas')).touchAction }));
    check(me.scrollW <= me.innerW + 1 && me.touch === 'none', 'mobile edit mode fits the viewport, touch-action none');
    await mp.screenshot({ path: shotPath('mobile_edit') });
  }
  pageErrors.push(...mp.errors);
  await ctx2.close();
}
const ignorable = (e) => /favicon/.test(e);
const errs = pageErrors.filter((e) => !ignorable(e));
console.log('\nconsole/page errors:', errs.length ? JSON.stringify(errs) : 'none');
check(errs.length === 0, 'no console/page errors');
console.log(`\n${checks} checks, ${failures} failures`);
await browser.close();
process.exit(failures ? 1 : 0);
