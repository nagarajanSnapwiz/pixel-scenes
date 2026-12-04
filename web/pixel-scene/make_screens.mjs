// Renders pilot scenes in the real page (index.html) with headless Chrome and saves screenshots to ./screens.
// usage: node webapp/pixel-scene/make_screens.mjs [--v4 | --no-v4]   (needs puppeteer-core + Chrome; see webapp/build/node_modules)
//   --v4 renders only the scene-graph v4 scenes (screens/v4_*.png: before = v3 text / legacy horizon / static, after = v4 / shape horizon / animated
//   frame, plus frame strips v4_*_strip.png); --no-v4 skips them. Sprites are the page's built-in ones unless the m-p1 model is loaded.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const webroot = path.resolve(here, '..');
const require = createRequire(import.meta.url);
let puppeteer;
try { puppeteer = require('puppeteer-core'); } catch { console.log('SKIP: puppeteer-core not available'); process.exit(0); }
const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
if (!fs.existsSync(chrome)) { console.log('SKIP: Chrome not found at ' + chrome); process.exit(0); }

const IDS = ['pickapic-00013', 'pickapic-00030', 'pickapic-00017', 'pickapic-00029', 'pickapic-00034', 'localized_narratives-00001', 'coco-00018', 'pickapic-00022'];
const rows = fs.readFileSync(path.resolve(here, '../../data/scene_graph/pilot/labels.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l));
// v3 hierarchy scenes (size classes in brackets): scale coupling, host inflation, 0.5x micro-sprites, nesting
const EXTRA = [
  { id: 'v3-cat-far-boat', input: 'a cat on a far sailboat behind a near house', output: 'setting: beach | time: day | weather: clear\nlayer sky: blue sky\nlayer water: ocean\nlayer ground: sand\nobj boat: white sailboat [medium]\nobj house: wooden house [large]\nobj cat: orange cat [tiny]\nrel boat on water\nrel boat behind house\nrel house on ground\nrel cat on boat' },
  { id: 'v3-two-cats-sofa', input: 'two cats on a red sofa', output: 'setting: living room | time: day | weather: clear\nlayer wall: wall\nlayer floor: wooden floor\nobj sofa: red sofa [medium]\nobj cats: orange cat x2 [tiny]\nrel cats on sofa' },
  { id: 'v3-cup-table-ship', input: 'a cup on a table on a ship', output: 'setting: harbor | time: day | weather: clear\nlayer sky: blue sky\nlayer water: ocean\nobj ship: side-view wooden ship [large]\nobj table: wooden table [medium]\nobj cup: red cup [tiny]\nrel ship on water\nrel table on ship\nrel cup on table' },
];
// ---- scene-graph v4 scenes. `before` = the same scene as a v3 text (no ~anim / ~shape / faces: legacy horizon, static); `after` = v4.
const V4 = [
  { id: 'desert', tick: 5, strip: true, text: 'setting: desert | time: dusk | weather: clear\nlayer sky: orange sky\nlayer far: golden sand dune ~rolling\nlayer ground: golden sand\nobj fire: campfire [small] ~flicker\nobj chest: wooden treasure chest [small] ~none\nobj camel: camel [medium] ~patrol\nrel fire next_to chest' },
  { id: 'city_night', tick: 4, text: 'setting: city | time: night | weather: clear\nlayer sky: dark sky\nlayer far: city building ~blocky\nlayer ground: road\nobj lamp: street lamp [medium] ~flicker\nobj car: red car [medium] ~none\nobj knight: side-view knight with sword [small] ~breathe\nrel lamp near car' },
  { id: 'mountain_lake', tick: 4, strip: true, text: 'setting: lake | time: day | weather: clear\nlayer sky: blue sky\nlayer far: snowy mountain ~jagged\nlayer water: lake\nlayer ground: grass\nobj boat: white sailboat [medium] ~bob\nobj cat: orange cat [tiny] ~breathe\nobj tree: pine tree [medium] ~sway\nrel boat on water\nrel cat on boat\nrel tree on ground' },
  { id: 'forest_lantern', tick: 3, text: 'setting: forest | time: dusk | weather: clear\nlayer sky: orange sky\nlayer far: dark green pine ~spiky\nlayer ground: grass\nobj tree: pine tree [large] ~sway\nobj lantern: lantern [tiny] ~flicker\nobj mage: front-view mage [small] ~breathe\nrel lantern hang tree\nrel mage near tree' },
  { id: 'knight_faces_dragon', tick: 4, text: 'setting: none | time: day | weather: clear\nlayer sky: sky\nlayer far: hill ~rolling\nlayer ground: grass\nobj knight: side-view knight with sword [small] ~breathe\nobj dragon: red dragon [large] ~breathe\nrel knight faces dragon' },
  { id: 'castle_distance', tick: 4, text: 'setting: none | time: day | weather: clear\nlayer sky: sky\nlayer far: mountain ~jagged\nlayer ground: grass\nobj castle: castle [huge] ~none\nobj knight: side-view knight with sword [small] ~breathe\nobj tree: pine tree [medium] ~sway\nrel castle on far\nrel knight near tree' },
  { id: 'landscape_dunes', tick: 4, text: 'setting: desert | time: dusk | weather: clear\nlayer sky: orange sky\nlayer far: golden sand dune ~rolling\nlayer ground: golden sand' },
];
const toV3 = (t) => t.split('\n').filter((l) => !/^rel \S+ faces /.test(l)).map((l) => l.replace(/\s+~[a-z]+\s*$/, '')).join('\n');
const ARGS = process.argv.slice(2);
const types = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.mjs': 'text/javascript' };
const server = http.createServer((req, res) => {
  const f = path.join(webroot, decodeURIComponent(new URL(req.url, 'http://x').pathname));
  if (!f.startsWith(webroot) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) { res.writeHead(404); return res.end('nope'); }
  res.writeHead(200, { 'content-type': types[path.extname(f)] || 'application/octet-stream' });
  fs.createReadStream(f).pipe(res);
}).listen(0);
await new Promise((r) => server.on('listening', r));
const port = server.address().port;

const browser = await puppeteer.launch({ executablePath: chrome, headless: true, args: ['--window-size=1400,1900'] });
const page = await browser.newPage();
await page.setViewport({ width: 1400, height: 1900, deviceScaleFactor: 1 });
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('console', (m) => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) errors.push(m.text()); });
await page.goto(`http://localhost:${port}/pixel-scene/index.html`, { waitUntil: 'networkidle2', timeout: 60000 });
await page.waitForFunction(() => window.__scene && window.__scene.state.sortedObjects.length > 0, { timeout: 30000 });
console.log('planner pill:', await page.$eval('#llmModelPill', (e) => e.textContent));

fs.mkdirSync(path.join(here, 'screens'), { recursive: true });
const report = [];
let n = 0;
const ALL = ARGS.includes('--v4') ? [] : [...IDS.map((id) => ({ id, ...rows.find((r) => r.id === 'train-' + id) })), ...EXTRA];
for (const row of ALL) {
  const id = row.id;
  n++;
  const info = await page.evaluate(async (text, prompt) => {
    const S = window.__scene;
    document.getElementById('scenePromptInput').value = prompt;
    S.graphEditor.value = text;
    S.state.seed = 1;
    const res = await S.compileFromGraph();
    await new Promise((r) => setTimeout(r, 600));
    const items = S.state.sortedObjects;
    const roots = items.filter((i) => !i.isChild);
    const outside = items.filter((i) => i.xBox < -1 || i.yBox < -1 || i.xBox + i.trimW > 193 || i.yBox + i.trimH > 129).map((i) => i.id);
    let overlaps = 0;
    for (let a = 0; a < roots.length; a++) for (let b = a + 1; b < roots.length; b++) {
      const A = roots[a], B = roots[b];
      const ox = Math.min(A.xBox + A.trimW, B.xBox + B.trimW) - Math.max(A.xBox, B.xBox);
      const oy = Math.min(A.yBox + A.trimH, B.yBox + B.trimH) - Math.max(A.yBox, B.yBox);
      if (ox > 0 && oy > 0 && (ox * oy) / Math.min(A.trimW * A.trimH, B.trimW * B.trimH) > 0.3) overlaps++;
    }
    const scales = items.filter((i) => i.isChild || i.scaleRule !== 'Perspective').map((i) => `${i.id}:${i.scale}x ${i.scaleRule}`);
    return { sprites: items.length, outside, overlaps, scales, notes: res.notes.filter((n) => n.level === 'warn').map((n) => n.text), unsat: res.relations.filter((r) => r.status !== 'satisfied').length };
  }, row.output, row.input);
  const file = path.join(here, 'screens', `${String(n).padStart(2, '0')}_${id}.png`);
  await page.screenshot({ path: file, fullPage: false });
  const box = await (await page.$('#canvasContainer')).boundingBox();
  await page.screenshot({ path: file.replace('.png', '_canvas.png'), clip: box });
  report.push({ id, input: row.input.slice(0, 90), file: path.relative(webroot, file), ...info });
  console.log(n, id, JSON.stringify(info));
}
if (!ARGS.includes('--no-v4')) {
  const hideGuides = () => page.evaluate(() => { window.__scene.state.settings.showGuides = false; });
  const shoot = async (file) => { const el = await page.$('#canvasContainer'); await el.screenshot({ path: file }); };
  const v4report = [];
  for (const sc of V4) {
    const base = path.join(here, 'screens', `v4_${sc.id}`);
    const run = (text, spec, tick) => page.evaluate(async (text, spec, tick) => {
      const S = window.__scene;
      S.planner.config = { ...(S.planner.config || {}), spec };
      S.graphEditor.value = text; S.state.seed = 1; S.state.settings.showGuides = false;
      const res = await S.compileFromGraph();
      await new Promise((r) => setTimeout(r, 300));
      S.renderAt(tick);
      await new Promise((r) => setTimeout(r, 120));
      const items = S.state.sortedObjects;
      return { warns: res.notes.filter((n) => n.level === 'warn').map((n) => n.text), objs: items.map((i) => `${i.id}@${i.xBox},${i.yBox} ${i.trimW}x${i.trimH}${i.scale ? ' s' + i.scale : ''}`), anims: res.spec.objects.map((o) => `${o.id}:${o.anim}`).join(' ') };
    }, text, spec, tick);
    await run(toV3(sc.text), '', 0); await hideGuides(); await shoot(base + '_before.png');
    const info = await run(sc.text, 'v4', sc.tick); await hideGuides(); await shoot(base + '_after.png');
    if (sc.strip) {   // 6 frames of the 12-tick cycle, tiled 3x2
      const frames = [];
      for (const k of [0, 2, 4, 6, 8, 10]) { await page.evaluate((k) => window.__scene.renderAt(k), k); await new Promise((r) => setTimeout(r, 60)); frames.push((await (await page.$('#sceneCanvas')).screenshot({ encoding: 'base64' }))); }
      const png = await page.evaluate(async (frames) => {
        const imgs = await Promise.all(frames.map((b) => new Promise((res) => { const i = new Image(); i.onload = () => res(i); i.src = 'data:image/png;base64,' + b; })));
        const w = imgs[0].width, h = imgs[0].height, c = document.createElement('canvas');
        c.width = w * 3 + 8; c.height = h * 2 + 4; const g = c.getContext('2d'); g.fillStyle = '#0f172a'; g.fillRect(0, 0, c.width, c.height);
        imgs.forEach((im, n) => g.drawImage(im, (n % 3) * (w + 4), Math.floor(n / 3) * (h + 4)));
        return c.toDataURL('image/png').split(',')[1];
      }, frames);
      fs.writeFileSync(base + '_strip.png', Buffer.from(png, 'base64'));
    }
    v4report.push({ id: sc.id, ...info });
    console.log('v4', sc.id, JSON.stringify(info));
  }
  fs.writeFileSync(path.join(here, 'screens', 'report_v4.json'), JSON.stringify({ errors, v4report }, null, 1));
}
if (!ARGS.includes('--v4')) fs.writeFileSync(path.join(here, 'screens', 'report.json'), JSON.stringify({ errors, report }, null, 1));
console.log('page errors:', errors.length ? errors : 'none');
await browser.close();
server.close();
