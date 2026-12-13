// Checks for (1) flame sway inside ~flicker and (2) Scale2x/3x sprite enlargement in buildBitmap.
import { planMotion, applyField, buildBitmap, upscalePixelArt, flameMask, patrolRange, TICKS } from './scene_anim.js';
let n = 0, fails = 0;
const ok = (c, msg) => { n++; if (!c) { fails++; console.log('FAIL', msg); } };
// synthetic campfire: dark-brown logs in rows 12..15, orange/yellow flame rows 2..11 (a triangle)
const W = 16, H = 16, data = new Uint8ClampedArray(W * H * 4);
const set = (x, y, r, g, b) => { const i = (y * W + x) * 4; data[i] = r; data[i + 1] = g; data[i + 2] = b; data[i + 3] = 255; };
for (let y = 12; y < 16; y++) for (let x = 2; x < 14; x++) set(x, y, 90, 50, 20);
for (let y = 2; y < 12; y++) { const half = Math.floor((y - 1) / 2); for (let x = 8 - half; x < 8 + half; x++) set(x, y, 250, y < 7 ? 200 : 110, 40); }
const bmp = { w: W, h: H, data };
const fm = flameMask(bmp);
ok(fm && fm.top === 3 && fm.bottom === 11, `flame mask spans the flame rows (${fm && fm.top}..${fm && fm.bottom})`);
let tipMoves = 0, logsMoved = false, baseMoved = false;
for (let k = 0; k < TICKS; k++) {
  const p = planMotion('flicker', bmp, k, { seed: 5 });
  ok(p.disp, `tick ${k}: flicker has a displacement field`);
  for (let x = 0; x < W; x++) { for (let y = 12; y < 16; y++) if (p.disp(x, y)[0] !== 0) logsMoved = true; if (data[(11 * W + x) * 4 + 3] && p.disp(x, 11)[0] !== 0) baseMoved = true; }
  if (p.disp(8, 3)[0] !== 0) tipMoves++;
  const out = applyField(bmp, p.disp, p.padX);
  ok(out.w === W + 2 * p.padX && out.h === H, `tick ${k}: padded size`);
}
ok(!logsMoved, 'logs never move'); ok(!baseMoved, 'flame base row stays rigid'); ok(tipMoves >= 4, `flame tip moves on ${tipMoves}/12 ticks`);
// a lamp with only white light (no warm pixels) gets no sway
const lamp = new Uint8ClampedArray(W * H * 4); for (let y = 0; y < 16; y++) for (let x = 6; x < 10; x++) { const i = (y * W + x) * 4; lamp[i] = lamp[i + 1] = lamp[i + 2] = y < 4 ? 250 : 80; lamp[i + 3] = 255; }
ok(!planMotion('flicker', { w: W, h: H, data: lamp }, 3, { seed: 1 }).disp, 'white lamp: no flame sway');
// Scale2x / 3x: exact sizes, palette preserved, hard pixels (no new colours), diagonal smoothed
const diag = { w: 4, h: 4, rgba: new Uint8ClampedArray(64) };
for (let i = 0; i < 4; i++) for (let j = 0; j <= i; j++) { const q = (i * 4 + j) * 4; diag.rgba[q] = 200; diag.rgba[q + 3] = 255; }
for (const f of [2, 3, 4, 6]) {
  const up = upscalePixelArt(diag, f);
  ok(up.w === 4 * f && up.h === 4 * f, `x${f}: size ${up.w}x${up.h}`);
  let foreign = 0; for (let i = 0; i < up.rgba.length; i += 4) if (up.rgba[i + 3] && up.rgba[i] !== 200) foreign++;
  ok(foreign === 0, `x${f}: no new colours`);
}
const up2 = upscalePixelArt(diag, 2), nn = (x, y) => diag.rgba[((y >> 1) * 4 + (x >> 1)) * 4 + 3];
let diff = 0; for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) if (!!up2.rgba[(y * 8 + x) * 4 + 3] !== !!nn(x, y)) diff++;
ok(diff > 0, `x2 rounds the staircase (${diff} pixels differ from plain nearest-neighbour)`);
// buildBitmap at an exact integer factor returns exactly the EPX image; reductions still work
const sprite = { rgba: new Uint8ClampedArray(16 * 16 * 4), trimX: 0, trimY: 0, trimW: 16, trimH: 16 };
sprite.rgba.set(data);
const b3 = buildBitmap(sprite, 48, 48), e3 = upscalePixelArt({ w: 16, h: 16, rgba: data }, 3);
let same = true; for (let i = 0; i < b3.data.length; i++) if (b3.data[i] !== (e3.rgba[i & ~3 | 3] ? e3.rgba[i] : 0) && !(i % 4 === 3 && e3.rgba[i] && b3.data[i] === 255)) { same = false; break; }
ok(same, 'buildBitmap x3 == Scale3x');
const b05 = buildBitmap(sprite, 8, 8); ok(b05.w === 8 && b05.h === 8, 'reduction still works');
// a walker on a rounded host (a boulder: a dome 16 wide whose top rises 6 rows toward the middle) patrols only where the top reaches
// its feet, not the whole box (it used to walk out over the slopes and hang in the air)
{
  const rgba = new Uint8ClampedArray(16 * 16 * 4);
  for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) if (y >= Math.min(6, Math.max(0, Math.round(Math.abs(x - 7.5)) - 2))) { const i = (y * 16 + x) * 4; rgba[i] = 120; rgba[i + 3] = 255; }
  const host = { id: 'rock', sprite: { rgba, trimX: 0, trimY: 0, trimW: 16, trimH: 16 }, xBox: 100, yBox: 50, trimW: 48, trimH: 48 };
  const man = { id: 'man', isChild: true, parent: host, rel: 'on', xBox: 117, yBox: 36, trimW: 14, trimH: 16, raw: { anim: 'patrol' } };   // feet on the crest row (51)
  const r = patrolRange(man, [host, man]);
  ok(r.lo < 0 && r.hi > 0 && r.lo > -17 && r.hi < 17, `child patrol stays on the host's crest (${r.lo}..${r.hi}, box allows -17..17)`);
  const flat = { id: 'slab', xBox: 100, yBox: 50, trimW: 48, trimH: 48, sprite: { rgba: new Uint8ClampedArray(16 * 16 * 4).fill(255), trimX: 0, trimY: 0, trimW: 16, trimH: 16 } };
  const r2 = patrolRange({ ...man, parent: flat }, [flat]);
  ok(r2.lo === -17 && r2.hi === 17, `a flat-topped host keeps the whole box (${r2.lo}..${r2.hi})`);
}
console.log(`${n} checks, ${fails} failures`); process.exit(fails ? 1 : 0);
