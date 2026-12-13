// Unit checks for scene_aesthetics.js (colour grading step 1).
import { gradeLayerColors, harmonizeBands, separateFigureGround, lightness, deltaE, hexToRgb, rgbToHex, rgbToOklab, oklabToRgb, SEP_MIN } from './scene_aesthetics.js';
let n = 0, fails = 0;
const ok = (c, msg) => { n++; if (!c) { fails++; console.log('FAIL', msg); } };
const hue = (hex) => { const [, a, b] = rgbToOklab(hexToRgb(hex)); return (Math.atan2(b, a) * 180) / Math.PI; };
const chroma = (hex) => { const [, a, b] = rgbToOklab(hexToRgb(hex)); return Math.hypot(a, b); };
// round trip
for (const h of ['#000000', '#ffffff', '#7bb661', '#19679c', '#ff8040']) ok(deltaE(h, rgbToHex(oklabToRgb(rgbToOklab(hexToRgb(h))))) < 0.01, `oklab round trip ${h}`);
const skyPrior = ['#4fa8ff', '#c7f2ff'], groundPrior = ['#7bb661', '#5a9443'];
// grey cloud hint must not wash out a sky
const sky = gradeLayerColors(skyPrior, ['#e8e8e8', '#b0b0b0'], 'sky', { declared: true });
const skyByL = skyPrior.slice().sort((a, b) => lightness(a) - lightness(b));
ok(sky.slice().sort((a, b) => lightness(a) - lightness(b)).every((c, i) => chroma(c) >= 0.8 * chroma(skyByL[i])), `grey hint keeps the sky's saturation (${sky})`);
// grey hint on a DECLARED ground (snow / asphalt) is accepted
const snow = gradeLayerColors(groundPrior, ['#f4f6f8', '#c9d0d8'], 'ground', { declared: true });
ok(snow.every((c) => chroma(c) < 0.05) && lightness(snow[0]) > 0.75, `declared grey ground stays grey and light (${snow})`);
// declared tan hint ("wet sand") wins over the green prior; colour 0 stays the hint's main colour
const sand = gradeLayerColors(groundPrior, ['#e8c890', '#b08850'], 'ground', { declared: true });
ok(Math.abs(hue(sand[0]) - hue('#e8c890')) < 12 && lightness(sand[0]) > lightness(sand[1]), `declared sand: hue followed, main colour first (${sand})`);
// declared near-grey material (stone floor) over the brown-wood floor prior: both colours follow the sprite, no brown / purple cast
const stone = gradeLayerColors(['#874638', '#643024'], ['#3b3c4a', '#5f6174'], 'floor', { declared: true });
ok(stone.every((c, i) => deltaE(c, ['#3b3c4a', '#5f6174'][i]) < 0.01), `declared grey stone floor follows the sprite (${stone})`);
const woodFloor = gradeLayerColors(['#874638', '#643024'], ['#3b3c4a', '#5f6174'], 'floor', { declared: false });
ok(woodFloor.every((c) => chroma(c) > 0.04), `an implicit floor stays prior-led (${woodFloor})`);
// implicit (compiler-invented) layer: a red hint only nudges the green prior
const imp = gradeLayerColors(groundPrior, ['#8a2a20', '#5a1a10'], 'ground', { declared: false });
ok(imp.every((c) => Math.abs(((hue(c) - hue('#7bb661') + 540) % 360) - 180) <= 31), `implicit hint moves hue at most ~30 deg (${imp})`);
// no hint -> prior (only clamped)
ok(deltaE(gradeLayerColors(groundPrior, null, 'ground')[0], groundPrior[0]) < 0.02, 'no hint: prior unchanged');
// chroma cap on backgrounds
ok(gradeLayerColors(groundPrior, ['#00ff00', '#00c000'], 'ground', { declared: true }).every((c) => chroma(c) <= 0.131), 'background chroma capped');
// aerial perspective + separation
const bands = [{ id: 'sky', prim: 'gradient', colors: ['#4fa8ff', '#c7f2ff'] }, { id: 'far', prim: 'silhouette', colors: ['#202830', '#303840'], shape: { palette: ['#101010'] } }, { id: 'ground', prim: 'speckle', colors: ['#303a44', '#2c3640'] }];
const farL0 = lightness(bands[1].colors[0]);
harmonizeBands(bands, { time: 'day' });
ok(lightness(bands[1].colors[0]) > farL0 + 0.1, 'far layer pulled toward the sky horizon colour');
const mL = (b) => (lightness(b.colors[0]) + lightness(b.colors[1])) / 2;
ok(Math.abs(mL(bands[2]) - mL(bands[1])) >= SEP_MIN - 0.005 && Math.abs(mL(bands[1]) - mL(bands[0])) >= SEP_MIN - 0.005, 'adjacent layers separated');
// figure / ground: a sprite as light as its ground gets separation; the sky above is respected
const rgba = new Uint8ClampedArray(16 * 16 * 4); for (let i = 0; i < 256; i++) { rgba.set([120, 160, 90, 255], i * 4); }
const rb = [{ id: 'sky', prim: 'gradient', index: 0, c0: [80, 160, 255], c1: [200, 240, 255] }, { id: 'ground', prim: 'speckle', index: 1, c0: [123, 182, 97], c1: [110, 160, 80] }];
const items = [{ band: rb[1], bandIndex: 1, isChild: false, sprite: { rgba } }];
const before = (lightness(rb[1].c0) + lightness(rb[1].c1)) / 2;
ok(separateFigureGround(rb, items) === 1, 'figure/ground shift applied');
const after = (lightness(rb[1].c0) + lightness(rb[1].c1)) / 2, objL = lightness([120, 160, 90]);
ok(Math.abs(after - objL) > Math.abs(before - objL) && Math.abs(after - before) <= 0.081, `band moved away from the sprite, by <= FG_MAX (${before.toFixed(3)} -> ${after.toFixed(3)}, sprite ${objL.toFixed(3)})`);
ok(separateFigureGround(rb, items, () => false) === 0, 'placeholder sprites are ignored');
console.log(`${n} checks, ${fails} failures`); process.exit(fails ? 1 : 0);
