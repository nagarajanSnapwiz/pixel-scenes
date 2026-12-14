// scene_render.js -- the renderer shared by index.html and simple.html (extracted verbatim from index.html; there is ONE implementation).
//   layout solver (solveSceneLayout / resolveBandGeometry), band shaders (renderAllBands), sprite compositor (renderSprites), the sprite
//   affordance analysis, the built-in fallback sprites and a one-call frame renderer (drawSceneBuffer).
// Pure ES module: no DOM access at import time, runs in the browser and in Node (test_compiler.mjs loads it through layout_harness.mjs).
// Live (diffused) sprites are looked up through a pluggable resolver (setSpriteResolver) so each page can key its sprite cache its own way;
// without a hit getActiveSprite falls back to the built-in sprites / a hashed placeholder, so a scene always renders.
import { buildHorizonHeightfield } from "./scene_compiler.js";
import { drawHorizon } from "./scene_horizon.js";
import { drawWeather, FPS } from "./scene_anim.js";
import { makeParallax, makeView, layerOffset, itemShift, PARALLAX } from "./scene_camera.js";
import { drawSurroundBack, drawSurroundFront, drawSurroundItem, mergeSurroundItems, surroundBands } from "./scene_surround.js";
import { floorTexFor, drawFloorBand } from "./scene_floor.js";

let spriteResolver = null;   // (obj, variant) -> analysed sprite | null
export function setSpriteResolver(fn) { spriteResolver = typeof fn === "function" ? fn : null; }

const NATIVE_W = 192;
const NATIVE_H = 128;
const BAYER_4X4 = [
  [ 0 / 16,  8 / 16,  2 / 16, 10 / 16],
  [12 / 16,  4 / 16, 14 / 16,  6 / 16],
  [ 3 / 16, 11 / 16,  1 / 16,  9 / 16],
  [15 / 16,  7 / 16, 13 / 16,  5 / 16]
];

const BASE_SCALE_BY_SIZE = {
  1: 1.00, // Tiny: cat, potion, campfire, crab
  2: 1.45, // Small: person, knight, plant, chest
  3: 2.00, // Medium: sofa, sailboat, palm tree, pine tree, car
  4: 2.75, // Large: cottage, house, cabin
  5: 3.30
};

// Maximum allowed (child_width / parent_support_width) indexed by deltaSize = size_parent - size_child
function maxChildToParentWidthRatio(deltaSize) {
  if (deltaSize <= 0) return 0.85;
  if (deltaSize === 1) return 0.55; // e.g., knight (2) on sailboat (3), cat (1) on chest (2)
  if (deltaSize === 2) return 0.38; // e.g., cat (1) on sofa/sailboat (3), knight (2) on ship (4)
  return 0.26;                      // e.g., cat (1) on wooden ship/house (4)
}

function hashString(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function mulberry32(seed) {
  let a = (seed >>> 0) || 1;
  return function () {
    a |= 0;
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Standard normal N(0, 1) tensor generator via Box-Muller for mini-pixel-art Euler flow matching
function seededStandardNormal(length, seed) {
  const rng = mulberry32(seed);
  const out = new Float32Array(length);
  for (let i = 0; i < length; i += 2) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    const mag = Math.sqrt(-2.0 * Math.log(u1));
    const z0 = mag * Math.cos(2.0 * Math.PI * u2);
    const z1 = mag * Math.sin(2.0 * Math.PI * u2);
    out[i] = z0;
    if (i + 1 < length) out[i + 1] = z1;
  }
  return out;
}

function hash2D(x, y, seed) {
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

function valueNoise1D(x, seed) {
  const xi = Math.floor(x);
  const xf = x - xi;
  const u = xf * xf * (3 - 2 * xf);
  const a = hash2D(xi, 0, seed);
  const b = hash2D(xi + 1, 0, seed);
  return a + (b - a) * u;
}

function hexToRgb(hex) {
  const clean = String(hex || "#888888").replace("#", "").trim();
  if (clean.length === 3) {
    return [
      parseInt(clean[0] + clean[0], 16) || 0,
      parseInt(clean[1] + clean[1], 16) || 0,
      parseInt(clean[2] + clean[2], 16) || 0
    ];
  }
  const num = parseInt(clean.slice(0, 6), 16);
  if (Number.isNaN(num)) return [128, 128, 128];
  return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
}

// ============================================================================
// 4. DETERMINISTIC 16x16 ALPHA-MASK & RGB-SEAM CONTACT POINT DETECTOR
// ============================================================================
// Builds a crisp 8x8 RGBA micro-sprite using palette-preserving 2x2 dominant selection
// (never blends RGB values, keeping 100% native pixel-art crispness at 0.5x scale!)
function buildCrispHalfSprite(rgba16) {
  const half = new Uint8ClampedArray(8 * 8 * 4);
  let minX = 8, minY = 8, maxX = -1, maxY = -1;

  for (let hy = 0; hy < 8; hy++) {
    for (let hx = 0; hx < 8; hx++) {
      const candidates = [];
      for (let dy = 0; dy < 2; dy++) {
        for (let dx = 0; dx < 2; dx++) {
          const sx = hx * 2 + dx;
          const sy = hy * 2 + dy;
          const idx = (sy * 16 + sx) * 4;
          if (rgba16[idx + 3] > 0) {
            const r = rgba16[idx], g = rgba16[idx + 1], b = rgba16[idx + 2];
            const lum = 0.299 * r + 0.587 * g + 0.114 * b;
            candidates.push({ r, g, b, lum });
          }
        }
      }
      if (candidates.length >= 2) {
        // Sort by luminance and pick median/richer pixel to preserve eyes & outlines without averaging colors
        candidates.sort((a, b) => a.lum - b.lum);
        const chosen = candidates[Math.floor(candidates.length / 2)];
        const outIdx = (hy * 8 + hx) * 4;
        half[outIdx] = chosen.r;
        half[outIdx + 1] = chosen.g;
        half[outIdx + 2] = chosen.b;
        half[outIdx + 3] = 255;
        if (hx < minX) minX = hx;
        if (hx > maxX) maxX = hx;
        if (hy < minY) minY = hy;
        if (hy > maxY) maxY = hy;
      }
    }
  }

  // Fallback if sprite was ultra-thin 1px lines: relax threshold to >= 1 opaque pixel
  if (maxX < minX) {
    for (let hy = 0; hy < 8; hy++) {
      for (let hx = 0; hx < 8; hx++) {
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            const idx = ((hy * 2 + dy) * 16 + (hx * 2 + dx)) * 4;
            if (rgba16[idx + 3] > 0) {
              const outIdx = (hy * 8 + hx) * 4;
              half[outIdx] = rgba16[idx];
              half[outIdx + 1] = rgba16[idx + 1];
              half[outIdx + 2] = rgba16[idx + 2];
              half[outIdx + 3] = 255;
              if (hx < minX) minX = hx;
              if (hx > maxX) maxX = hx;
              if (hy < minY) minY = hy;
              if (hy > maxY) maxY = hy;
              dy = 2; break;
            }
          }
        }
      }
    }
  }
  if (maxX < minX) {
    minX = 2; minY = 2; maxX = 5; maxY = 5;
  }

  return {
    rgba: half,
    trimX: minX,
    trimY: minY,
    trimW: maxX - minX + 1,
    trimH: maxY - minY + 1
  };
}

function analyzeSpriteAffordances(rgba) {
  let minX = 16, minY = 16, maxX = -1, maxY = -1;
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      if (rgba[(y * 16 + x) * 4 + 3] > 0) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX) {
    minX = 4; minY = 4; maxX = 11; maxY = 11;
  }

  const trimW = maxX - minX + 1;
  const trimH = maxY - minY + 1;

  const cStart = minX + Math.floor(trimW * 0.25);
  const cEnd = Math.max(cStart, minX + Math.ceil(trimW * 0.75) - 1);
  const topYs = [];
  const botYs = [];

  for (let x = cStart; x <= cEnd; x++) {
    let colTop = -1;
    let colBot = -1;
    for (let y = minY; y <= maxY; y++) {
      if (rgba[(y * 16 + x) * 4 + 3] > 0) {
        if (colTop === -1) colTop = y;
        colBot = y;
      }
    }
    if (colTop !== -1) topYs.push(colTop);
    if (colBot !== -1) botYs.push(colBot);
  }

  topYs.sort((a, b) => a - b);
  botYs.sort((a, b) => a - b);
  const medianTopY = topYs.length ? topYs[Math.floor(topYs.length / 2)] : minY;
  const medianBotY = botYs.length ? botYs[Math.floor(botYs.length / 2)] : maxY;

  const rowWidths = new Array(16).fill(0);
  const rowCenters = new Array(16).fill((minX + maxX + 1) * 0.5);
  for (let y = minY; y <= maxY; y++) {
    let count = 0;
    let firstX = -1, lastX = -1;
    for (let x = minX; x <= maxX; x++) {
      if (rgba[(y * 16 + x) * 4 + 3] > 0) {
        count++;
        if (firstX === -1) firstX = x;
        lastX = x;
      }
    }
    rowWidths[y] = count;
    if (firstX !== -1) rowCenters[y] = (firstX + lastX + 1) * 0.5;
  }

  // Scan interior rows [0.36..0.78 of trimH] for horizontal deck/seat width jump OR cushion RGB seam
  // (Crucial for sailboats/ships with tall sails/masts on top AND sofas with tall backrests!)
  let bestLedgeY = -1;
  let bestScore = 0;
  const scanStart = minY + Math.max(2, Math.floor(trimH * 0.36));
  const scanEnd = minY + Math.min(trimH - 2, Math.floor(trimH * 0.80));

  for (let y = scanStart; y <= scanEnd; y++) {
    if (rowWidths[y] < trimW * 0.55) continue;

    const widthJump = Math.max(0, rowWidths[y] - rowWidths[y - 1]);
    const stepScore = (widthJump / trimW) * 135;

    let rgbDeltaSum = 0;
    let overlapCols = 0;
    for (let x = cStart; x <= cEnd; x++) {
      const idxCurr = (y * 16 + x) * 4;
      const idxPrev = ((y - 1) * 16 + x) * 4;
      if (rgba[idxCurr + 3] > 0 && rgba[idxPrev + 3] > 0) {
        rgbDeltaSum += Math.abs(rgba[idxCurr] - rgba[idxPrev]) +
                       Math.abs(rgba[idxCurr + 1] - rgba[idxPrev + 1]) +
                       Math.abs(rgba[idxCurr + 2] - rgba[idxPrev + 2]);
        overlapCols++;
      }
    }
    const meanRgbDelta = overlapCols > 0 ? (rgbDeltaSum / overlapCols) : 0;
    const seamScore = meanRgbDelta > 75 ? meanRgbDelta * 0.55 : 0;

    const totalScore = stepScore + seamScore;
    if (totalScore > bestScore && totalScore >= 44) {
      bestScore = totalScore;
      bestLedgeY = y;
    }
  }

  const supportY = bestLedgeY !== -1 ? bestLedgeY : medianTopY;
  const supportRx = Number((((rowCenters[supportY] - minX) / trimW) * 10).toFixed(2));
  const supportRy = Number((((supportY - minY + 0.35) / trimH) * 10).toFixed(2));
  // hang anchor: just under the lowest wide part (>= 60% of the widest row), so a lantern hangs from a tree's canopy / a branch,
  // not from the bottom of its trunk; for bodies without a narrow lower part this is the bottom row as before
  let widest = 0;
  for (let y = minY; y <= maxY; y++) widest = Math.max(widest, rowWidths[y]);
  let wideBot = minY;
  for (let y = minY; y <= maxY; y++) if (rowWidths[y] >= 0.6 * widest) wideBot = y;
  const hangRy = Number((((Math.min(medianBotY, wideBot) - minY + 0.25) / trimH) * 10).toFixed(2));

  // Usable horizontal support span at the contact ledge (clamped so thin tops still report sensible hull/body span)
  const localBandWidth = Math.max(
    rowWidths[supportY] || 0,
    rowWidths[Math.min(15, supportY + 1)] || 0
  );
  const supportSpanPx = Math.max(Math.round(trimW * 0.68), localBandWidth);

  let botSumX = 0, botCount = 0;
  for (let y = Math.max(minY, maxY - 1); y <= maxY; y++) {
    for (let x = minX; x <= maxX; x++) {
      if (rgba[(y * 16 + x) * 4 + 3] > 0) {
        botSumX += (x - minX + 0.5);
        botCount++;
      }
    }
  }
  const standPx = botCount > 0 ? Number(((botSumX / botCount / trimW) * 10).toFixed(2)) : 5.0;

  let topSumX = 0, topCount = 0;
  for (let y = minY; y <= Math.min(maxY, minY + 1); y++) {
    for (let x = minX; x <= maxX; x++) {
      if (rgba[(y * 16 + x) * 4 + 3] > 0) {
        topSumX += (x - minX + 0.5);
        topCount++;
      }
    }
  }
  const hangPx = topCount > 0 ? Number(((topSumX / topCount / trimW) * 10).toFixed(2)) : 5.0;

  return {
    rgba,
    half: buildCrispHalfSprite(rgba),
    trimX: minX,
    trimY: minY,
    trimW,
    trimH,
    supportSpanPx,
    detectedLedge: bestLedgeY !== -1,
    affordances: {
      supportRx: Math.max(2.5, Math.min(7.5, supportRx)),
      supportRy: Math.max(0.5, Math.min(9.2, supportRy)),
      hangRx: 5.0,
      hangRy: Math.max(1.0, Math.min(9.8, hangRy)),
      standPx,
      standPy: 10.0,
      hangPx,
      hangPy: 0.6
    }
  };
}


const BUILTIN_SPRITES = {
  "side-view wooden ship": {
    palette: { W: "#ffffff", S: "#e2e8f0", M: "#78350f", R: "#dc2626", H: "#92400e", D: "#451a03", G: "#facc15" },
    rows: [
      ".......M........","......MWW.......",".....MWWWS..M...","....MWWWWWS.MW..",
      "...MWWWWWWSMWW..","..MWWWWWWWSMWWS.",".......M....M...",".......M....M...",
      ".GGGGGGGGGGGGGG.","RRRRRRRRRRRRRRRR","HHHHHHHHHHHHHHHH",".HHHHHHHHHHHHHH.",
      "..DDDDDDDDDDDD..","...DDDDDDDDDD...","................","................"
    ]
  },
  "white sailboat": {
    palette: { W: "#ffffff", S: "#dbeafe", R: "#ef4444", M: "#78350f", H: "#9a3412", B: "#b45309" },
    rows: [
      ".......M........",".......MW.......","......MWW.......","......MWWW......",
      ".....MWWWWS.....",".....MWWWWWS....","....MWWWWWWWS...","...MWWWWWWWWWS..",
      "..MWWWWWWWWWWWS.",".......M........",".RRRRRRRRRRRRRR.","..HHHHHHHHHHHH..",
      "...BBBBBBBBBB...","....HHHHHHHH....","................","................"
    ]
  },
  "wooden house": {
    palette: { R: "#e11d48", D: "#9f1239", W: "#fef3c7", S: "#fde68a", B: "#78350f", C: "#38bdf8", F: "#92400e" },
    rows: [
      "......RRRR......","....RRRRRRRR....","...RRRRRRRRRR...","..RRRRRRRRRRRR..",
      ".DDDDDDDDDDDDDD.","..WWWWWWWWWWWW..","..WCCWWWWWWCCW..","..WCCWWWWWWCCW..",
      "..WWWWWWWWWWWW..","..WWWWBBBBWWWW..","..SSSSBBBBSSSS..","..SSSSBBBBSSSS..",
      "..SSSSBBBBSSSS..",".FFFFFFFFFFFFFF.","................","................"
    ]
  },
  "orange cat": {
    facing: -1,   // native facing (hand-drawn): -x, head on the left
    palette: { O: "#f97316", D: "#c2410c", W: "#ffedd5", E: "#1e293b", P: "#fda4af" },
    rows: [
      "................","................","................","....O.....O.....",
      "...OOO...OOO....","...OOOOOOOOO....","...OOEOOOEOO....","...OOOOPOOOO....",
      "....WWWWWWW.....","...OOOOOOOOO..O.","..OOOOOOOOOO.OO.","..OOOOOOOOOOOO..",
      "..DDDDDDDDDDDD..","...WW..WW..WW...","................","................"
    ]
  },
  "front-view orange cat": {
    palette: { O: "#f97316", D: "#c2410c", W: "#ffedd5", E: "#1e293b", P: "#fda4af" },
    rows: [
      "................","................","................","....O.....O.....",
      "...OOO...OOO....","...OOOOOOOOO....","...OOEOOOEOO....","...OOOOPOOOO....",
      "....WWWWWWW.....","...OOOOOOOOO..O.","..OOOOOOOOOO.OO.","..OOOOOOOOOOOO..",
      "..DDDDDDDDDDDD..","...WW..WW..WW...","................","................"
    ]
  },
  "palm tree": {
    palette: { G: "#22c55e", D: "#15803d", T: "#92400e", B: "#78350f" },
    rows: [
      "....GGGG.GGGG...","..GGGGGGGGGGGG..",".GGDDGGGGGGDDGG.","GG....GGGG....GG",
      "G....GGBBGG....G",".......TT.......",".......TB.......","......TT........",
      "......TB........","......TT........",".....TT.........",".....TB.........",
      ".....TT.........","....TTT.........","...BBBB.........","................"
    ]
  },
  "red sofa": {
    palette: { R: "#dc2626", D: "#991b1b", L: "#fca5a5", W: "#451a03" },
    rows: [
      "................","................","..RRRRRRRRRRRR..",".RRRRRRRRRRRRRR.",
      ".RRRRRRRRRRRRRR.",".RRRRRRRRRRRRRR.","DDRRRRRRRRRRRRDD","DDLLLLLLLLLLLLDD",
      "DDLLLLLLLLLLLLDD","DDDDDDDDDDDDDDDD","DDDDDDDDDDDDDDDD",".WW..........WW.",
      ".WW..........WW.","................","................","................"
    ]
  },
  "tree branch": {
    palette: { B: "#78350f", D: "#451a03", G: "#22c55e", L: "#16a34a" },
    rows: [
      "................","................","................","....GG......GG..",
      "...GLLG....GLLG.",".BBBBBBBBBBBBBB.","DDDDDDDDDDDDDDDD","...DDD.....DDD..",
      "................","................","................","................",
      "................","................","................","................"
    ]
  },
  "wooden window": {
    palette: { F: "#78350f", D: "#451a03", S: "#7dd3fc", L: "#bae6fd" },
    rows: [
      "..FFFFFFFFFFFF..","..FSSSSFFSSSSF..","..FSLLSFFSLLSF..","..FSSSSFFSSSSF..",
      "..FSSSSFFSSSSF..","..FFFFFFFFFFFF..","..FSSSSFFSSSSF..","..FSSSSFFSSSSF..",
      "..FSSSSFFSSSSF..","..FSSSSFFSSSSF..",".DDDDDDDDDDDDDD.","................",
      "................","................","................","................"
    ]
  },
  "floor lamp": {
    palette: { Y: "#fde047", G: "#facc15", S: "#94a3b8", D: "#475569" },
    rows: [
      ".....YYYYYY.....","....YYYYYYYY....","...GGGGGGGGGG...",".......SS.......",
      ".......SS.......",".......SS.......",".......SS.......",".......SS.......",
      ".......SS.......",".......SS.......",".......SS.......",".......SS.......",
      ".....DDDDDD.....","....DDDDDDDD....","................","................"
    ]
  },
  "potted plant": {
    palette: { G: "#22c55e", D: "#15803d", P: "#c2410c", B: "#7c2d12" },
    rows: [
      "................",".......GG.......","....GG.GG.GG....","...GGGGGGGGGG...",
      "..GGDDGGGGDDGG..","...GGGGGGGGGG...",".....DDDDDD.....","......DDDD......",
      "....PPPPPPPP....",".....PPPPPP.....",".....PPPPPP.....",".....BBBBBB.....",
      "......BBBB......","................","................","................"
    ]
  },
  "street lamp": {
    palette: { M: "#475569", D: "#1e293b", Y: "#fef08a", G: "#facc15" },
    rows: [
      ".....MMMMMM.....","....MYYYYYYM....","....MGGGGGGM....",".....DDDDDD.....",
      ".......MM.......",".......MM.......",".......MM.......",".......MM.......",
      ".......MM.......",".......MM.......",".......MM.......",".......MM.......",
      "......DDDD......",".....DDDDDD.....","....DDDDDDDD....","................"
    ]
  },
  "side-view knight with sword": {
    facing: 1,   // native facing (hand-drawn): +x
    palette: { S: "#cbd5e1", D: "#64748b", B: "#3b82f6", G: "#facc15", W: "#f8fafc" },
    rows: [
      ".............W..","......BBBB..WW..",".....SSSSSS.W...",".....SDDDDSW....",
      ".....SSSSSSG....","....BBBBBBBB....","...BBBBBBBBBB...","...DDDDDDDDDD...",
      "....SSSSSSSS....",".....SS..SS.....",".....SS..SS.....",".....DD..DD.....",
      "....DDD..DDD....","................","................","................"
    ]
  },
  "red car": {
    palette: { R: "#ef4444", D: "#b91c1c", G: "#bae6fd", Y: "#fde047", T: "#0f172a", W: "#94a3b8" },
    rows: [
      "................","................","................","....RRRRRRRR....",
      "...RGGGGGGGGR...","..RRGGGGGGGGRR..",".RRRRRRRRRRRRRR.","YRRRRRRRRRRRRRRY",
      "DDDDDDDDDDDDDDDD","DDDDDDDDDDDDDDDD","..TTTT....TTTT..","..TWWTT..TTWWT..",
      "..TTTT....TTTT..","................","................","................"
    ]
  },
  "pine tree": {
    palette: { G: "#15803d", L: "#22c55e", S: "#f8fafc", T: "#78350f" },
    rows: [
      ".......SS.......","......SLLS......",".....GGGGGG.....","....SSLGGLSS....",
      "...GGGGGGGGGG...","....SSLGGLSS....","..GGGGGGGGGGGG..",".SSLGGGGGGGGLSS.",
      "GGGGGGGGGGGGGGGG","..GGGGGGGGGGGG..","......TTTT......","......TTTT......",
      "......TTTT......","................","................","................"
    ]
  },
  "front-view mage": {
    palette: { B: "#4f46e5", D: "#312e81", S: "#fed7aa", Y: "#fde047" },
    rows: [
      ".......BB.......","......BBBB......","....BBBBBBBB....","...DDDDDDDDDD...",
      ".....SSSSSS.....","....BBBBBBBB....","...BBBBYYBBBB...","...BBBBBBBBBB...",
      "....BBBBBBBB....","....BBBBBBBB....","....DDDDDDDD....",".....DD..DD.....",
      "................","................","................","................"
    ]
  },
  "campfire": {
    palette: { Y: "#fef08a", O: "#f97316", R: "#ef4444", W: "#78350f", D: "#451a03" },
    rows: [
      "................","................",".......R........","......ROR.......",
      ".....ROOOR......","....ROOYOOR.....","....ROYYYOOR....",".....OYYYO......",
      "....WWWWWWWW....","...WDDDDDDDDW...","....WWWWWWWW....","................",
      "................","................","................","................"
    ]
  },
  "red crab": {
    palette: { R: "#ef4444", D: "#b91c1c", W: "#ffffff" },
    rows: [
      "................","................","................","................",
      "..RR........RR..",".R..R......R..R.","..RR.RRRRRR.RR..","....RWRRRRWR....",
      "...RRRRRRRRRR...","...DDDDDDDDDD...","..R.R......R.R..",".R..R......R..R.",
      "................","................","................","................"
    ]
  },
  // placeholder hand-drawn sprites for the v4 demo scenes (used only when the m-p1 model is not loaded)
  "camel": {
    facing: 1,   // native facing (hand-drawn): +x
    palette: { C: "#b9783a", D: "#7a4a1f", E: "#1c1109" },
    rows: [
      "................","................",".............CC.","....CC..CC..CCCC",
      "...CCCCCCCC.CCCE","..CCCCCCCCCCCC..","..CCCCCCCCCCCC..","..CCCCCCCCCCCD..",
      "...DDDDDDDDDD...","...CC.CC..CC.CC.","...CC.CC..CC.CC.","...CC.CC..CC.CC.",
      "...DD.DD..DD.DD.","................","................","................"
    ]
  },
  "red dragon": {
    facing: 1,   // native facing (hand-drawn): +x
    palette: { R: "#dc2626", D: "#7f1d1d", W: "#9f1239", Y: "#fde047", K: "#1c1917" },
    rows: [
      "................","................","....W...........","...WW.......RR..",
      "..WWWW.....RRRR.","..WWWWW...RRKRRY","...RRRRRRRRRRRR.","..RRRRRRRRRRRR..",
      ".RRRRRRRRRRRRR..","RRRRYYYYYYRRR...","RRR.DDDDDDDD....",".R..RR....RR....",
      ".....DD...DD....","................","................","................"
    ]
  },
  "castle": {
    palette: { S: "#94a3b8", D: "#475569", W: "#1e293b", F: "#ef4444", B: "#78350f" },
    rows: [
      "................","..F.....F...F...","..S.....S...S...",".SSS.S..SSS.SSS.",
      ".S.S.SS.S.S.S.S.",".SSSSSSSSSSSSSS.",".SSWSSSSSSSWSSS.",".SSSSSSDDSSSSSS.",
      ".SSSSSSDDDSSSSS.",".SSSSSDDDDSSSSS.",".SSWSSDBBDSSWSS.",".SSSSSDBBDSSSSS.",
      "DDDDDDDDDDDDDDDD","................","................","................"
    ]
  },
  "lantern": {
    palette: { M: "#475569", Y: "#fef08a", G: "#facc15" },
    rows: [
      "................","................","................","................",
      ".......MM.......","......M..M......",".....MMMMMM.....",".....MYYYYM.....",
      ".....MYGGYM.....",".....MYGGYM.....",".....MYYYYM.....",".....MMMMMM.....",
      "................","................","................","................"
    ]
  },
  "wooden treasure chest": {
    palette: { B: "#92400e", D: "#451a03", G: "#facc15", Y: "#fef08a" },
    rows: [
      "................","................","................","..GGGGGGGGGGGG..",
      ".GBBBBBBBBBBBBG.",".GBBBBBBBBBBBBG.",".GGGGGGGGGGGGGG.",".GGGGGGYYGGGGGG.",
      ".GBBBBBYYBBBBBG.",".GBBBBBBBBBBBBG.",".GDDDDDDDDDDDDG.","..GGGGGGGGGGGG..",
      "................","................","................","................"
    ]
  }
};

const fallbackSpriteCache = new Map();

function getActiveSprite(obj, variant) {
  const promptKey = String(obj.prompt || "object").trim().toLowerCase();
  const seed = Number(obj.seed ?? 1);
  if (spriteResolver) {
    const live = spriteResolver(obj, variant, promptKey, seed);
    if (live) return live;
  }

  if (fallbackSpriteCache.has(promptKey)) {
    return fallbackSpriteCache.get(promptKey);
  }

  const rgba = new Uint8ClampedArray(16 * 16 * 4);
  const entry = BUILTIN_SPRITES[promptKey];
  if (entry) {
    for (let y = 0; y < 16; y++) {
      const row = entry.rows[y] || "................";
      for (let x = 0; x < 16; x++) {
        const ch = row[x] || ".";
        if (ch !== "." && entry.palette[ch]) {
          const [r, g, b] = hexToRgb(entry.palette[ch]);
          const idx = (y * 16 + x) * 4;
          rgba[idx] = r; rgba[idx + 1] = g; rgba[idx + 2] = b; rgba[idx + 3] = 255;
        }
      }
    }
  } else {
    const hSeed = hashString(promptKey);
    const rBase = 100 + (hSeed % 140);
    const gBase = 95 + ((hSeed >> 4) % 140);
    const bBase = 105 + ((hSeed >> 8) % 135);
    for (let y = 3; y < 14; y++) {
      for (let x = 3; x < 8; x++) {
        const n = hash2D(x, y, hSeed);
        const bias = 1 - Math.abs(y - 8) / 7 + (x - 3) * 0.14;
        if (n * bias > 0.32) {
          const isEye = y === 6 && x === 5;
          const col = isEye ? [255, 255, 255] : [rBase, gBase, bBase];
          for (const sx of [x, 15 - x]) {
            const idx = (y * 16 + sx) * 4;
            rgba[idx] = col[0]; rgba[idx + 1] = col[1]; rgba[idx + 2] = col[2]; rgba[idx + 3] = 255;
          }
        }
      }
    }
  }

  const analyzed = {
    ...analyzeSpriteAffordances(rgba),
    ...(entry && entry.facing ? { facing: entry.facing } : {}),
    source: "Built-in",
    oov: []
  };
  fallbackSpriteCache.set(promptKey, analyzed);
  return analyzed;
}


function resolveBandGeometry(bands) {
  let cursor = 0;
  let prevSpanTop = 0;
  return bands.map((band, index) => {
    const yEndNorm = Math.max(0.5, Math.min(10, Number(band.y_end ?? 10)));
    let yTopNorm = cursor;
    const isOverlay = yEndNorm <= cursor + 0.001;
    if (isOverlay) {
      yTopNorm = prevSpanTop;
    } else {
      prevSpanTop = cursor;
      cursor = yEndNorm;
    }
    return {
      ...band,
      index,
      isOverlay,
      yTopNorm,
      yEndNorm,
      yTopPx: Math.round((yTopNorm / 10) * NATIVE_H),
      yEndPx: Math.round((yEndNorm / 10) * NATIVE_H),
      c0: hexToRgb((band.colors && band.colors[0]) || "#334155"),
      c1: hexToRgb((band.colors && band.colors[1]) || "#94a3b8"),
      sink: Math.max(0, Math.min(4, Math.round(Number(band.sink ?? 0)))),
      reflect: Math.max(0, Math.min(2, Math.round(Number(band.reflect ?? 0)))),
      seed: hashString(String(band.id || index))
    };
  });
}

function setPixel(buf, x, y, r, g, b, a = 255) {
  if (x < 0 || x >= NATIVE_W || y < 0 || y >= NATIVE_H) return;
  const idx = (y * NATIVE_W + x) * 4;
  if (a >= 255) {
    buf[idx] = r; buf[idx + 1] = g; buf[idx + 2] = b; buf[idx + 3] = 255;
  } else if (a > 0) {
    const alpha = a / 255;
    const inv = 1 - alpha;
    buf[idx] = Math.round(r * alpha + buf[idx] * inv);
    buf[idx + 1] = Math.round(g * alpha + buf[idx + 1] * inv);
    buf[idx + 2] = Math.round(b * alpha + buf[idx + 2] * inv);
    buf[idx + 3] = 255;
  }
}

// Horizon heightfield of a silhouette band, cached per shape object + seed (band.shape comes from the compiler).
const bandHeightfieldCache = new WeakMap();
function validShape(band) {
  const sh = band && band.shape;
  return sh && sh.mode === "sprite" && Array.isArray(sh.profile) && sh.profile.length >= 3 ? sh : null;
}
function bandHeightfield(band, width = NATIVE_W) {
  const sh = validShape(band);
  if (!sh) return null;
  const seed = ((band.seed >>> 0) ^ (Number(sh.seed) >>> 0)) >>> 0;
  const hit = bandHeightfieldCache.get(sh);
  if (hit && hit.seed === seed && hit.w === width) return hit.hf;
  const hf = buildHorizonHeightfield(sh.profile, width, seed, { rows: sh.rows || 16 });
  bandHeightfieldCache.set(sh, { seed, w: width, hf });
  return hf;
}
function shapePalette(band) {
  const sh = validShape(band);
  if (!sh || !Array.isArray(sh.palette)) return [];
  return sh.palette.map(hexToRgb).filter((c) => !(Math.abs(c[0] - band.c0[0]) + Math.abs(c[1] - band.c0[1]) + Math.abs(c[2] - band.c0[2]) < 24));
}

// view (optional, from scene_camera.makeView): camera + parallax. Every band samples its pattern in LAYER columns wx = x + offset, where
// offset is the band's own integer layer offset (ground-plane bands: one offset per scanline, view.rowOff[y]). No view = offset 0.
// tex (optional, scene_floor.js plan): ground / floor / wall bands with a material sprite are drawn textured instead of their primitive.
function renderAllBands(buf, resolvedBands, timeSec, animateShimmer, view = null, tex = null) {
  for (const band of resolvedBands) {
    const te = tex ? floorTexFor(tex, band) : null;
    if (te && drawFloorBand(buf, band, te, resolvedBands, view)) continue;
    const y0 = Math.max(0, band.yTopPx);
    const y1 = Math.min(NATIVE_H, Math.max(y0 + 1, band.yEndPx));
    const spanH = Math.max(1, y1 - y0);
    const { c0, c1, seed, prim } = band;
    const bf = view ? view.par.bandFactor(band) : 0;
    const perRow = bf === "rows";
    const fixedOff = view && !perRow ? layerOffset(view.camX, bf) : 0;
    const genW = view && !perRow ? view.par.genW(bf) : NATIVE_W;
    const offAt = perRow ? (y) => view.rowOff[y] : () => fixedOff;

    if (prim === "gradient") {
      for (let y = y0; y < y1; y++) {
        const t = (y - y0) / spanH;
        const o = offAt(y);
        for (let x = 0; x < NATIVE_W; x++) {
          const bayer = BAYER_4X4[y & 3][(x + o) & 3] - 0.5;
          const stepped = Math.max(0, Math.min(1, Math.round((t + bayer * 0.18) * 6) / 6));
          setPixel(
            buf, x, y,
            Math.round(c0[0] + (c1[0] - c0[0]) * stepped),
            Math.round(c0[1] + (c1[1] - c0[1]) * stepped),
            Math.round(c0[2] + (c1[2] - c0[2]) * stepped)
          );
        }
      }
    } else if (prim === "silhouette" && band.shape && band.shape.mode === "shape") {
      // v4: seeded 1-D outline generator for the declared ~shape (scene_horizon.js); colours come from the layer colours
      drawHorizon(buf, NATIVE_W, NATIVE_H, {
        y0, y1, c0, c1, kind: band.shape.kind, seed: band.shape.seed,
        palette: (band.shape.palette || []).map(hexToRgb), time: band.shape.time, tick: Math.floor(timeSec * FPS),
        worldW: genW, ox: fixedOff
      });
    } else if (prim === "silhouette") {
      // sprite-derived horizon (band.shape from the compiler) when present and valid, else the noise ridge
      const hf = bandHeightfield(band, genW);
      const pal = hf ? shapePalette(band) : [];
      for (let sx = 0; sx < NATIVE_W; sx++) {
        const x = sx + fixedOff;   // layer column: dither / texture / outline are all sampled here
        let hNorm;
        if (hf) {
          hNorm = 0.14 + hf[Math.min(genW - 1, x)] * 0.72;
        } else {
          const n1 = valueNoise1D(x * 0.035, seed);
          const n2 = valueNoise1D(x * 0.11, seed + 17) * 0.35;
          const n3 = valueNoise1D(x * 0.28, seed + 53) * 0.12;
          hNorm = Math.max(0.12, Math.min(0.92, n1 * 0.68 + n2 + n3));
        }
        const ridgeTop = Math.round(y1 - hNorm * spanH * 0.85);

        for (let y = ridgeTop; y < y1; y++) {
          const distFromCrest = (y - ridgeTop) / Math.max(1, y1 - ridgeTop);
          const bayer = BAYER_4X4[y & 3][x & 3];
          const useAccent = (distFromCrest < 0.26 && distFromCrest + bayer * 0.22 < 0.30) ||
                            (distFromCrest > 0.32 && hash2D(x >> 1, y >> 1, seed + 99) > 0.965 && ((x & 1) === 0));
          let col = useAccent ? c1 : c0;
          // body texture: dither in the sprite's own dominant colours (base colours stay the majority)
          if (!useAccent && pal.length && distFromCrest > 0.12 && bayer < 0.2 && hash2D(x >> 1, y >> 1, seed + 7) < 0.7) {
            const pc = pal[Math.floor(hash2D(x >> 2, y >> 1, seed + 11) * pal.length) % pal.length];
            col = [Math.round(c0[0] * 0.55 + pc[0] * 0.45), Math.round(c0[1] * 0.55 + pc[1] * 0.45), Math.round(c0[2] * 0.55 + pc[2] * 0.45)];
          }
          setPixel(buf, sx, y, col[0], col[1], col[2]);
        }
      }
    } else if (prim === "ripples") {
      const phase = animateShimmer ? Math.floor(timeSec * 3.5) : 0;
      for (let y = y0; y < y1; y++) {
        const depthT = (y - y0) / spanH;
        const baseMix = depthT * 0.28;
        const br = Math.round(c0[0] + (c1[0] - c0[0]) * baseMix);
        const bg = Math.round(c0[1] + (c1[1] - c0[1]) * baseMix);
        const bb = Math.round(c0[2] + (c1[2] - c0[2]) * baseMix);

        const rowPeriod = Math.max(2, Math.round(2 + depthT * 4));
        const isStreakRow = ((y - y0) % rowPeriod) === 0;
        const streakLen = Math.max(3, Math.round(4 + depthT * 10));
        const o = offAt(y);

        for (let x = 0; x < NATIVE_W; x++) {
          const wx = x + o;
          let useHighlight = false;
          if (isStreakRow) {
            const cell = Math.floor((wx + (y % 2 === 0 ? phase : -phase)) / streakLen);
            useHighlight = hash2D(cell, y, seed) > 0.60;
          } else if (y === y0) {
            useHighlight = (wx % 3) !== 0;
          }
          const col = useHighlight ? c1 : [br, bg, bb];
          setPixel(buf, x, y, col[0], col[1], col[2]);
        }
      }
    } else if (prim === "speckle") {
      for (let y = y0; y < y1; y++) {
        const depthT = (y - y0) / spanH;
        const o = offAt(y);
        for (let x = 0; x < NATIVE_W; x++) {
          const wx = x + o;
          const gx = depthT > 0.55 ? (wx >> 1) : wx;
          const n = hash2D(gx, y, seed);
          const col = (n > 0.80 || (y === y0 && BAYER_4X4[0][wx & 3] > 0.5)) ? c1 : c0;
          setPixel(buf, x, y, col[0], col[1], col[2]);
        }
      }
    } else if (prim === "perspective_grid") {
      const vanishX = NATIVE_W * 0.5;
      let nextRowY = y0;
      let step = 2;
      const horizRows = new Set();
      while (nextRowY < y1) {
        horizRows.add(Math.round(nextRowY));
        step = Math.min(10, step * 1.28);
        nextRowY += step;
      }
      for (let y = y0; y < y1; y++) {
        const depthT = Math.max(0.08, (y - y0 + 1) / spanH);
        const isHoriz = horizRows.has(y);
        const o = offAt(y);
        for (let x = 0; x < NATIVE_W; x++) {
          const worldU = (x + o - vanishX) / (depthT * 1.9);
          const rayDist = Math.abs(((worldU % 18) + 18) % 18 - 9);
          const isRay = rayDist < (0.55 / depthT) * 0.45;
          const col = (isHoriz || isRay) ? c1 : c0;
          setPixel(buf, x, y, col[0], col[1], col[2]);
        }
      }
    }
  }
}

// ============================================================================
// 9. UNIVERSAL SCENE SOLVER (Combining N-Bands + Deterministic Contact Solver)
// ============================================================================
// Connected-hierarchy solver (ported from the "UpdatedFiles" compositor, with three fixes):
//   a) several children on one parent share the parent's support span: capacity is checked on the COMBINED
//      width (sum of child widths + 1px gaps, each weighted by 1/rho of its own size gap) and the children are
//      laid side by side across the span instead of stacking at one contact point;
//   b) nesting (cup on table on ship): needs propagate bottom-up by depth, scales are fitted top-down, so a
//      mid-level host can inflate as far as its own host's capacity allows;
//   c) `rel` comes from the relation field ("hang" or else "on"), never from the caption text.
// Optional child field `rxo` (from scene_compiler.js or hand-written) shifts the contact point and disables
// the automatic spread for that sibling group.
function solveSceneLayout(spec, resolvedBands, settings, modelVariant) {
  const bandMap = new Map();
  resolvedBands.forEach((b) => bandMap.set(b.id, b));
  const defaultBand = resolvedBands[resolvedBands.length - 1] || {
    id: "default", index: 0, yTopNorm: 0, yEndNorm: 10, sink: 0, reflect: 0, c0: [100, 100, 100], c1: [160, 160, 160]
  };

  const rawObjects = Array.isArray(spec.objects) ? spec.objects : [];
  const solvedById = new Map();
  const pending = rawObjects.map((obj, idx) => ({
    ...obj,
    id: String(obj.id || `obj_${idx}`),
    prompt: String(obj.prompt || "object"),
    seed: Number(obj.seed ?? (11 + idx * 11))
  }));
  const GAP_PX = 1;
  const coupling = !!settings.hierarchyScaleCoupling;
  const clampSize = (v, dflt) => Math.max(1, Math.min(5, Math.round(Number(v ?? dflt))));
  const perspScale = (sizeClass, dNorm) => {
    const sBase = BASE_SCALE_BY_SIZE[sizeClass] || 1.45;
    const sRaw = sBase * (settings.sMin + (dNorm / 10) * (settings.sMax - settings.sMin));
    const scale = settings.integerClamp
      ? Math.max(1, Math.min(settings.maxClamp, Math.round(sRaw)))
      : Math.max(0.5, Math.min(settings.maxClamp, Number(sRaw.toFixed(2))));
    return { sRaw, scale };
  };
  const hasManualOf = (o) => typeof o.rx === "number" && typeof o.ry === "number";
  const relOf = (o) => (o.rel === "hang" ? "hang" : "on");
  const kindOf = (o) => (hasManualOf(o) ? "manual" : relOf(o));
  const widthAt = (sprite, scale) => (scale === 0.5 ? sprite.half.trimW : Math.max(1, Math.round(sprite.trimW * scale)));
  // world wider than the view (settings.worldW, default = view): a root's x (0..10) is a fraction of ITS layer's width, the layer
  // being its foot scanline on the ground plane / the far or sky layer (scene_camera.js). worldW = NATIVE_W -> layerW = NATIVE_W.
  const par = makeParallax(resolvedBands, settings.worldW || NATIVE_W);
  const heightAt = (sprite, scale) => (scale === 0.5 ? sprite.half.trimH : Math.max(1, Math.round(sprite.trimH * scale)));

  // Pass 1: Initial perspective scales for root band-placed sprites
  for (const obj of pending) {
    if (obj.parent) continue;
    const band = bandMap.get(obj.band) || defaultBand;
    const xNorm = Math.max(0.4, Math.min(9.6, Number(obj.x ?? 5)));
    const dNorm = Math.max(0, Math.min(10, Number(obj.d ?? 5)));
    const sizeClass = clampSize(obj.size, 2);
    // optional obj.yFoot (px): explicit foot row, used by the compiler for `X on far` (base on the horizon outline)
    const yFoot = Number.isFinite(Number(obj.yFoot)) ? Number(obj.yFoot) : NATIVE_H * ((band.yTopNorm / 10) + (dNorm / 10) * ((band.yEndNorm - band.yTopNorm) / 10)) + band.sink;
    const { sRaw, scale } = perspScale(sizeClass, dNorm);
    const sprite = getActiveSprite(obj, modelVariant);
    const parallax = par.objFactor(band, yFoot);
    const layerW = par.layerW(parallax);
    const xCenter = layerW * (xNorm / 10);
    const trimW = Math.max(1, Math.round(sprite.trimW * scale));
    const trimH = Math.max(1, Math.round(sprite.trimH * scale));
    solvedById.set(obj.id, {
      raw: obj, id: obj.id, prompt: obj.prompt, seed: obj.seed,
      isChild: false, band, bandIndex: band.index, hierarchyDepth: 0, parallax, layerW,
      xNorm, dNorm, xCenter, sizeClass, sRaw, scale, scaleRule: "Perspective",
      sprite, trimW, trimH,
      xBox: Math.round(xCenter - trimW / 2), yBox: Math.round(yFoot - trimH), yFoot: Math.round(yFoot),
      contactMethod: "Band"
    });
  }

  // Hierarchy structure (depth of every object; cycles / dangling parents are never solved)
  const byId = new Map(pending.map((o) => [o.id, o]));
  const kidsOf = new Map();
  const depthOf = new Map();
  for (const obj of pending) {
    let d = 0, c = obj, ok = true;
    const seen = new Set([obj.id]);
    while (c.parent) {
      const p = byId.get(c.parent);
      if (!p || seen.has(p.id)) { ok = false; break; }
      seen.add(p.id); c = p; d++;
    }
    depthOf.set(obj.id, ok ? d : -1);
    if (ok && obj.parent) {
      if (!kidsOf.has(obj.parent)) kidsOf.set(obj.parent, []);
      kidsOf.get(obj.parent).push(obj);
    }
  }
  const maxDepth = Math.max(0, ...depthOf.values());
  const sizeOfNode = (id) => (solvedById.has(id) ? solvedById.get(id).sizeClass : clampSize(byId.get(id).size, 1));
  const rhoFor = (parentSize, childSize) => maxChildToParentWidthRatio(Math.max(0, parentSize - childSize));

  // Pass 1.5: bottom-up host needs. need(node) = scale at which node's support span can hold its (auto-placed)
  // children at their minimum scale (1x, or whatever their own children force on them), combined and gapped.
  const hostNeed = new Map();
  if (coupling) {
    for (let d = maxDepth - 1; d >= 0; d--) {
      for (const [pid, kids] of kidsOf) {
        if (depthOf.get(pid) !== d) continue;
        const pSprite = getActiveSprite(byId.get(pid), modelVariant);
        const pSize = sizeOfNode(pid);
        let need = 1;
        for (const kind of ["on", "hang"]) {
          const list = kids.filter((k) => kindOf(k) === kind);
          if (!list.length) continue;
          let use = 0;
          list.forEach((k, i) => {
            const kSprite = getActiveSprite(k, modelVariant);
            const kNeed = Math.max(1, hostNeed.get(k.id) || 1);
            use += (kSprite.trimW * kNeed + (i < list.length - 1 ? GAP_PX : 0)) / rhoFor(pSize, clampSize(k.size, 1));
          });
          need = Math.max(need, use / pSprite.supportSpanPx);
        }
        hostNeed.set(pid, settings.integerClamp ? Math.max(1, Math.ceil(need - 1e-6)) : Math.max(1, Number(need.toFixed(2))));
      }
    }

    // roots inflate within the perspective ceiling set by closer foreground roots
    const allRoots = Array.from(solvedById.values());
    for (const parent of allRoots) {
      if (!kidsOf.has(parent.id)) continue;
      let perspCeiling = settings.maxClamp + 1;
      for (const other of allRoots) {
        if (other.id === parent.id) continue;
        if (other.yFoot > parent.yFoot + 10 && other.sizeClass >= parent.sizeClass) {
          const allowed = other.sizeClass > parent.sizeClass ? Math.max(1, other.scale - 1) : other.scale;
          perspCeiling = Math.min(perspCeiling, allowed);
        }
      }
      const reqScale = Math.max(parent.scale, hostNeed.get(parent.id) || 1);
      const inflated = Math.max(parent.scale, Math.min(perspCeiling, reqScale));
      if (inflated > parent.scale) {
        parent.scale = inflated;
        parent.scaleRule = `Host Inflated (≤${perspCeiling}×)`;
        parent.trimW = Math.max(1, Math.round(parent.sprite.trimW * parent.scale));
        parent.trimH = Math.max(1, Math.round(parent.sprite.trimH * parent.scale));
        parent.xBox = Math.round(parent.xCenter - parent.trimW / 2);
        parent.yBox = Math.round(parent.yFoot - parent.trimH);
      } else if (reqScale > perspCeiling) {
        parent.scaleRule = `Capped by FG (${perspCeiling}×)`;
      }
    }
  }

  // Horizontal repulsion pass for unrelated roots sharing similar depth
  if (settings.repulsion) {
    const roots = Array.from(solvedById.values());
    for (let iter = 0; iter < 8; iter++) {
      for (let i = 0; i < roots.length; i++) {
        for (let j = i + 1; j < roots.length; j++) {
          const a = roots[i];
          const b = roots[j];
          if (a.bandIndex !== b.bandIndex || Math.abs(a.yFoot - b.yFoot) > 7) continue;
          const overlapX = Math.min(a.xBox + a.trimW, b.xBox + b.trimW) - Math.max(a.xBox, b.xBox);
          const minW = Math.min(a.trimW, b.trimW);
          // copies of one object (same caption, e.g. "camel x2") must not overlap at all, or they read as one merged sprite;
          // different objects may overlap a little (22% of the narrower) for a natural cluster
          const allowed = a.prompt && a.prompt === b.prompt ? -2 : minW * 0.22;
          if (overlapX > allowed) {
            const push = Math.ceil((overlapX - allowed) * 0.5) + 1;
            if (a.xBox <= b.xBox) {
              a.xBox = Math.max(2, a.xBox - push);
              b.xBox = Math.min(Math.floor(b.layerW) - b.trimW - 2, b.xBox + push);
            } else {
              b.xBox = Math.max(2, b.xBox - push);
              a.xBox = Math.min(Math.floor(a.layerW) - a.trimW - 2, a.xBox + push);
            }
          }
        }
      }
    }
  }

  // Pass 2: top-down by depth. Per parent and contact kind the sibling set is fitted to the parent's support
  // span (combined width), shrinking widest-first 4x..1x, then 0.5x micro-sprites, then laid out side by side.
  for (let depth = 1; depth <= maxDepth; depth++) {
    for (const [pid, kids] of kidsOf) {
      if (depthOf.get(pid) !== depth - 1 || !solvedById.has(pid)) continue;
      const parent = solvedById.get(pid);
      const spanPx = Math.max(1, parent.sprite.supportSpanPx * parent.scale);

      for (const kind of ["on", "hang", "manual"]) {
        const list = kids.filter((k) => kindOf(k) === kind).map((obj) => {
          const sizeClass = clampSize(obj.size, 1);
          const { sRaw, scale: ps } = perspScale(sizeClass, parent.dNorm);
          const sprite = getActiveSprite(obj, modelVariant);
          let scale = ps;
          if (coupling && settings.integerClamp) scale = Math.min(settings.maxClamp + 1, Math.max(ps, Math.round(hostNeed.get(obj.id) || 1)));
          return { obj, sizeClass, sRaw, sprite, scale, ps, rule: "Perspective", rho: rhoFor(parent.sizeClass, sizeClass) };
        });
        if (!list.length) continue;
        const auto = kind !== "manual";

        if (coupling) {
          // capacity use: each child consumes width / rho of the span; the set fits when use <= span (+8% slack)
          const fitSets = auto ? [list] : list.map((e) => [e]);
          for (const set of fitSets) {
            const use = () => set.reduce((s, e, i) => s + (widthAt(e.sprite, e.scale) + (auto && i < set.length - 1 ? GAP_PX : 0)) / e.rho, 0);
            if (settings.integerClamp) {
              while (use() > spanPx * 1.08) {
                let widest = null;
                for (const e of set) if (e.scale > 1 && (!widest || widthAt(e.sprite, e.scale) >= widthAt(widest.sprite, widest.scale))) widest = e;
                if (!widest) break;
                widest.scale -= 1;
                widest.rule = "Fit Host";
              }
              while (use() > spanPx * 1.12) {
                // all remaining at 1x: halve the widest crisp 1x sprite into its 8x8 micro version
                let widest = null;
                for (const e of set) if (e.scale === 1 && (!widest || e.sprite.trimW >= widest.sprite.trimW)) widest = e;
                if (!widest) break;
                widest.scale = 0.5;
                widest.rule = "0.5× Micro-Fit";
              }
              if (use() > spanPx * 1.12) set.forEach((e) => { e.rule = "Over Capacity"; });
            } else {
              const u = use();
              if (u > spanPx) {
                const f = spanPx / u;
                set.forEach((e) => { e.scale = Math.max(0.45, Number((e.scale * f).toFixed(2))); e.rule = "Fit Host"; });
              }
            }
          }
          list.forEach((e) => { if (e.rule === "Perspective" && e.scale > e.ps) e.rule = "Host Inflated"; });
        }

        // contact anchors + horizontal slots
        const anchored = list.map((e) => {
          const useHalfSprite = settings.integerClamp && e.scale === 0.5;
          const trimW = useHalfSprite ? e.sprite.half.trimW : Math.max(1, Math.round(e.sprite.trimW * e.scale));
          const trimH = useHalfSprite ? e.sprite.half.trimH : Math.max(1, Math.round(e.sprite.trimH * e.scale));
          const obj = e.obj;
          const rel = relOf(obj);
          let rx, ry, px, py, contactMethod;
          if (hasManualOf(obj)) {
            rx = obj.rx; ry = obj.ry;
            px = typeof obj.px === "number" ? obj.px : (rel === "hang" ? e.sprite.affordances.hangPx : e.sprite.affordances.standPx);
            py = typeof obj.py === "number" ? obj.py : (rel === "hang" ? 0.6 : 10.0);
            contactMethod = "Manual Override";
          } else if (!settings.smartAlphaContact) {
            rx = 5.0; ry = 0.0; px = 5.0; py = 10.0;
            contactMethod = "Naive Box Top";
          } else if (rel === "hang") {
            rx = parent.sprite.affordances.hangRx; ry = parent.sprite.affordances.hangRy;
            px = e.sprite.affordances.hangPx; py = e.sprite.affordances.hangPy;
            contactMethod = "Alpha Hang";
          } else {
            rx = parent.sprite.affordances.supportRx; ry = parent.sprite.affordances.supportRy;
            px = e.sprite.affordances.standPx; py = e.sprite.affordances.standPy;
            contactMethod = parent.sprite.detectedLedge ? "Alpha Deck/Seat" : "Alpha Top";
          }
          return { ...e, useHalfSprite, trimW, trimH, rx, ry, px, py, contactMethod, rel };
        });

        const manualOffsets = anchored.some((a) => typeof a.obj.rxo === "number");
        const spread = auto && anchored.length > 1 && !manualOffsets;
        let slotStart = 0;
        if (spread) {
          const total = anchored.reduce((s, a) => s + a.trimW, 0) + GAP_PX * (anchored.length - 1);
          const cx = parent.xBox + (anchored[0].rx / 10) * parent.trimW;
          const lo = parent.xBox, hi = parent.xBox + parent.trimW - total;
          slotStart = hi >= lo ? Math.max(lo, Math.min(hi, cx - total / 2)) : parent.xBox + (parent.trimW - total) / 2;
        }
        let cursor = slotStart;
        for (const a of anchored) {
          let { rx } = a;
          if (!hasManualOf(a.obj) && typeof a.obj.rxo === "number") rx = Math.max(0, Math.min(10, rx + a.obj.rxo));
          let xChild;
          if (spread) {
            xChild = Math.round(cursor);
            cursor += a.trimW + GAP_PX;
            rx = ((xChild + (a.px / 10) * a.trimW - parent.xBox) / Math.max(1, parent.trimW)) * 10;
          } else {
            xChild = Math.round(parent.xBox + (rx / 10) * parent.trimW - (a.px / 10) * a.trimW);
          }
          const yChild = Math.round(parent.yBox + (a.ry / 10) * parent.trimH - (a.py / 10) * a.trimH);
          solvedById.set(a.obj.id, {
            raw: a.obj, id: a.obj.id, prompt: a.obj.prompt, seed: a.obj.seed,
            isChild: true, useHalfSprite: a.useHalfSprite, rel: a.rel, parent, parallax: parent.parallax, layerW: parent.layerW,
            rx, ry: a.ry, px: a.px, py: a.py,
            band: parent.band, bandIndex: parent.bandIndex, hierarchyDepth: parent.hierarchyDepth + 1,
            dNorm: parent.dNorm, sizeClass: a.sizeClass, sRaw: a.sRaw, scale: a.scale, scaleRule: a.rule,
            sprite: a.sprite, trimW: a.trimW, trimH: a.trimH,
            xBox: xChild, yBox: yChild, yFoot: parent.yFoot, contactMethod: a.contactMethod,
            siblings: anchored.length
          });
        }
      }
    }
  }

  return Array.from(solvedById.values()).sort((a, b) => {
    if (a.bandIndex !== b.bandIndex) return a.bandIndex - b.bandIndex;
    if (a.yFoot !== b.yFoot) return a.yFoot - b.yFoot;
    return a.hierarchyDepth - b.hierarchyDepth;
  });
}


// `frame` = computeFrame(sortedObjects, tick) from scene_anim.js: per item the (flipped, deformed) bitmap, the passive+own
// translation (ox, oy) and extra pixels (flicker sparks / halo). The world waterline (band sink at the fixed yFoot) is NOT
// moved by the animation, so a bobbing hull is re-masked by the sink zone below every frame.
// view (optional): every sprite is shifted by its own layer's integer offset (itemShift: children use their root's factor), and so are
// its reflection, contact shadow and sparks; the sink dither is sampled in layer columns so it does not crawl over a moving hull.
function renderSprites(buf, sortedObjects, timeSec, animateShimmer, frame, view = null) {
  const ripplePhase = animateShimmer ? Math.floor(timeSec * 5) : 0;
  const fe = (item) => (frame && frame.get(item.id)) || null;
  const camX = view ? view.camX : 0;
  const offscreen = (x0, w) => x0 + w < -8 || x0 > NATIVE_W + 8;   // whole box (+ halo margin) outside the view

  // Pass A: Reflections (from the current animated bitmap, bottom row first)
  for (const item of sortedObjects) {
    if (item.surround || item.isChild || item.noReflect || item.band.reflect <= 0) continue;   // noReflect: an airborne story actor
    const f = fe(item);
    if (!f) continue;
    const { trimW, trimH, yFoot } = item;
    const xBox = item.xBox - itemShift(item, camX);
    const { bmp } = f;
    if (offscreen(xBox + f.ox - (bmp.padX || 0) - 2, bmp.w + 4)) continue;
    const bh = bmp.h || trimH;   // pose bitmaps (scene_pose.js) may be taller than the trim box (rows above it: bmp.padTop)
    for (let dy = 0; dy < bh; dy++) {
      const destY = yFoot + dy;
      if (destY < 0 || destY >= NATIVE_H || destY >= item.band.yEndPx) continue;   // a reflection never leaves its reflecting band
      const srcRow = bh - 1 - dy;
      const fade = Math.max(0, 1 - (dy / (trimH * 0.95)));
      const rowAlpha = Math.round((item.band.reflect === 2 ? 92 : 58) * fade);
      if (rowAlpha <= 2) continue;
      const jitterX = item.band.reflect === 2 ? Math.round(Math.sin((destY + ripplePhase) * 0.9) * 1.2) : 0;
      for (let dx = 0; dx < bmp.w; dx++) {
        const sIdx = (srcRow * bmp.w + dx) * 4;
        if (bmp.data[sIdx + 3] > 0) setPixel(buf, xBox + f.ox + dx - (bmp.padX || 0) + jitterX, destY, bmp.data[sIdx], bmp.data[sIdx + 1], bmp.data[sIdx + 2], rowAlpha);
      }
    }
  }

  // Pass B: Contact shadows + sprites + sink occlusion
  for (const item of sortedObjects) {
    if (item.surround) { drawSurroundItem(buf, item, camX, view ? view.rowOff : null); continue; }   // ground scatter (scene_surround.js)
    const { yBox, trimW, trimH, yFoot, band, isChild } = item;
    const f = fe(item);
    if (!f) continue;
    const shift = itemShift(item, camX);
    const xBox = item.xBox - shift;
    const sinkPx = isChild ? 0 : band.sink;
    const ox = f.ox, oy = f.oy;
    if (offscreen(xBox + ox - (f.bmp.padX || 0), f.bmp.w)) continue;

    if (!isChild && sinkPx === 0 && !(band.isOverlay && band.prim === "silhouette")) {
      const cx = xBox + ox + trimW * 0.5;
      const rx = Math.max(3, trimW * 0.44 * (f.shadowK ?? 1));   // shadowK: an airborne actor's shadow shrinks (scene_story.js)
      for (let sy = yFoot - 1; sy <= yFoot + 1; sy++) {
        for (let sx = Math.floor(cx - rx); sx <= Math.ceil(cx + rx); sx++) {
          const nx = (sx - cx) / rx;
          const ny = (sy - yFoot) / 1.5;
          if (nx * nx + ny * ny <= 1.0) setPixel(buf, sx, sy, 8, 12, 22, 85);
        }
      }
    }

    const data = f.bmp.data, bw = f.bmp.w, padX = f.bmp.padX || 0;   // padX: columns added left/right for sheared rows
    const bh = f.bmp.h || trimH, padTop = f.bmp.padTop || 0;          // padTop: rows added above the trim box (pose stretch / rear)
    for (let dy = 0; dy < bh; dy++) {
      const destY = yBox + oy + dy - padTop;
      if (destY < 0 || destY >= NATIVE_H) continue;
      const inSinkZone = sinkPx > 0 && destY >= (yFoot - sinkPx);
      for (let dx = 0; dx < bw; dx++) {
        const destX = xBox + ox + dx - padX;
        if (destX < 0 || destX >= NATIVE_W) continue;
        const sIdx = (dy * bw + dx) * 4;
        if (data[sIdx + 3] === 0) continue;
        const r = data[sIdx], g = data[sIdx + 1], b = data[sIdx + 2];
        if (inSinkZone) {
          const wx = destX + shift;   // layer column
          const bayer = BAYER_4X4[destY & 3][wx & 3];
          if (destY === yFoot - sinkPx && (wx + ripplePhase) % 3 !== 0) {
            setPixel(buf, destX, destY, band.c1[0], band.c1[1], band.c1[2], 225);
          } else if (bayer > 0.35) {
            setPixel(buf, destX, destY, band.c0[0], band.c0[1], band.c0[2], 215);
          } else {
            setPixel(buf, destX, destY, r, g, b, 190);
          }
        } else {
          setPixel(buf, destX, destY, r, g, b, 255);
        }
      }
    }
    // flicker sparks / halo (outside or in transparent parts of the sprite box)
    for (const e of f.extras) setPixel(buf, xBox + ox + e.x, yBox + oy + e.y, e.r, e.g, e.b, e.a);
  }
}

// Optional procedural foreground strip (parallax PARALLAX.fg, nearer than the nearest ground row): sparse grass tufts / reeds in a dark
// shade of the bottom ground band's colours, rooted on the bottom row, tips swaying 1px. Sampled in its own layer columns, so it scrolls
// without seams; drawn only when the camera can move (worldW > view) and settings.foreground is on.
function drawForeground(buf, view, resolvedBands, tick, seed) {
  const bottom = resolvedBands.filter((b) => !b.isOverlay && b.yEndPx >= NATIVE_H - 1).pop() || resolvedBands[resolvedBands.length - 1];
  if (!bottom || !(bottom.prim === "speckle" || bottom.prim === "ripples")) return;   // grass / reeds only outdoors (no tufts on a floor grid)
  const water = bottom.prim === "ripples";
  const shade = (c, k) => [Math.round(c[0] * k), Math.round(c[1] * k), Math.round(c[2] * k)];
  const cBase = shade(bottom.c0, 0.34), cMid = shade(bottom.c0, 0.5), cTip = shade(bottom.c1, 0.62);
  const o = layerOffset(view.camX, view.par.P.fg);
  const CELL = 16, s0 = ((seed | 0) + 4242) | 0;
  const c0 = Math.floor(o / CELL) - 1, c1 = Math.floor((o + NATIVE_W) / CELL) + 1;
  for (let c = c0; c <= c1; c++) {
    if (hash2D(c, 1, s0) > (water ? 0.3 : 0.42)) continue;   // sparse clumps
    const wC = 4 + Math.floor(hash2D(c, 2, s0) * 6);
    const x0 = c * CELL + Math.floor(hash2D(c, 3, s0) * (CELL - wC));
    const hMax = (water ? 9 : 6) + Math.floor(hash2D(c, 4, s0) * (water ? 9 : 8));
    const mid = (wC - 1) / 2;
    const swayPh = Math.sin(((tick + c * 5) * 2 * Math.PI) / 12);
    for (let i = 0; i < wC; i++) {
      if (i > 0 && i < wC - 1 && hash2D(c, 10 + i, s0) < 0.25) continue;
      const e = mid > 0 ? Math.abs(i - mid) / mid : 0;                       // 0 centre .. 1 edge
      const h = Math.max(2, Math.round(hMax * (1 - 0.55 * e * e) * (0.65 + 0.35 * hash2D(c, 20 + i, s0))));
      const out = i < mid ? -1 : i > mid ? 1 : 0;                           // edge blades lean outwards
      const bx = x0 + i - o;
      for (let k = 0; k < h; k++) {
        const u = k / Math.max(1, h - 1);
        const dx = (u > 0.55 && e > 0.3 ? out : 0) + (u > 0.85 && e > 0.75 ? out : 0) + (u > 0.7 && swayPh > 0.5 ? 1 : 0);
        const col = u > 0.7 ? cTip : u > 0.3 || ((bx + k) & 1) ? cMid : cBase;
        setPixel(buf, bx + dx, NATIVE_H - 1 - k, col[0], col[1], col[2]);
      }
    }
    for (let i = -1; i <= wC; i++) setPixel(buf, x0 + i - o, NATIVE_H - 1, cBase[0], cBase[1], cBase[2]);   // root lip
  }
}

// One frame of a compiled scene into an RGBA buffer (NATIVE_W x NATIVE_H): bands -> sprites -> foreground -> weather.
// scene = { resolvedBands, sortedObjects, frame (computeFrame result), weather, seed, worldW?, camera?, surround? }; settings.animateShimmer toggles
// the water shimmer, settings.worldW / settings.camera are used when the scene does not carry them, settings.foreground adds the
// procedural foreground strip. worldW = NATIVE_W (the default) with the camera at 0 is byte-identical to the single-screen renderer.
export function drawSceneBuffer(buf, scene, tick, settings = {}) {
  const t = tick / FPS;
  const shimmer = settings.animateShimmer !== false;
  const worldW = scene.worldW || settings.worldW || NATIVE_W;
  const camera = scene.camera || settings.camera || null;
  const view = worldW > NATIVE_W || (camera && camera.x) ? makeView(makeParallax(scene.resolvedBands, worldW), camera) : null;
  // scene.floorTex (optional): a scene_floor.js plan -- declared ground / floor / wall layers drawn with their material sprite as a tiled
  // texture (settings.floorTex === false turns it off). Absent = the bands are drawn exactly as before.
  const tex = scene.floorTex && settings.floorTex !== false ? scene.floorTex : null;
  renderAllBands(buf, scene.surround ? surroundBands(scene.surround, scene.resolvedBands) : scene.resolvedBands, t, shimmer, view, tex);
  // scene.surround (optional): a scene_surround.js plan -- far row + ceiling behind, ground scatter y-sorted with the sprites, ceiling front
  // row + foreground instances in front (they replace the procedural grass strip). Absent = the renderer is unchanged.
  const sur = scene.surround || null, camX = view ? view.camX : 0;
  if (sur) drawSurroundBack(buf, sur, camX);
  renderSprites(buf, sur ? mergeSurroundItems(scene.sortedObjects, sur.ground) : scene.sortedObjects, t, shimmer, scene.frame, view);
  if (sur) drawSurroundFront(buf, sur, camX);
  if (view && settings.foreground && view.par.M > 0 && !(sur && sur.fore.length)) drawForeground(buf, view, scene.resolvedBands, tick, scene.seed ?? 1);
  drawWeather(buf, NATIVE_W, NATIVE_H, scene.weather || "clear", tick, scene.seed ?? 1, view ? layerOffset(view.camX, PARALLAX.weather) : 0);
}

// ------------------------------------------------------------------------------------------------ drag-to-move (shared by index.html and simple.html)
// Pointer position (client px) -> native scene pixels.
export function clientToNative(canvas, clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  return { nx: ((clientX - rect.left) / rect.width) * NATIVE_W, ny: ((clientY - rect.top) / rect.height) * NATIVE_H };
}

// Topmost solved sprite whose trimmed box (as drawn: shifted by its layer offset for camera x camX) contains the native point.
export function hitTestSprite(sortedObjects, nx, ny, camX = 0) {
  for (let i = sortedObjects.length - 1; i >= 0; i--) {
    const it = sortedObjects[i];
    const x0 = it.xBox - itemShift(it, camX);
    if (nx >= x0 && nx <= x0 + it.trimW && ny >= it.yBox && ny <= it.yBox + it.trimH) return it;
  }
  return null;
}
// Screen-space box of a solved sprite for camera x camX (outlines, hover).
export function screenBox(it, camX = 0) {
  return { x: it.xBox - itemShift(it, camX), y: it.yBox, w: it.trimW, h: it.trimH };
}

// Move one object to the native point (nx, ny) by editing its RAW spec entry: a root changes (x, d) (+ yFoot when it already carries one),
// a child changes its contact override (rx, ry) on the parent. offset = grab offset from the sprite's foot centre, taken at pointer-down.
// Children follow their parent automatically because the solver places them relative to it. Returns the edited field names.
// world (optional): { worldW, camX, resolvedBands } -- the scene's world / camera; nx, ny are VIEW pixels, converted to the layer of the
// object's new foot row (so a drop lands where the pointer is, whatever the parallax of that row).
export function dragObjectTo(solved, raw, nx, ny, offset = { x: 0, y: 0 }, world = null) {
  const camX = world ? world.camX || 0 : 0;
  if (solved.isChild && solved.parent) {
    nx += itemShift(solved, camX);   // into the host's layer
    const p = solved.parent;
    const newRx = ((nx - solved.trimW * 0.5 + (solved.px / 10) * solved.trimW - p.xBox) / Math.max(1, p.trimW)) * 10;
    const newRy = ((ny - solved.trimH * 0.5 + (solved.py / 10) * solved.trimH - p.yBox) / Math.max(1, p.trimH)) * 10;
    raw.rx = Number(Math.max(0, Math.min(10, newRx)).toFixed(1));
    raw.ry = Number(Math.max(0, Math.min(10, newRy)).toFixed(1));
    return ["rx", "ry"];
  }
  const band = solved.band;
  const centerPx = nx - offset.x;
  const footPx = ny - offset.y - band.sink;
  const bandTopPx = (band.yTopNorm / 10) * NATIVE_H;
  const bandSpanPx = Math.max(1, ((band.yEndNorm - band.yTopNorm) / 10) * NATIVE_H);
  let layerX = centerPx, layerW = NATIVE_W;
  if (world && (world.worldW > NATIVE_W || camX)) {
    const par = makeParallax(world.resolvedBands || [], world.worldW || NATIVE_W);
    const f = Number.isFinite(Number(raw.yFoot)) ? solved.parallax : par.objFactor(band, footPx + band.sink);
    layerX = centerPx + layerOffset(camX, f); layerW = par.layerW(f);
  }
  raw.x = Number(Math.max(0.5, Math.min(9.5, (layerX / layerW) * 10)).toFixed(1));
  raw.d = Number(Math.max(0.2, Math.min(9.8, ((footPx - bandTopPx) / bandSpanPx) * 10)).toFixed(1));
  const fields = ["x", "d"];
  if (Number.isFinite(Number(raw.yFoot))) { raw.yFoot = Math.round(footPx + band.sink); fields.push("yFoot"); }   // far-band objects carry an explicit foot row
  return fields;
}

// Wire pointer-drag onto a canvas. Hooks:
//   getObjects()          -> current solved sprites (sortedObjects)
//   getRaw(id)            -> the raw spec object to edit (or null)
//   enabled()             -> optional; false = ignore pointers (e.g. page not in edit mode)
//   onStart(item) / onMove(item, raw, fields) / onEnd(item) / onHover(item|null)
// The canvas gets touch-action:none while enabled() so touch drags do not scroll the page. Returns a detach function.
//   getWorld()            -> optional { worldW, camX, resolvedBands }: the camera the picture was drawn with (pointer -> layer coords)
export function attachSceneDrag(canvas, { getObjects, getRaw, getWorld = () => null, enabled = () => true, onStart, onMove, onEnd, onHover }) {
  let dragId = null, offset = { x: 0, y: 0 }, hover = null;
  const camOf = () => { const w = getWorld(); return w ? w.camX || 0 : 0; };
  const down = (e) => {
    if (!enabled()) return;
    const { nx, ny } = clientToNative(canvas, e.clientX, e.clientY);
    const hit = hitTestSprite(getObjects(), nx, ny, camOf());
    if (!hit) return;
    e.preventDefault();
    try { canvas.setPointerCapture(e.pointerId); } catch (_) { /* synthetic events */ }
    dragId = hit.id; hover = hit.id;
    offset = { x: nx - (hit.xBox - itemShift(hit, camOf()) + hit.trimW * 0.5), y: ny - hit.yFoot };
    if (onStart) onStart(hit);
  };
  const move = (e) => {
    if (!enabled() && dragId === null) return;
    const { nx, ny } = clientToNative(canvas, e.clientX, e.clientY);
    if (dragId !== null) {
      const solved = getObjects().find((o) => o.id === dragId), raw = getRaw(dragId);
      if (solved && raw) { const fields = dragObjectTo(solved, raw, nx, ny, offset, getWorld()); if (onMove) onMove(solved, raw, fields); }
      return;
    }
    const hit = hitTestSprite(getObjects(), nx, ny, camOf()), id = hit ? hit.id : null;
    if (id !== hover) { hover = id; canvas.style.cursor = id ? "grab" : "default"; if (onHover) onHover(hit); }
  };
  const up = () => {
    if (dragId === null) return;
    const it = getObjects().find((o) => o.id === dragId) || null;
    dragId = null;
    if (onEnd) onEnd(it);
  };
  const sync = () => { canvas.style.touchAction = enabled() ? "none" : ""; };
  canvas.addEventListener("pointerdown", down);
  canvas.addEventListener("pointermove", move);
  canvas.addEventListener("pointerup", up);
  canvas.addEventListener("pointercancel", up);
  sync();
  const api = () => { sync(); };
  api.detach = () => { canvas.removeEventListener("pointerdown", down); canvas.removeEventListener("pointermove", move); canvas.removeEventListener("pointerup", up); canvas.removeEventListener("pointercancel", up); };
  return api;   // call api() after toggling the enabled() state to refresh touch-action
}

export {
  NATIVE_W, NATIVE_H, BAYER_4X4, BASE_SCALE_BY_SIZE, maxChildToParentWidthRatio,
  hashString, mulberry32, seededStandardNormal, hash2D, valueNoise1D, hexToRgb,
  buildCrispHalfSprite, analyzeSpriteAffordances, BUILTIN_SPRITES, getActiveSprite,
  resolveBandGeometry, setPixel, renderAllBands, solveSceneLayout, renderSprites, drawForeground
};
