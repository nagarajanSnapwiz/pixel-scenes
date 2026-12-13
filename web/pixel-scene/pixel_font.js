// pixel_font.js -- a tiny 3x5 pixel font (uppercase; lowercase is drawn as uppercase) + speech / thought bubbles, drawn straight
// into an RGBA buffer at native resolution, so they scale with the scene at integer zoom and show up in captured frames.
// ES module, no DOM.
//   textWidth(text), wrapText(text, maxW) -> lines
//   drawText(buf, W, H, x, y, text, rgb)
//   drawBubble(buf, W, H, { x, y (the speaker's head top, screen px), text, kind: 'say'|'think', maxW }) -> box drawn
//   drawSubtitle(buf, W, H, text)  -> a dark strip with centred text at the bottom (used for captured GIFs)

const G = {
  A: "010 101 111 101 101", B: "110 101 110 101 110", C: "011 100 100 100 011", D: "110 101 101 101 110", E: "111 100 110 100 111",
  F: "111 100 110 100 100", G: "011 100 101 101 011", H: "101 101 111 101 101", I: "111 010 010 010 111", J: "001 001 001 101 010",
  K: "101 101 110 101 101", L: "100 100 100 100 111", M: "10001 11011 10101 10001 10001", N: "1001 1101 1011 1001 1001",
  O: "010 101 101 101 010", P: "110 101 110 100 100", Q: "010 101 101 110 011", R: "110 101 110 101 101", S: "011 100 010 001 110",
  T: "111 010 010 010 010", U: "101 101 101 101 111", V: "101 101 101 101 010", W: "10001 10001 10101 11011 10001",
  X: "101 101 010 101 101", Y: "101 101 010 010 010", Z: "111 001 010 100 111",
  0: "111 101 101 101 111", 1: "010 110 010 010 111", 2: "110 001 010 100 111", 3: "110 001 010 001 110", 4: "101 101 111 001 001",
  5: "111 100 110 001 110", 6: "011 100 111 101 111", 7: "111 001 010 010 010", 8: "111 101 111 101 111", 9: "111 101 111 001 110",
  "!": "1 1 1 0 1", "?": "110 001 010 000 010", ".": "0 0 0 0 1", ",": "00 00 00 01 10", "'": "1 1 0 0 0", '"': "101 101 000 000 000",
  "-": "000 000 111 000 000", ":": "0 1 0 1 0", ";": "00 01 00 01 10", "(": "01 10 10 10 01", ")": "10 01 01 01 10", "/": "001 001 010 100 100",
  " ": "00 00 00 00 00"
};
const GLYPHS = {};
for (const [ch, s] of Object.entries(G)) { const rows = s.split(" "); GLYPHS[ch] = { w: rows[0].length, rows }; }
const glyph = (c) => GLYPHS[c] || GLYPHS[c.toUpperCase()] || GLYPHS["?"];
const norm = (t) => String(t || "").replace(/[‘’]/g, "'").replace(/[“”]/g, '"').replace(/…/g, "...");

export const LINE_H = 6;
export function textWidth(text) {
  const t = norm(text);
  let w = 0;
  for (const c of t) w += glyph(c).w + 1;
  return Math.max(0, w - 1);
}
export function wrapText(text, maxW) {
  const words = norm(text).split(/\s+/).filter(Boolean);
  const lines = [];
  let cur = "";
  for (const w of words) {
    const nx = cur ? cur + " " + w : w;
    if (!cur || textWidth(nx) <= maxW) cur = nx;
    else { lines.push(cur); cur = w; }
  }
  if (cur) lines.push(cur);
  return lines;
}
function px(buf, W, H, x, y, r, g, b, a = 255) {
  if (x < 0 || y < 0 || x >= W || y >= H) return;
  const i = (y * W + x) * 4;
  if (a >= 255) { buf[i] = r; buf[i + 1] = g; buf[i + 2] = b; buf[i + 3] = 255; return; }
  const k = a / 255;
  buf[i] = Math.round(r * k + buf[i] * (1 - k)); buf[i + 1] = Math.round(g * k + buf[i + 1] * (1 - k)); buf[i + 2] = Math.round(b * k + buf[i + 2] * (1 - k)); buf[i + 3] = 255;
}
export function drawText(buf, W, H, x, y, text, rgb = [20, 24, 36]) {
  let cx = x;
  for (const c of norm(text)) {
    const g = glyph(c);
    for (let r = 0; r < 5; r++) for (let k = 0; k < g.w; k++) if (g.rows[r][k] === "1") px(buf, W, H, cx + k, y + r, rgb[0], rgb[1], rgb[2]);
    cx += g.w + 1;
  }
  return cx - x - 1;
}

const INK = [24, 26, 38], PAPER = [250, 248, 240];
// A rounded box (1px dark outline, corners cut) with a tail toward the speaker; kept fully inside the view.
export function drawBubble(buf, W, H, o) {
  const maxW = o.maxW || 64;
  const lines = wrapText(o.text, maxW).slice(0, 4);
  const tw = Math.max(...lines.map(textWidth), 5);
  const bw = tw + 6, bh = lines.length * LINE_H + 5;
  const tailH = o.kind === "think" ? 6 : 4;
  let bx = Math.round(o.x - bw / 2), by = Math.round(o.y - tailH - bh);
  bx = Math.max(1, Math.min(W - bw - 1, bx));
  by = Math.max(1, Math.min(H - bh - 1, by));
  const below = by + bh + tailH > o.y + 2;            // no room above: the tail would point up into the box -> tail skipped
  // fill + outline
  for (let y = by; y < by + bh; y++) for (let x = bx; x < bx + bw; x++) {
    const edgeX = x === bx || x === bx + bw - 1, edgeY = y === by || y === by + bh - 1;
    const corner = (x === bx || x === bx + bw - 1) && (y === by || y === by + bh - 1);
    if (corner) continue;
    if (edgeX || edgeY) px(buf, W, H, x, y, INK[0], INK[1], INK[2]);
    else px(buf, W, H, x, y, PAPER[0], PAPER[1], PAPER[2]);
  }
  // corner pixels rounded: the cut corners get an inner dark pixel for a smooth arc
  for (const [x, y] of [[bx + 1, by + 1], [bx + bw - 2, by + 1], [bx + 1, by + bh - 2], [bx + bw - 2, by + bh - 2]]) px(buf, W, H, x, y, INK[0], INK[1], INK[2]);
  lines.forEach((l, i) => drawText(buf, W, H, bx + 3 + Math.floor((tw - textWidth(l)) / 2), by + 3 + i * LINE_H, l, INK));
  if (!below) {
    const tx = Math.max(bx + 3, Math.min(bx + bw - 4, Math.round(o.x)));
    if (o.kind === "think") {
      // thought: two little circles stepping down toward the head
      const dots = [[tx, by + bh + 1, 1], [tx + (o.x > tx ? 1 : -1) * 2, by + bh + 4, 0]];
      for (const [cx, cy, r] of dots) {
        for (let y = -r - 1; y <= r + 1; y++) for (let x = -r - 1; x <= r + 1; x++) {
          const d = Math.abs(x) + Math.abs(y);
          if (d > r + 1) continue;
          if (d === r + 1) px(buf, W, H, cx + x, cy + y, INK[0], INK[1], INK[2]); else px(buf, W, H, cx + x, cy + y, PAPER[0], PAPER[1], PAPER[2]);
        }
      }
    } else {
      // speech: a wedge from the box's bottom edge, narrowing to a point that leans toward the speaker
      const dir = o.x >= tx ? 1 : -1;
      for (let k = 0; k < tailH; k++) {
        const y = by + bh - 1 + k;
        const xl = dir > 0 ? tx - 1 + k : tx - 2, xr = dir > 0 ? tx + 2 : tx + 1 - k;
        for (let x = Math.min(xl, xr); x <= Math.max(xl, xr); x++) {
          const ink = x === xl || x === xr || k === tailH - 1;
          px(buf, W, H, x, y, ink ? INK[0] : PAPER[0], ink ? INK[1] : PAPER[1], ink ? INK[2] : PAPER[2]);
        }
      }
    }
  }
  return { x: bx, y: by, w: bw, h: bh };
}

// subtitle strip (for exported frames): translucent dark band at the bottom, text centred, wrapped to 2 lines
export function drawSubtitle(buf, W, H, text) {
  const lines = wrapText(text, W - 8).slice(0, 2);
  if (!lines.length) return;
  const h = lines.length * LINE_H + 3;
  for (let y = H - h; y < H; y++) for (let x = 0; x < W; x++) px(buf, W, H, x, y, 10, 12, 20, 190);
  lines.forEach((l, i) => drawText(buf, W, H, Math.floor((W - textWidth(l)) / 2), H - h + 2 + i * LINE_H, l, [240, 238, 228]));
}
