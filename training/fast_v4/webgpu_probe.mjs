import http from "node:http";
import { createRequire } from "node:module"; const require = createRequire(import.meta.url); const puppeteer = require("puppeteer-core");
const srv = http.createServer((q, r) => { r.setHeader("content-type", "text/html"); r.end("<html>x</html>"); }).listen(0); await new Promise((x) => srv.on("listening", x)); const url = `http://localhost:${srv.address().port}/`;
for (const args of [[], ["--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU", "--use-angle=metal"], ["--enable-unsafe-webgpu", "--use-gl=angle", "--use-angle=metal", "--ignore-gpu-blocklist"]]) {
  const b = await puppeteer.launch({ executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", headless: true, args });
  const p = await b.newPage(); await p.goto(url);
  const r = await p.evaluate(async () => { try { if (!navigator.gpu) return "navigator.gpu undefined"; const a = await navigator.gpu.requestAdapter(); if (!a) return "no adapter"; const i = a.info || {}; return { vendor: i.vendor, arch: i.architecture, fp16: a.features.has("shader-f16") }; } catch (e) { return "err " + e; } });
  console.log(JSON.stringify(args), "->", JSON.stringify(r)); await b.close();
}
