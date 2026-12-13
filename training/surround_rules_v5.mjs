// Runs the renderer's keyword rules (web/pixel-scene/scene_surround.js deriveSurround, imported read-only) on scene graphs.
// usage: node surround_rules_v5.mjs in.json out.json [vocab.json]     in = [{key, setting, weather, layers:[{role, words}], objs:[{caption}]}]
// out = {key: {raw: rules without vocab filter, vocab: rules with the sprite vocab (as the page calls it)}}
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
const here = path.dirname(fileURLToPath(import.meta.url));
const mod = await import(pathToFileURL(path.resolve(here, "../web/pixel-scene/scene_surround.js")).href);
const [inp, outp, vocabp] = process.argv.slice(2);
const items = JSON.parse(fs.readFileSync(inp, "utf8"));
const vocab = vocabp ? Object.keys(JSON.parse(fs.readFileSync(vocabp, "utf8"))) : null;
const out = {};
for (const g of items) out[g.key] = { raw: mod.deriveSurround(g), vocab: vocab ? mod.deriveSurround(g, { vocab }) : null };
fs.writeFileSync(outp, JSON.stringify(out, null, 1));
console.error(`rules for ${items.length} graphs`);
