// builds prompts20.json (+ prompts_all.json for the accuracy gate) with the SAME tokenizer + chat template as the page (transformers.js 3.4.0)
import { AutoTokenizer, env } from "@huggingface/transformers";
import fs from "node:fs";
const ROOT = new URL("../../..", import.meta.url).pathname;
const BUNDLE = ROOT + "webapp/models/smollm2-scene-v4";
env.allowRemoteModels = false; env.allowLocalModels = true; env.localModelPath = "";
const tok = await AutoTokenizer.from_pretrained("../../../webapp/models/smollm2-scene-v4");
const sys = JSON.parse(fs.readFileSync(BUNDLE + "/planner.json")).system;
const rd = (p) => fs.readFileSync(p, "utf8").trim().split("\n").map((l) => JSON.parse(l));
const test = rd(ROOT + "data/scene_graph/labels_v4/test.jsonl");
const byid = Object.fromEntries(test.map((r) => [r.id, r]));
const ids200 = JSON.parse(fs.readFileSync(ROOT + "experiments/scene_graph/runs/quant/test200_v4_ids.json"));
const probe = rd(ROOT + "data/scene_graph/labels_v4/probe.jsonl");
const dev = rd(ROOT + "data/scene_graph/labels_v4/dev.jsonl");
const enc = (input) => {
  const o = tok.apply_chat_template([{ role: "system", content: sys }, { role: "user", content: input }], { add_generation_prompt: true, return_dict: true });
  return Array.from(o.input_ids.data, Number);
};
const mk = (r, set) => ({ id: r.id, set, input: r.input, ids: enc(r.input) });
const t200 = ids200.map((i) => mk(byid[i], "test200"));
const pr = probe.map((r) => mk(r, "probe"));
fs.writeFileSync("prompts20.json", JSON.stringify(t200.slice(0, 20)));
fs.writeFileSync("prompts_gate.json", JSON.stringify([...t200, ...pr]));
fs.writeFileSync("prompts_all.json", JSON.stringify([...test.map((r) => mk(r, "test")), ...dev.map((r) => mk(r, "dev"))]));
console.log(t200.length, pr.length, test.length, "prompt len", t200.slice(0, 20).map((p) => p.ids.length).join(","));
console.log(tok.decode(t200[0].ids));
