# QUANT_v4 -- ONNX export + quantisation of the v4 planner (`runs/smollm2-scene-v4_ep3`) and browser wiring

## Export
- fp32: `optimum-cli export onnx --task text-generation-with-past --opset 17` (.venv-export) -> `runs/quant/v4/onnx/model.onnx` (652.5 MB), rope_theta 100000 (HF config top-level + rope_parameters).
- Parity: fp32 ONNX == HF greedy token-for-token on **30/30** dev prompts (`runs/quant/verify_v4.py`, log `runs/quant/v4/verify_v4.log`).
- Quantised with the existing `quant_build.py` recipes (same specs as `export_browser.py` RECIPES; file sizes are byte-identical to the v3r files):
  int8wo = `layers:i8,table:i8`, mix_edge8 = `block:32,edge8:2,table:q4`, q4_b32 = `block:32,table:q4`. Files: `runs/quant/v4/onnx/model_{int8wo,mix_edge8,q4_b32}.onnx`.

## Evaluation
200 fixed test items (`runs/quant/test200_v4_ids.json`: `random.Random(0).sample` of `labels_v4/test.jsonl`) + the 68 horizon probes, onnxruntime CPU (2 threads),
greedy, **v4 token-mask constraint** (`constrained_v4.SceneConstraint`, no lookahead), max 300 new tokens (`quant_eval_v4.py`, scoring `quant_score_v4.py`, raw outputs in `runs/quant/gen_v4/`).
Metrics = `eval_lib_v4` against the v4 gold (gpt-6-luna labels). Cells are raw / +`repair_v4`. "identical" = raw output string equal to the fp32 ONNX output on the same item.

| variant | size MB | valid raw | obj F1 | cap F1 | rel F1 | layer F1 | size acc | anim acc | far F1 | identical vs fp32 (test / probe) | probe far F1 | probe far-shape acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | 652.5 | 1.000 | 0.817 / 0.816 | 0.673 / 0.674 | 0.615 / 0.615 | 0.834 / 0.831 | 0.900 / 0.900 | 0.950 / 0.950 | 0.727 / 0.727 | - | 0.930 | 0.868 (n=53) |
| int8wo | 136.9 | 0.995 | 0.810 / 0.815 | 0.655 / 0.664 | 0.646 / 0.623 | 0.838 / 0.843 | 0.901 / 0.903 | 0.943 / 0.944 | 0.818 / 0.818 | 0.780 / 0.779 | 0.930 | 0.906 (n=53) |
| mix_edge8 | 86.1 | 0.995 | 0.768 / 0.767 | 0.583 / 0.581 | 0.554 / 0.554 | 0.764 / 0.761 | 0.868 / 0.867 | 0.922 / 0.922 | 0.696 / 0.696 | 0.280 / 0.118 | 0.948 | 0.891 (n=55) |
| q4_b32 | 80.1 | 1.000 | 0.774 / 0.773 | 0.591 / 0.589 | 0.576 / 0.576 | 0.754 / 0.751 | 0.883 / 0.883 | 0.930 / 0.930 | 0.600 / 0.600 | 0.300 / 0.088 | 0.891 | 0.918 (n=49) |

n = 200 test items, 68 probes: differences of 1-2 points are noise (far F1 on test has ~20 gold items; probe far shape n ~ 50). tok/s in this python harness (23.5 fp32, 10.3 int8wo, 9.7 mix_edge8, 8.3 q4_b32) is dominated by the torch mask step and overlapping jobs, not representative.

## Decision: ship **int8wo** (`model_int8wo.onnx`, 136.9 MB)
Rule: smallest file within ~1.5 points of fp32 on obj F1, layer F1 and anim acc. int8wo is -0.7 obj, +0.4 layer, -0.7 anim (all within noise; rel / far / size are not worse), and 78% of outputs are string-identical to fp32.
mix_edge8 (-5.0 obj, -7.0 layer, -2.8 anim) and q4_b32 (-4.3 obj, -8.0 layer, -2.0 anim) both miss the bar, same pattern as v3r (int8wo ~ lossless, q4 / mix clearly worse).
Not tested: WebGPU (bundle declares WASM only).

## Browser bundle
`webapp/models/smollm2-scene-v4/` (134 MB on disk): config / tokenizer files (tokenizer files copied from the v3 bundle: identical vocab and tokenisation to the HF run, chat template embedded in tokenizer_config.json as transformers.js 3.4 needs),
`onnx/model_int8.onnx` (hardlink of `runs/quant/v4/onnx/model_int8wo.onnx`; transformers.js 3.4 dtype `int8` -> `_int8` suffix, checked in the 3.4.0 source), `planner.json` = v3 test-bundle planner.json with `"spec": "v4"`, `dtype {"webgpu": [], "wasm": ["int8"]}`, `max_new_tokens` 300.
System line `Convert the scene description into a scene graph.` (verified identical to the first row of `data/scene_graph/sft_v4/train.jsonl`). Open with `index.html?planner=smollm2-scene-v4`.

## Lookahead word-beam in the browser (prefix-trap fix)
- `webapp/pixel-scene/scene_constraint.js`: new `generateLookahead` (port of `constrained_v4.generate`, width 4, max word 8 tokens, general rule, no word lists) plus the table helpers it needs; `generateConstrained(..., {lookahead:true})` delegates to it for the v4 grammar only. Hypotheses are run with `model.forward` on top of the committed KV cache (ORT never mutates inputs, so no cache cropping).
- Two small v4 grammar fixes to match Python: EOS is legal after a complete last layer word (landscape-only scenes), and the mask cache key of the `layer <role>:` literal includes "is far". v3 behaviour is unchanged (v3 masks identical to the previous module on 150 dev items / 6646 steps).
- `index.html` worker: under the existing constrained toggle, v4 specs use lookahead (falls back to token masking if it throws); the pill shows `constrained+lookahead`.
- Tests: `test_constraint_v4_parity.mjs` (JS masks == python masks at every step on 268 gold outputs, 12,846 steps, 0 mismatches; helper checks), `test_constrained_e2e_v4.mjs` (Node + transformers.js + ONNX: `--mode con|look|free`, `--compare`), python helper `dump_masks_v4.py`. Results: fp32 ONNX JS lookahead == HF python lookahead on 30/30 test items; int8 JS lookahead == python int8 token-mask output on 17/20 (differences = lookahead vs plain masking); trap prompts: "a shack by the sea" `shackle` -> `wooden crate`, "colorful mandala" `mandolin` -> `flower pattern`. On 100 test items lookahead beams fire on 11 and never change the first token (the trap is rare).

## Real-page check (headless Chrome 1 WASM thread, `verify_v4_browser.mjs`, screenshots `webapp/pixel-scene/screens/v4model_*.png`, report `v4model_report.json`)
No console / page errors; every output parses with the page's `parseSceneGraph` with 0 errors and 0 compiler warnings. **Sprites are the built-in placeholders (the m-p1 model was not loaded).** The page pill showed 5 / 7 / 7 / 5 tok/s (WASM int8, constrained+lookahead, one thread, machine shared with other jobs; the figure divides emitted tokens by wall time including the lookahead forward passes and, for prompt 1, the token-table build; 8-17 s per prompt). For reference Node + onnxruntime-node int8, 2 threads: 18 tok/s.
1. camels walking past sand dunes at dusk with a campfire -> setting desert, dusk; sky orange sky; far sand dune ~rolling; ground sand; camels (camel x2 [medium] ~patrol), fire (campfire [small] ~flicker); rel camels near fire, fire on ground.
2. a city skyline at night with a lit street lamp -> city, night; far city building ~blocky; ground road; lamp (street lamp [small] ~flicker).
3. a knight facing a dragon in front of mountains -> mountains, day; far mountain ~jagged; ground rocky ground; knight ~breathe, dragon [large] ~breathe; rel knight faces dragon, knight on ground, dragon on ground.
4. a wide desert with dunes -> landscape-only: desert; sky, far sand dune ~rolling, ground sand; 0 objs.
