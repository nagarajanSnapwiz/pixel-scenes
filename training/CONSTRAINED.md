# Repair pass + vocab/grammar-constrained decoding (SPEC v3 planner)

Model for the measurements: `runs/v3_lr2e-5` epoch 4 (iter 1976), merged to HF (`constrained_work/hf_v3_lr2e-5_1976`), fp32 CPU, 2 threads, greedy, batch 1,
all 398 dev items, same `eval_lib.evaluate` as `final_eval.py`. (The shipped model is `runs/smollm2-scene-v3` = lr 5e-5 epoch 4; its full dev run was
stopped on request, only a 30-item browser-parity run exists for it, see below.)

## IMPORTANT: rope_theta mismatch (found while validating HF vs mlx)
mlx-lm's llama `ModelArgs` defaults `rope_theta=10000`, and `runs/base_fp32/config.json` only has `rope_parameters.rope_theta=100000` (transformers-5 style),
so **all mlx training and mlx dev eval used rope base 10000**. HF loads the same weights with 100000 and gives different outputs.
Evidence: HF fp32 with theta 10000 reproduces `dev_preds_1976.json` exactly (398/398 identical, max logit diff 1.5e-4); with theta 100000 only 120/398 are identical
and dev scores drop (valid 0.874, obj F1 0.748, cap F1 0.556 vs 0.882 / 0.789 / 0.607).
`runs/smollm2-scene-v3/config.json` still says 100000, so any HF-side eval of it (e.g. `final_eval.py ... --device mps`) is mis-specified: set
`rope_parameters.rope_theta=10000`. The shipped ONNX (`webapp/models/smollm2-scene`) is fine: it matches HF theta=10000 (30/30 below), not 100000.
All numbers here use theta 10000 (`config.json` in `constrained_work/hf_v3_lr2e-5_1976` was edited accordingly; that dir is scratch).

## Results (dev, n=398, lr2e-5 iter 1976)
| variant | valid | obj F1 | exact-cap F1 | rel F1 | size acc | layer F1 | count acc | vocab % |
|---|---|---|---|---|---|---|---|---|
| unconstrained | 0.882 | 0.789 | 0.607 | 0.598 | 0.901 | 0.715 | 0.916 | 98.6 |
| + repair | 1.000 | 0.819 | 0.630 | 0.584 | 0.898 | 0.758 | 0.911 | 100 |
| constrained | 0.990 | 0.820 | 0.627 | 0.584 | 0.896 | 0.758 | 0.907 | 100 |
| constrained + repair | 1.000 | 0.822 | 0.628 | 0.581 | 0.896 | 0.757 | 0.907 | 100 |

- Unconstrained HF output is identical to the mlx dev preds (sanity check). Constrained changed 50/398 items.
- Remaining invalid after constraint alone: 4x `surface_obj` lint (an obj like `wall`/`river` when the surface is a layer); the grammar does not model that lint, repair fixes it.
- Repair alone makes 100% valid, but 2 items collapse to `none` (all objs had OOV head nouns) and 7 objs are dropped; with constraint 0 items collapse.
- Rel F1 drops 0.598 -> 0.584 with repair/constraint because repair/constraint remove or alter objects that rels pointed at (dropped OOV objs, dropped invalid rels, ids that were undefined); small, within noise of the labels.
- Head-noun OOV objects (head noun not in vocab): unconstrained 23 raw; repair drops 7 of them entirely and the other 16 survive only as modifier-only captions (0/15 with the gold head noun);
  constrained keeps all 23 as in-vocab objects, 6/23 hit a gold head noun.
- Size acc / count acc are flat (+-0.5 pt); the gain is validity and object recall (obj F1 +3 pt, layer F1 +4 pt from layers whose OOV words used to invalidate them).

### Latency (Python, 2 threads, machine under load from other jobs)
- Paired wall clock per item: 3.76 s unconstrained vs 3.65 s constrained (-3%, i.e. within load noise; first 100 items +0.44 s while mask cache is cold, last 100 -0.60 s).
- Isolated processor cost (replaying the 398 constrained outputs, 17,332 steps): token tables built once 0.4 s; **cold cache 287 ms/item** (5,889 distinct masks computed
  over the run), **warm cache 57 ms/item = 1.3 ms/token** (about 1.5% of the ~85 ms/token model step). Repair: 0.07 ms/item.
- Browser module (Node, q4 ONNX, 30 items, cold cache): 214 ms/item spent in the mask processor; tables build 0.65 s; wall 9.2 s vs 7.6 s/item unconstrained (machine was loaded, noisy).

### OOV remap examples (unconstrained -> constrained, gold in brackets)
aquarium: `neon aquarium` -> `neon fish tank` [glowing fish]; digger: `digger` -> `digging machine` [clam]; townhouse -> `town house` [house];
`Tyrannosaurus Rex` -> `t-rex` [t-rex, hit]; `electric transformer` -> `electric device` [electric device, hit]; `metal object` -> `metal device` [metal device, hit];
`modern dwelling` -> `modern house` [modular house, hit]; `modern skyscraper` -> `modern building`; `music instrument` -> `music`; `milker` -> `milk machine`;
`manga` -> `comic book cover` [comic book]; `natural ingredient` -> `natural herb`; `cryptocurrency` -> `smart contracting` [silver coin]; `metal dwelling` -> `drone` [drone, hit];
`baseball dugout` -> `baseball dug out`; `wallpaper` -> `wall paper`.
Full list (23 objects): `constrained_work/dev_1976_r10k/oov_head_examples.json`.

### Failure mode: the prefix trap
Because the vocab constraint is a character trie, the model keeps its first preferred tokens and only the *continuation* is forced into a vocab word, so a rare word can be completed
into an unrelated longer word that shares its prefix: **shack -> shackle** (`fishing shackle`), **lot -> lotion** (`parking lotion`), **mandala -> mandolin** (`colorful mandolin`),
**bazaar -> boulder** (`neon boulder`), `graph -> graphics`. A good remap (fish tank, t-rex, device) happens when the model's next token is already a whole in-vocab word; a bad one when a
shared prefix wins. No tables are used to avoid this (general method); mitigations if it matters: score whole-word candidates (beam over words), or prefer the model's own continuation
by lowering the weight of word-prefix tokens that are not themselves complete words.

## Browser / Node parity (shipped model `smollm2-scene-v3`, 30 dev items, ids `i*13 % 398`)
Same `scene_constraint.js` module in the worker and in Node (`webapp/pixel-scene/test_constrained_e2e.mjs`, transformers.js 3.8.1 + onnxruntime-node, `logits_processor`).
| comparison | exact match |
|---|---|
| Node fp32 ONNX constrained vs Python HF fp32 constrained (theta 10000) | **30/30 (100%)** |
| Node q4 ONNX constrained vs Python fp32 constrained | 11/30 (36.7%) |
| Node q4 ONNX unconstrained vs Python fp32 unconstrained | 10/30 (33.3%) |
| Node fp32 ONNX constrained vs Python HF constrained, theta 100000 (wrong) | 15/30 (50%) |
- The decoder port is exact: the state machine also yields identical allowed-token sets on 6,946 teacher-forced steps (Python vs JS hash of every mask), and JS `repairSceneGraph`
  equals Python `repair.py` on all 398 real dev outputs and the 54 fixture cases.
- 4-bit quantisation (q4, the browser default) changes about two thirds of the greedy outputs, constrained or not; validity of the q4 outputs: constrained 28/30, unconstrained 26/30.
  The constraint therefore helps most exactly where the shipped model is least accurate.
- Not done: a headless-Chrome run of the real worker (the Node run exercises the same constraint module and generate() hook; the worker wrapper itself was only syntax-checked and the page
  was exercised without the tuned bundle).

## What was built
- `experiments/scene_graph/repair.py` (+ `repair_cases.json` 54 shared cases, `test_repair.py`); JS mirror `repairSceneGraph(text,{vocab})` in `webapp/pixel-scene/scene_compiler.js`
  (`compileScene(string,{repair:true,vocab})` repairs first and lists the repairs as notes; the page does this on every compile; checked by `test_compiler.mjs`, all checks pass).
  Rules (general only): lowercase; fences/unknown lines dropped; header defaults; closed-set time/weather; layer roles once; OOV words dropped (last 3 / head-aware 5 kept);
  count 2..9; default size `small`; ids normalised/renamed; surface-head objs dropped or turned into a layer; invalid / undefined / duplicate rels dropped, spacing slips (`inurn`) split,
  rels to a dropped surface obj retargeted to its layer; lines reordered; no obj left -> `none`.
- `experiments/scene_graph/constrained.py` (HF `LogitsProcessor`, API documented at the top: `build_tables`, `make_logits_processor`, `Tables.allowed/advance`),
  `constrained_gen.py` (resumable greedy runner), `constrained_eval.py` (metrics), `constrained_compare.py` (parity).
  Grammar: line starts, closed sets, declared ids / layer roles (layer targets only with on/in/above/under/near), vocab words via a char trie walked jointly with a token trie
  (leading-space and multi-token words handled), `xN`, `[size]`, newlines, caption <=5 / layer <=3 words, <=8 objs, no duplicate/self rels, EOS only after >=1 obj or `none`.
  All 398 gold dev outputs pass teacher forcing; 0 dead ends in 17k generation steps.
- `webapp/pixel-scene/scene_constraint.js` (tables built once in the worker from the bundle's `tokenizer.json` + vocab; masks cached across calls), planner worker in `index.html` uses it with a
  checkbox toggle (default on, tuned planner only), falls back to unconstrained decoding with a status note if tables/tokenizer are unavailable; vocab fetched once from the mini-pixel-art HF URL.
  Works without the tuned bundle (untuned few-shot mode is untouched; repair still runs).
