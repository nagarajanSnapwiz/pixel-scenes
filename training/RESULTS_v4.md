# SPEC v4 planner (SmolLM2-135M-Instruct fine-tune) -- RESULTS_v4

Run `smollm2-scene-v4`: v3r recipe on the v4 data. All gold labels are gpt-6-luna outputs (no human verification), so every number measures agreement with that labeller.
Eval = HF fp32 on CPU, 2 threads, `nice -n 15`, greedy, max 300 new tokens. "free" = plain greedy (batched, 8); "lookahead" = `constrained_v4.generate` (vocab/grammar token masking + whole-word lookahead beam, width 4, batch 1); "+repair" = `repair_v4`.

## 1. Training
- base `runs/base_fp32_rope` (top-level rope_theta 100000; `mlx_lm.models.llama.ModelArgs` verified to read 100000 before training), full fine-tune (106.2M of 134.5M params trainable), lr 5e-5, 3 epochs, batch 16, AdamW wd 0.01, 10% warm-up then cosine to 5%, max seq 640, seed 0, `data/scene_graph/sft_v4` (9531 train / 398 valid) = 596 iters/epoch, 1788 iters, about 30 min on the GPU (about 1 it/s, 850 tok/s, peak 11 GB), throttled (`nice -n 15 taskpolicy -b`).
- Scripts: `train_run_v4.py` (copy of `train_run.py` pointing at sft_v4; v3 untouched), `mlx_lora_shim.py` (needed because the venv has transformers 5.24.1, where `apply_chat_template` returns a BatchEncoding and plain `mlx_lm lora` crashes; the shim sets `return_dict=False`).
- Curve (mlx val loss, 25 batches): iter 1 4.477 | 596 (ep1) 0.258 | 1192 (ep2) 0.239 | 1788 (ep3) 0.243. Train loss 1.81 (iter 50) -> 0.52 (100) -> 0.31 (500) -> 0.23 (750) -> 0.156 (1788). Val loss is flat from epoch 2 to 3; the dev generation metrics (below) still improve slightly at epoch 3.
- HF conversion: `mlx_to_hf.py` on each epoch -> `runs/smollm2-scene-v4_ep{1,2,3}` (same merge recipe as v3r; `rope_theta` 100000 top-level and in `rope_parameters`). mlx vs HF greedy parity (epoch 3, 20 dev items, 300 tokens): **20/20 identical** (`v4_parity.py`, `runs/smollm2-scene-v4_ep3/parity_dev20.json`). Epochs 1 and 2 were not parity-checked separately (same code path).

## 2. Dev (398 items, v4 gold) per epoch
Selection score = obj F1 + rel F1 + layer F1 of **lookahead + repair** (sum, max 3). rel F1 here is the plain rel F1 (v4 gold is already direction-canonical, so rel_inv F1 is identical).

| epoch | mode | valid | obj F1 | rel F1 | layer F1 | anim acc | far F1 | size acc | sum |
|---|---|---|---|---|---|---|---|---|---|
| 1 | free | 0.857 | 0.771 | 0.613 | 0.714 | 0.930 | 0.625 | 0.864 | 2.099 |
| 1 | free + repair | 1.000 | 0.826 | 0.562 | 0.742 | 0.933 | 0.606 | 0.869 | 2.131 |
| 1 | lookahead | 0.990 | 0.829 | 0.575 | 0.744 | 0.935 | 0.627 | 0.872 | 2.148 |
| 1 | **lookahead + repair** | 1.000 | 0.831 | 0.575 | 0.744 | 0.935 | 0.627 | 0.872 | **2.150** |
| 2 | free | 0.907 | 0.799 | 0.614 | 0.795 | 0.953 | 0.741 | 0.879 | 2.208 |
| 2 | free + repair | 1.000 | 0.825 | 0.604 | 0.802 | 0.954 | 0.764 | 0.882 | 2.231 |
| 2 | lookahead | 0.997 | 0.826 | 0.603 | 0.802 | 0.953 | 0.764 | 0.879 | 2.232 |
| 2 | **lookahead + repair** | 1.000 | 0.828 | 0.598 | 0.802 | 0.953 | 0.764 | 0.880 | **2.229** |
| 3 | free | 0.925 | 0.813 | 0.635 | 0.797 | 0.954 | 0.769 | 0.897 | 2.245 |
| 3 | free + repair | 1.000 | 0.828 | 0.627 | 0.804 | 0.954 | 0.769 | 0.899 | 2.259 |
| 3 | lookahead | 1.000 | 0.837 | 0.623 | 0.804 | 0.953 | 0.769 | 0.895 | 2.264 |
| 3 | **lookahead + repair** | 1.000 | 0.837 | 0.623 | 0.804 | 0.953 | 0.769 | 0.895 | **2.264** |

**Picked: epoch 3** (`runs/smollm2-scene-v4_ep3`), best by the primary score in every mode (2.264 vs 2.229 vs 2.150) and also the best raw/free numbers. Epochs 2 and 3 are within about 0.03 of each other: single seed, so a small margin. Full dev metrics: `runs/v4_ep{1,2,3}_{free,lookahead}_dev/metrics.json`.

## 3. Test (594 items, v4 gold), epoch 3
| metric | free | free + repair | lookahead | lookahead + repair |
|---|---|---|---|---|
| valid | 0.884 | 1.000 | 0.998 | 1.000 |
| none P / R | 0.667 / 0.692 | 0.643 / 0.692 | 0.667 / 0.692 | 0.667 / 0.692 |
| obj F1 | 0.782 | 0.817 | 0.818 | 0.818 |
| cap F1 | 0.630 | 0.656 | 0.657 | 0.658 |
| count acc | 0.923 | 0.920 | 0.918 | 0.918 |
| size acc | 0.881 | 0.881 | 0.881 | 0.881 |
| rel F1 (dir-normalised = plain) | 0.637 | 0.627 | 0.615 | 0.615 |
| layer F1 | 0.777 | 0.810 | 0.811 | 0.810 |
| vocab % | 0.980 | 1.000 | 1.000 | 1.000 |
| anim acc (matched objs) | 0.953 | 0.954 | 0.954 | 0.954 |
| anim `~none` P / R | 0.985 / 0.976 | 0.984 / 0.979 | 0.984 / 0.979 | 0.984 / 0.979 |
| far P / R / F1 | 0.81 / 0.71 / 0.756 | 0.81 / 0.71 / 0.756 | 0.795 / 0.729 / 0.761 | 0.795 / 0.729 / 0.761 |
| far shape acc (n) | 0.941 (34) | 0.941 (34) | 0.943 (35) | 0.943 (35) |
| faces P / R (n gold = 12) | 0.214 / 0.250 | 0.267 / 0.333 | 0.235 / 0.333 | 0.235 / 0.333 |
| on-far P / R (n gold = 2) | 0.50 / 0.50 | 0.50 / 0.50 | 0.50 / 0.50 | 0.50 / 0.50 |
| landscape-only ok (n = 9) | 0.333 | 0.333 | 0.333 | 0.333 |

Per-class anim (lookahead + repair; P / R, n gold): none 0.984 / 0.979 (514), breathe 0.967 / 0.951 (366), sway 0.917 / 0.957 (46), patrol 0.692 / 0.783 (46), flicker 0.842 / 0.842 (19), bob 0.625 / 0.714 (7).
Perfect items (exact normalised match, no failure category) with lookahead: 121 / 594. Failure categories (items, lookahead raw, an item can be in several): caption differs 177, missing object 168, extra object 161, wrong size 107, wrong relation/direction 79, wrong count 73, extra relation 71, extra layer 66 (far 9), missing relation 51, wrong anim 44, missing layer 41 (far 13), time/weather 9, none: pred none vs gold drawable 9 and the reverse 8, wrong far shape 2.
Caveats: faces, on-far, landscape-only and bob have tiny test support (12 / 2 / 9 / 7 gold instances), so those numbers are very noisy; time/setting/`none` are all based on gpt-6-luna labels.

## 4. v4 vs v3r on the SAME 594 test prompts (shared metrics only; approximate)
v3r = `runs/smollm2-scene-v3r` (v3 prompt/format), generated fresh with free greedy and with the v3 `constrained.py` token-masking (no lookahead in v3) on the 594 v4 test prompts, plus `repair.py`; scored with `eval_lib` against the **v4 gold** (`v3r_on_v4.py`; gold parsed with the v4 validator, anim / shape / faces ignored). Pre-existing `runs/ft_v3r_test` covered only 591 of the 594 ids and no constrained mode, so I regenerated (sanity: v3r free valid 0.882 here vs 0.883 in RESULTS section 9). `valid` for v3r is v3-format validity; for v4 it is v4 validity (different formats). The 9 landscape-only gold items cannot be matched by v3r (never emits 0 objs); excluding them changes v3r numbers by under 0.006 (see json).

| metric | v3r free | v4 free | v3r free+repair | v4 free+repair | v3r con+repair | v4 lookahead+repair |
|---|---|---|---|---|---|---|
| valid | 0.882 | 0.884 | 1.000 | 1.000 | 1.000 | 1.000 |
| obj F1 | 0.779 | 0.782 | 0.809 | 0.817 | 0.808 | 0.818 |
| cap F1 | 0.616 | 0.630 | 0.635 | 0.656 | 0.635 | 0.658 |
| rel F1 (dir-norm) | 0.585 | 0.637 | 0.569 | 0.627 | 0.567 | 0.615 |
| layer F1 | 0.743 | 0.777 | 0.759 | 0.810 | 0.759 | 0.810 |
| size acc | 0.840 | 0.881 | 0.837 | 0.881 | 0.836 | 0.881 |
| none P / R | 0.733 / 0.423 | 0.667 / 0.692 | 0.733 / 0.423 | 0.643 / 0.692 | 0.733 / 0.423 | 0.667 / 0.692 |
| count acc | 0.904 | 0.923 | 0.899 | 0.920 | 0.898 | 0.918 |

(v3r con raw: valid 0.995, obj 0.807, rel 0.568, layer 0.760.) **No regression on any shared metric except none precision (0.733 -> 0.667; n_gold_none = 26 so one or two items), while none recall rises 0.42 -> 0.69.** v4 is ahead on rel F1 (+0.05), layer F1 (+0.05), size acc (+0.04) and slightly on obj / cap F1. Part of the gain is a labelling difference (v4 gold is the v4 labeller's output, e.g. the far layer and canonical direction, which v3r was not trained for, so v3r layer / rel scores are if anything understated). Treat all deltas as indicative.

## 5. Horizon probe (68 prompts, `data/scene_graph/labels_v4/probe.jsonl`, epoch 3)
| | free raw | free + repair | lookahead raw | lookahead + repair |
|---|---|---|---|---|
| valid | 0.838 | 1.000 | 0.971 | 1.000 |
| far rate (pred has `layer far`) | 0.721 | 0.779 | 0.779 | 0.779 |
| far P / R / F1 vs gold | 1.00 / 0.803 / 0.891 | 1.00 / 0.869 / 0.930 | 1.00 / 0.869 / 0.930 | 1.00 / 0.869 / 0.930 |
| far shape acc (n) | 0.878 (49) | 0.868 (53) | 0.868 (53) | 0.868 (53) |
| `rel X on far` P / R (gold n = 3) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| obj F1 / anim acc | 0.772 / 0.940 | 0.800 / 0.930 | 0.795 / 0.931 | 0.802 / 0.931 |

Predicted far shapes (lookahead): rolling 17, blocky 14, jagged 11, spiky 8, flat 3; far words: city building 11, hill 9, mountain 8, tree 3, sand dune 3, horizon 3, snowy mountain 2, forest 2. The layer is emitted reliably and with no false positives (P = 1.00); recall 0.87 (8 of 61 gold far layers missed). The weak point is `rel X on far`: the model emits it on only about 6% of its far scenes, and in the probe it never matches gold (it adds spurious `on far` rels, e.g. trees / clock+sign, where gold has none, and misses the gold ones). Gold has very few `on far` rels (2 in test, 3 in probe), so this relation is barely learnable from the current training data.

## 6. Speed (epoch 3, CPU 2 threads, nice 15, batch 1, fp32, first 50 test items, mean 45 new tokens per item)
| decoding | tok/s | s / item |
|---|---|---|
| free greedy (HF generate) | 125 | 0.37 |
| token masking only (logits processor) | 109 | 0.42 |
| lookahead (`generate`, KV cache, width 4) | 112 | 0.40 |

Lookahead costs about 10% throughput versus free decoding, and is as fast as the plain masking processor (the custom loop has less overhead). Whole-test wall times: free batched (8) 116 s, lookahead 278 s for 594 items. (Throttled machine; another agent was running CPU ONNX jobs, so absolute numbers are pessimistic.)

## 7. Twelve sample outputs (epoch 3, lookahead + repair; "P" = prediction)
All taken from `runs/v4_ep3_lookahead_test/preds.jsonl` (test) and `runs/v4_ep3_lookahead_probe/preds.jsonl` (probe). Selected by hand by category, 9 correct or near-correct then 3 failures; not random.

1. Horizon (probe): "...two bears in the water roaring. In the background rock visible and mountain visible..." -> `layer far: mountain ~jagged`, `layer water`, `obj bears: bear x2 [medium] ~patrol`, `obj rock`, `rel bears in water`, `rel rock on far`. Far layer and shape correct (gold the same); extra `rel rock on far` and `~patrol` vs gold `~breathe`.
2. Distance (probe): "A large clock and sign amongst a city skyline waterfront." -> `layer sky`, `layer far: city building ~blocky`, `layer water`, clock [medium] ~none, sign [small] ~none, `rel clock on far`, `rel sign on far`. Skyline correctly a far layer, not an obj; gold has no `on far` here and size [large] for the clock.
3. Motion (test): "An elephant with tusks walking with a wet trunk." -> `obj elephant: elephant with tusks [large] ~patrol`. Exact match of gold.
4. Motion (test): "ninja warrior fighting a samurai" -> `obj ninja [small] ~patrol`, `obj samurai [small] ~patrol`, `rel ninja faces samurai` (relation exact; gold anim is `breathe`, so a motion verb the labeller did not treat as moving).
5. Faces (test): "photo, several cats looking at donuts" -> `obj cats: cat x5 [tiny] ~breathe`, `obj donuts: donut x5 [tiny] ~none`, `rel cats faces donuts` (gold identical except x3).
6. Faces (test): "boy looks sad at the earth global warming" -> `obj boy: sad boy [small] ~breathe`, `obj earth: earth [huge] ~none`, `rel boy faces earth` (gold: earth globe [tiny]).
7. Landscape-only (test): "bedroom, 8 foot wide, 15 feet long" -> `setting: bedroom`, `layer wall: wall`, `layer floor: floor`, no objs. Exact match.
8. None (test): "brain and psi neuropsychology symbol" -> `none`. Exact match.
9. Flicker (test): "a lamp behind a frog" -> `obj lamp: lamp [small] ~flicker`, `obj frog: frog [tiny] ~breathe`, `rel lamp behind frog`. Exact match (canonical direction).
10. FAILURE, landscape-only invents an object: "a professional photo of a sunset behind the grand canyon" -> P adds `obj sun: setting sun [huge] ~none` (gold: layers only: sky + `layer far: canyon ~jagged`). Reason: the sun is stated in the text, but the labeller treats it as sky colour; only 3 of 9 landscape-only gold items are reproduced (`landscape_ok` = 0.33).
11. FAILURE, `faces` target dropped: "A photo of someone watching TV with their dog." -> P has person, dog, `rel person faces dog`, but no `tv` object (gold: person, dog, tv, `rel person near dog`, `rel person faces tv`). Reason: the TV is an implicit object, and the model picked the nearest overt object as the `faces` target. Faces P / R is 0.24 / 0.33 on 12 gold rels.
12. FAILURE, missed far / `on far`: "12 years old kid looking towards new toyota hilux car in backyard garden face to face with car far wiev" -> P: ground layer, child, car, `rel child faces car`; gold has `layer far: horizon ~flat` and `rel car on far`, plus the sky layer. Reason: "far wiev" (typo) is a distance cue the model did not pick up, a typical `on far` miss.

## 8. Recommendation
**Ship v4 epoch 3** (`runs/smollm2-scene-v4_ep3`) with lookahead decoding + `repair_v4` (valid 100%, obj F1 0.818, layer F1 0.810, rel F1 0.615, anim acc 0.954, far F1 0.76). It does not regress on any shared metric versus v3r except none precision (26 gold-none items), and adds animation (0.95) and a far layer (P 0.80-1.00, R 0.73-0.87). Notes for the next step:
- rel F1 is the weakest score and is slightly lower with constrained decoding (0.615) than free (0.637, raw); layer / obj are higher with lookahead. For shipping, lookahead is preferable because it guarantees validity without repair-induced rel deletion (valid 0.998 raw).
- `faces` (R about 0.33) and `rel X on far` (about 0.5 on 2 test items; 0 on probe) are weak and sparsely labelled; do not rely on them yet. Ship them as soft hints in the compiler.
- Epoch 2 is about equal; the 0.03 margin is within single-seed noise. I did not train other seeds, other lrs or more epochs (val loss was flat from epoch 2 to 3, so more epochs are unlikely to help).
- No ONNX export and no webapp changes were made.

## 9. Files
`train_run_v4.py`, `mlx_lora_shim.py`, `v4_parity.py`, `v3r_on_v4.py`, `v4_speed.py`, `run_v4_dev.sh`, `run_v4_test.sh`; runs: `runs/smollm2-scene-v4/` (adapters, train.log, config.yaml), `runs/smollm2-scene-v4_ep{1,2,3}/` (HF), `runs/v4_ep{1,2,3}_{free,lookahead}_dev/`, `runs/v4_ep3_{free,lookahead}_{test,probe}/`, `runs/v3r_on_v4_test/{preds.jsonl,metrics.json}`, `runs/v4_ep3_speed.json`.
