# Scene-graph planner: SmolLM2-135M-Instruct fine-tune -- RESULTS (final, SPEC v3)

Everything below was run end to end: labelling (SPEC v2, then a SPEC v3 size pass), labeller sanity checks, SFT of two v3 runs + one earlier v2 run, dev selection, frozen-test
evaluation, ONNX export and a parity check. All gold labels are gpt-6-luna outputs (no human verification), so every number measures agreement with that labeller.

> **Update (RoPE fix, section 9):** the mlx training/dev numbers in sections 3-4 ran at rope_theta 10000, while the HF-side test numbers in section 5 and the parity in section 6 loaded the weights at 100000 (mismatched). Corrected test numbers and a retrained model (`runs/smollm2-scene-v3r`) are in section 9.

## Compute throttling note
Mid-run the user reported the Mac as sluggish. From then on every heavy job ran serially (one at a time) with `nice -n 15 taskpolicy -b`, `OMP_NUM_THREADS=2`, no headless Chrome.
This made everything slower (a 6-epoch run took about 1 h) and **the CPU speed numbers below (2 threads, background QoS) are pessimistic**. Earlier, three parallel mlx training runs were launched at once;
two died with Metal out-of-memory in the first minutes (no results). A later attempt to benchmark two parallel trainings also hit OOM (reported by the orchestrator); no parallel jobs after that.

## 1. Labelling (gpt-6-luna, SPEC v2, prompt `spec2-a`, reasoning effort low, batches of 5, one automatic vocab-repair round)
v2 changes: `validate.py` now enforces id regex `[a-z][a-z0-9_]{0,11}`, layer text 1-3 words, layer-role rel targets (only on/in/above/under/near, role must be
declared), plus a best-effort lint (WordNet based, no hand lists of synonyms): large surface as obj (`surface_obj`), worn item as separate obj related to a person
(`worn_obj`). The prompt gained the v2 rules and 2 new examples (logo/sticker + subject; worn items + layer target rel). Lint errors go to the same repair round as OOV words.

60-item pilot re-run (same first 60 pilot items): v1 pilot outputs checked with the v2 validator: 57/60 valid (1 surface_obj, 1 worn_obj, 1 oov);
v2 labeller: 44/60 valid on first pass, **60/60 after repair**, 0 lint errors on the first pass; mixed logo/sticker request with a drawable subject
(`sticker ... golden retriever`) now labelled with the subject. (`run_v2_check.py`)

| split | items | valid (kept) | dropped after repair |
|---|---|---|---|
| train | 8000 | 7896 | 104 |
| dev | 400 | 398 | 2 |
| test | 600 | 597 | 3 |

Per source, kept / total (and `none` outputs):
- train: pickapic 3148/3200 (121 none), pickapic_raw 1186/1200 (163 none), coco 1591/1600 (1), localized_narratives 1176/1200 (0), partiprompts 347/350 (8), vg_relationships 248/250 (5), t2i_compbench 100/100, t2i_compbench_spatial 100/100
- dev: coco 90/90, pickapic 119/120, pickapic_raw 39/40, partiprompts 20/20, vg_relationships 20/20, localized_narratives 60/60, t2i_compbench_spatial 50/50
- test: pickapic 198/200, pickapic_raw 60/60, coco 140/140, localized_narratives 69/70, partiprompts 40/40, t2i_compbench_spatial 90/90

Dropped items are listed in `data/scene_graph/labels/<split>_dropped.jsonl`. Labels: `data/scene_graph/labels/{train,dev,test}.jsonl`; summary `label_summary.json`.

Tokens / cost (full run, first pass + repairs; per-item usage = batch usage split equally): input 6.21M tokens (5.50M cached), output 1.10M (0.55M reasoning).
**ASSUMED prices** (no price from the API): $0.25/M input, $0.025/M cached input, $2.0/M output -> about **$2.51** for the 9000 items (+$0.02 for the 60-item re-check, +$0.06 pilot).
Treat the dollar figure as an estimate; the token counts are measured (`data/scene_graph/cache/usage.jsonl`).

## 1b. SPEC v3 size pass (all splits)
`validate.py` is now v3: every obj line must end with `[tiny|small|medium|large|huge]` (after `xN`); codes `size_missing` / `size_bad`; `validate(text, require_size=False)` still accepts v2.
`eval_lib.py` adds `size_acc` (exact) and `size_within1` over head-noun-matched objects (a missing/invalid predicted size counts as wrong). `LABELS_DIR`/`SFT_DIR` env vars select the label set (default v3).
`label_size.py` (gpt-6-luna only, key from .env, disk cache): for each kept v2 label the model gets the original input + the v2 graph + the SPEC v3 size rules and must return the same graph with only sizes added.
Verification is programmatic (strip sizes -> must equal the v2 text exactly, and the result must pass the v3 validator); one retry with the diff quoted; then drop.
Result: **test 597/597, dev 398/398, train 7896/7896 kept, 0 dropped** (2 train items needed the retry). `none` outputs are copied without an API call.
Tokens 1,860,843 in / 781,970 out (306,178 reasoning; no cache hits), **about $2.03** at the same assumed prices (labeller total so far about $4.5).
Labels: `data/scene_graph/labels_v3/{train,dev,test}.jsonl` (`output_v2` keeps the v2 text). SFT data rebuilt as `data/scene_graph/sft_v3/` (same splits, same system line
`Convert the scene description into a scene graph.`, which does not describe the format, so unchanged). Mean 94 tokens/example.

Size distribution of obj lines per source (all splits pooled):

| source | tiny | small | medium | large | huge |
|---|---|---|---|---|---|
| coco | 26% | 44% | 21% | 9% | 0% | (n=3895)
| localized_narratives | 26% | 43% | 24% | 6% | 0% | (n=5970)
| partiprompts | 31% | 34% | 17% | 11% | 6% | (n=663)
| pickapic | 27% | 47% | 14% | 8% | 4% | (n=7121)
| pickapic_raw | 28% | 46% | 12% | 9% | 4% | (n=2021)
| t2i_compbench | 49% | 29% | 17% | 4% | 0% | (n=211)
| t2i_compbench_spatial | 36% | 40% | 20% | 4% | 0% | (n=480)
| vg_relationships | 29% | 44% | 17% | 9% | 1% | (n=397)

Caveat: sizes are one LLM pass with no human check; the distribution is skewed to tiny/small (cats, dogs, people), and similar animals are not always classed consistently (e.g. cow [medium] vs pig [small]).

## 2. Labeller sanity checks (no human verification available)
(a) **T2I-CompBench spatial** (gold derived by regex from the template `a X <relation phrase> a Y`, `t2i_gold.py`; accepted relation sets, inverse direction accepted
via the inverse relation; `hidden by` = behind; `on the top of` = on|above; `on side of`/`next to`/`near` = next_to|near):

| split | n | both objects found | relation agrees (of all items) | relation agrees given both objects |
|---|---|---|---|---|
| test | 90 | 95.6% | **90.0%** | 94.2% |
| dev | 50 | 96.0% | 96.0% | 100% |
| train | 100 | 95.0% | 92.0% | 96.8% |

Object F1 vs template gold 0.975-0.98. Weak phrase: `on the bottom of` (test 4/9, train 3/5); `on side of` 2/3. These are the numbers that bound how much the T2I part
of the test metrics can be trusted: roughly 90-95% agreement, not 100%. (`sanity_t2i.py`, `labels/sanity_t2i.json`)

(b) **Visual Genome human predicates** (VG relationships.json + image_data.json for the COCO-id mapping; free-text predicates mapped to our 13 classes by keywords, approximate;
unmappable predicates such as has/wearing/of excluded; `sanity_vg.py`, `labels/sanity_vg.json`):
- vg_relationships phrase items (train+dev, n=268; 156 have a mappable predicate): the labeller emits a relation between the two nouns in 78/156 (50%); **when it does, the class matches the human predicate 70/78 = 90%** (near/next_to merged).
  The other half is mostly nouns folded away (worn/part-of phrases such as `man wearing hat`) rather than disagreement: 69 of the 78 misses have a noun not present in the output.
- COCO / Localized-Narratives items whose image is also in VG (1350 images, 1364 items across all splits; test 96 items, dev 75): of 1952 labeller relations, 320 (16%) fall on a noun pair VG annotates with a mappable predicate;
  **73% (235/320) match the human class exactly, 87% (277/320) match at the coarse family level** (contact/in/under/proximity). Test subset only: 14/22 exact, 20/22 family (tiny n).
  Conversely, of 508 VG noun pairs where both nouns are in the labeller's objs, the labeller has any relation for 347 (68%).
Interpretation: relation labels are right about 75-90% of the time where a human reference exists, and the labeller omits many relations a human annotator would draw. Relation F1 against these labels should be read with +-10-25 points of label noise; object-level metrics are more trustworthy than relation-level ones.

## 3. Training setup
Chat SFT, system line `Convert the scene description into a scene graph.` (fixed, identical at train and test time; it does not describe the format, so SPEC v3 did not change it), user = description,
assistant = scene graph; loss on assistant tokens only (`--mask-prompt`). v3 data: `data/scene_graph/sft_v3/{train,valid}.jsonl` = 7896 train / 398 valid, mean 94 tokens/example.
mlx-lm 0.32 full fine-tune (`fine_tune_type: full`: all 30 transformer blocks = 106M of 134.5M params trained; mlx-lm keeps the tied embedding matrix and final norm frozen), fp32 weights,
AdamW wd 0.01, batch 16 (494 iters/epoch), 10% warm-up then cosine to 5% of peak, max seq 640, seed 0, a checkpoint per epoch. Runs (all in `runs/`):
- `lr2e-5` : SPEC v2 data, lr 2e-5, 4 epochs (the earlier interim run; kept as the v2 comparison model, epoch 4 = `v2_lr2e-5_ep4`).
- `v3_lr2e-5`: SPEC v3 data, lr 2e-5, 6 epochs.
- `v3_lr5e-5`: SPEC v3 data, lr 5e-5, 6 epochs (triggered by the pre-agreed rule: dev `valid` < 0.9 for lr 2e-5). Final train loss 0.05 (vs 0.2 at 2e-5).
Not done: LoRA comparison; lr 1e-4 (the parallel run OOM-ed). Selection score = mean(valid, obj F1, direction-normalised rel F1, layer F1) on the 398 dev items.

## 4. Dev results (SPEC v3 labels, greedy decoding)
Columns: valid (full v3 validator incl. vocab), grammar-parse ok, none P/R (only 8 gold-`none` dev items: very noisy), object F1 (head-noun matched), exact-caption F1, count acc, size acc exact / within one class (matched objects), rel F1 (direction-normalised, matched pairs), layer-role F1, caption words in vocab, selection score.

**v3_lr2e-5**

| iter | valid | parse ok | none P / R | obj F1 | exact-cap F1 | count acc | size acc / <=1 | rel F1 | layer F1 | vocab | select |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 494 | 0.817 | 0.927 | 1.00 / 0.12 | 0.733 | 0.539 | 0.903 | 0.872 / 0.985 | 0.450 | 0.657 | 0.977 | 0.664 |
| 988 | 0.804 | 0.917 | 1.00 / 0.12 | 0.732 | 0.554 | 0.905 | 0.894 / 0.987 | 0.530 | 0.694 | 0.975 | 0.690 |
| 1482 | 0.867 | 0.925 | 0.67 / 0.25 | 0.763 | 0.586 | 0.913 | 0.899 / 0.992 | 0.567 | 0.703 | 0.987 | 0.725 |
| 1976 | 0.882 | 0.947 | 0.33 / 0.25 | 0.789 | 0.607 | 0.916 | 0.901 / 0.993 | 0.608 | 0.715 | 0.986 | 0.749 |
| 2470 | 0.874 | 0.927 | 0.40 / 0.50 | 0.775 | 0.592 | 0.910 | 0.903 / 0.989 | 0.610 | 0.692 | 0.987 | 0.738 |
| 2964 | 0.859 | 0.917 | 0.40 / 0.50 | 0.753 | 0.588 | 0.925 | 0.903 / 0.994 | 0.633 | 0.686 | 0.986 | 0.733 |

**v3_lr5e-5**

| iter | valid | parse ok | none P / R | obj F1 | exact-cap F1 | count acc | size acc / <=1 | rel F1 | layer F1 | vocab | select |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 494 | 0.869 | 0.935 | 1.00 / 0.12 | 0.762 | 0.577 | 0.911 | 0.886 / 0.992 | 0.549 | 0.677 | 0.985 | 0.714 |
| 988 | 0.832 | 0.912 | 0.50 / 0.25 | 0.745 | 0.573 | 0.922 | 0.903 / 0.988 | 0.585 | 0.685 | 0.982 | 0.712 |
| 1482 | 0.897 | 0.955 | 0.40 / 0.25 | 0.775 | 0.590 | 0.931 | 0.881 / 0.989 | 0.653 | 0.756 | 0.986 | 0.770 |
| 1976 | 0.892 | 0.947 | 0.50 / 0.50 | 0.783 | 0.606 | 0.931 | 0.888 / 0.988 | 0.663 | 0.745 | 0.987 | 0.771 |
| 2470 | 0.892 | 0.957 | 0.40 / 0.50 | 0.777 | 0.593 | 0.935 | 0.888 / 0.989 | 0.681 | 0.729 | 0.984 | 0.770 |
| 2964 | 0.887 | 0.945 | 0.40 / 0.50 | 0.793 | 0.611 | 0.919 | 0.893 / 0.993 | 0.659 | 0.737 | 0.988 | 0.769 |

lr 5e-5 is better than 2e-5 at every epoch >= 3 (select 0.77 vs 0.73-0.75). Within the lr 5e-5 run epochs 3-6 are tied on `select` (0.769-0.771; differences are well inside dev noise, obj F1 and rel F1 keep creeping up
slightly while valid/layer F1 drift). **Selected: `v3_lr5e-5`, iter 1976 (epoch 4)** by the highest `select`; it is a coin-flip against epochs 3, 5, 6. `valid` never reaches 0.9 on dev (0.89 at best): the main cause is out-of-vocab words (about 5-6% of outputs), not structure.
Untuned few-shot baseline on dev (earlier, v2 format): valid 0.146, obj F1 0.150 (see test table for the v3 baseline).
Selected checkpoint merged to HF format: `experiments/scene_graph/runs/smollm2-scene-v3/` (fp32 safetensors + config + tokenizer).

## 5. Frozen test results (597 labelled test items; greedy; gold = gpt-6-luna labels)
Generation with the HF checkpoint (torch, MPS, batch 16, max 300 new tokens). Metrics as in section 4; rel F1 here is strict direction over matched pairs. Parity of the ONNX export is in section 6.

| model | valid | none P / R | obj F1 | exact-cap F1 | count acc | size acc / <=1 | rel F1 | layer F1 | vocab |
|---|---|---|---|---|---|---|---|---|---|
| **fine-tuned v3 (lr 5e-5, ep 4)** | 0.883 | 0.67 / 0.55 | 0.738 | 0.580 | 0.927 | 0.917 / 0.990 | 0.629 | 0.760 | 0.981 |
| fine-tuned v2 (lr 2e-5, ep 4; no sizes, v2 gold, v2 validator) | 0.839 | 0.62 / 0.23 | 0.716 | 0.555 | 0.918 | n/a | 0.611 | 0.714 | 0.977 |
| untuned SmolLM2-135M-Instruct, 6-shot, v3 format | 0.132 | 0.00 / 0.00 | 0.118 | 0.085 | 0.905 | 0.357 / 0.881 | 0.047 | 0.045 | 0.951 |

(the untuned model's size accuracy is computed on the few objects it gets right and is not meaningful; it is 13% valid, never emits `none`, and loops until the token limit in most items.)
Other test numbers for the v3 model: grammar-parse ok 0.946; out-of-vocab failures 6.0% of outputs; lint failures 0.3%;
`none` predicted 18 times vs 22 gold; rel precision/recall 0.69/0.58
(`rel_inv` direction-normalised F1 0.644; strict "all relations incl. unmatched endpoints" F1 0.409); layer-word F1 0.617;
setting-string accuracy 0.795; perfect items (no failure category at all) 127/597.
Size is the easy part (91.7% exact, 99% within one class), though the size labels themselves are one LLM pass.

### per-source (fine-tuned v3, test)

| source | n | valid | none_P | none_R | obj_F1 | cap_F1 | count_acc | size_acc | rel_F1 | layer_F1 | vocab_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pickapic_raw | 60 | 0.867 | 0.700 | 0.700 | 0.642 | 0.383 | 0.942 | 0.962 | 0.414 | 0.754 | 0.975 |
| localized_narratives | 69 | 0.667 | 0.000 | 0.000 | 0.611 | 0.542 | 0.875 | 0.905 | 0.437 | 0.751 | 0.987 |
| t2i_compbench_spatial | 90 | 1.000 | 0.000 | 0.000 | 0.997 | 0.981 | 1.000 | 0.922 | 0.820 | 0.000 | 1.000 |
| pickapic | 198 | 0.859 | 0.625 | 0.417 | 0.620 | 0.341 | 0.906 | 0.892 | 0.514 | 0.727 | 0.965 |
| coco | 140 | 0.943 | 0.000 | 0.000 | 0.854 | 0.739 | 0.911 | 0.928 | 0.650 | 0.809 | 0.994 |
| partiprompts | 40 | 0.925 | 0.000 | 0.000 | 0.806 | 0.468 | 0.980 | 0.940 | 0.774 | 0.757 | 0.986 |
| ALL | 597 | 0.883 | 0.667 | 0.545 | 0.738 | 0.580 | 0.927 | 0.917 | 0.629 | 0.760 | 0.981 |

### Baseline (ii): the labeller itself vs the T2I-CompBench template gold (test, n=90)
| | obj F1 | rel F1 (strict dir) | rel F1 (direction-normalised) | relation agrees with accepted set |
|---|---|---|---|---|
| labeller (gpt-6-luna) | 0.978 | 0.884 | 0.907 | 90.0% |
| fine-tuned v3 | 0.975 | 0.812 | 0.871 | - |
| fine-tuned v2 | 0.975 | 0.800 | 0.812 | - |
| untuned 6-shot | 0.330 | 0.065 | 0.065 | - |
Template gold has one canonical relation, so strict-direction F1 undercounts (the labeller writes `X in_front_of Y` for `Y behind X`, which is correct); the fine-tuned model learned the labeller's style and is close to the labeller on this (templated, easy) source.
The labeller-vs-template numbers (about 0.9 relation agreement) are the ceiling-ish reference for how much the T2I part of the test metrics can be trusted; section 2 covers the other sources.

### CPU speed (2 threads, `nice -n 15`, background QoS, batch 1, greedy, 50 test items; mean 43 new tokens/item)
| runtime | tokens/s | latency p50 | latency mean |
|---|---|---|---|
| HF torch fp32 CPU | 9.9 | 3.8 s | 4.4 s |
| onnxruntime CPU, q4 (block 16, asymmetric) | 10.5 | 3.5 s | 4.1 s |
| onnxruntime CPU, q4f16 | 9.1 | 3.9 s | 4.6 s |
Pessimistic (throttled, 2 threads); the HF numbers have no KV-cache-specific tuning. MPS batch-16 generation of all 597 test items took 131 s. A browser WASM run will be slower than onnxruntime native.

### Failure analysis (fine-tuned v3, test; an item can fall in several categories)
| category | items | share |
|---|---|---|
| missing object | 190 | 32% |
| extra/hallucinated object | 178 | 30% |
| caption differs (same head noun) | 172 | 29% |
| missing relation | 82 | 14% |
| wrong size class | 71 | 12% |
| missing layer | 69 | 12% |
| wrong count | 56 | 9% |
| extra layer | 52 | 9% |
| wrong relation / direction | 42 | 7% |
| extra relation | 39 | 7% |
| out-of-vocab word | 36 | 6% |
| unparseable (grammar) | 32 | 5% |
| none mismatch: gold none, pred drawable | 8 | 1% |
| time/weather differs | 8 | 1% |
| none mismatch: pred none, gold drawable | 6 | 1% |
| v2 lint (surface-as-obj / worn item as obj) | 2 | 0% |

Reading it:
- **Object-set mismatches dominate** (missing 190 / extra 178 items): the model drops or invents secondary objects; in the sampled failures it merges people (`person x2` instead of two separate objs), omits background objects, or adds an object such as a `wave` that the labeller did not (examples in `runs/ft_v3_test/failures.json`). Some of this is labeller variance (the same text could be labelled either way), not model error.
- **Caption wording** (172): same head noun, different adjectives/words; exact-caption F1 (0.58) is much lower than head-noun F1 (0.74).
- **Relations** (missing 82, wrong/direction 42, extra 39): relations are the weakest structured part (rel F1 0.63, and 0.41 when unmatched endpoints count), and the gold itself agrees with human VG predicates only 75-90% of the time.
- **Layers** (missing 69, extra 52): layer-role F1 0.76; mostly whether an implied `ground`/`wall`/`floor` is declared.
- **Out-of-vocab words** (36 items, 6.0% of outputs) are the largest cause of `valid` < 1: 42 of the 70 invalid outputs; examples: `object`, `virus`, `brown-skinned`, `cannabis`, `farmhouse`, `human`, `esports`, proper names (`Cleopatra`). The model has no vocabulary list; a vocabulary-constrained decoder or a post-hoc repair would remove these.
- **Structure failures on long inputs**: all of `too_many_objs` (8), most `obj_dup` (7) and `rel_id` (5) come from Localized Narratives (valid only 0.67 for that source). Not truncation (no output reached the token limit).
- **`none`**: 22 gold `none` vs 18 predicted, P 0.67 / R 0.55; all of them in the two Pick-a-Pic sources (logo/abstract/named-person style prompts, where the labeller's own choice is arbitrary).
- Time/weather mismatches are rare (8 items).

### 25 random test predictions (seed 5; NSFW keyword filter applied)
**[pickapic]** `pencil abstraction in Gothic style with a flying buttress and a strong ribbed vault`

GOLD
```
setting: none | time: day | weather: clear
obj buttress: stone flying buttress [large]
obj vault: ribbed vault [large]
rel buttress near vault
```
PRED
```
setting: none | time: day | weather: clear
obj buttress: flying buttress [large]
obj vault: stone vault [large]
```

**[pickapic_raw]** `a super cute little water character`

GOLD
```
setting: none | time: day | weather: clear
obj creature: small water creature [small]
```
PRED
```
setting: none | time: day | weather: clear
obj water: cute water creature [small]
```

**[pickapic]** `a woman with gold dragonlike features inspecting gems`

GOLD
```
setting: none | time: day | weather: clear
obj woman: woman with gold scales [small]
obj gems: gem x3 [tiny]
rel woman near gems
```
PRED
```
setting: none | time: day | weather: clear
obj woman: woman with gold dragon [small]
obj gem: gemstone [tiny]
rel woman near gem
```

**[t2i_compbench_spatial]** `a computer behind a desk`

GOLD
```
setting: none | time: day | weather: clear
obj computer: computer [small]
obj desk: desk [medium]
rel computer behind desk
```
PRED
```
setting: none | time: day | weather: clear
obj computer: computer [small]
obj desk: desk [medium]
rel computer behind desk
```

**[pickapic]** `monkey riding bicycle from back holding a banana wearing cap`

GOLD
```
setting: none | time: day | weather: clear
obj monkey: monkey wearing cap [small]
obj bicycle: bicycle [small]
obj banana: banana [tiny]
rel monkey ride bicycle
rel monkey hold banana
```
PRED
```
setting: none | time: day | weather: clear
obj monkey: monkey with cap [small]
obj bicycle: bicycle [small]
obj banana: banana [tiny]
rel monkey ride bicycle
```

**[pickapic_raw]** `attractive girl. Fanged teeth. Detailed eyes. lovely detailed sketch with color. Realistic painting. Face. Feral.`

GOLD
```
setting: none | time: day | weather: clear
obj girl: wild girl with fangs [small]
```
PRED
```
setting: none | time: day | weather: clear
obj girl: woman with fanged teeth [small]
```

**[partiprompts]** `a wooden deck overlooking a mountain valley`

GOLD
```
setting: mountain valley | time: day | weather: clear
layer sky: sky
layer far: mountain
layer ground: grass
obj deck: wooden deck [medium]
```
PRED
```
setting: mountain valley | time: day | weather: clear
layer sky: sky
layer far: mountain
layer ground: grass
obj deck: wooden deck [medium]
rel deck near far
```

**[pickapic]** `Coat of arms with a majestic lion with red roses with the initials ЖЯ and a roman seven`

GOLD
```
setting: none | time: day | weather: clear
obj lion: majestic lion [medium]
obj roses: red rose x5 [tiny]
rel roses near lion
```
PRED
```
setting: none | time: day | weather: clear
obj lion: lion with red rose [medium]
```

**[coco]** `Two giraffes make contact while a third eats from a tree.`

GOLD
```
setting: none | time: day | weather: clear
obj pair: giraffe x2 [medium]
obj giraffe: giraffe [medium]
obj tree: tree [medium]
rel pair near giraffe
rel giraffe near tree
```
PRED
```
setting: none | time: day | weather: clear
obj giraffes: giraffe x2 [medium]
obj tree: tree [medium]
obj food: giraffe [medium]
rel giraffes near tree
```

**[pickapic]** `a beatiful girl in swim pool`

GOLD
```
setting: swimming pool | time: day | weather: clear
layer water: water
obj girl: cute girl [small]
rel girl in water
```
PRED
```
setting: pool | time: day | weather: clear
layer water: water
obj girl: cute girl [small]
```

**[coco]** `A calico cat is sitting on the roof of a car at night.`

GOLD
```
setting: none | time: night | weather: clear
layer sky: night sky
obj cat: calico cat [tiny]
obj car: car [medium]
rel cat on car
```
PRED
```
setting: none | time: night | weather: clear
obj cat: calico cat [tiny]
obj car: car [medium]
rel cat on car
```

**[partiprompts]** `a cat sitting in a car seat`

GOLD
```
setting: car | time: day | weather: clear
obj cat: cat [tiny]
obj seat: car seat [small]
rel cat in seat
```
PRED
```
setting: none | time: day | weather: clear
obj cat: cat [tiny]
obj seat: car seat [small]
rel cat in seat
```

**[pickapic_raw]** `fluffy ball screaming, huge eyes, cute, pastel, kawaii`

GOLD
```
setting: none | time: day | weather: clear
obj ball: fluffy pastel ball [tiny]
```
PRED
```
setting: none | time: day | weather: clear
obj ball: fluffy pastel ball [tiny]
```

**[pickapic]** `Keri Russell as Elisabeth Jennings, Matthew Rhys as Philip Jennings, from TV series The Americans, and William H. Macy as Jerry Lundegaard and Frances McDormand as Marge Gunderson from the movie Fargo. All four people having a secret spy meeting in a public pl`

GOLD
```
setting: city | time: day | weather: clear
obj women: woman in colorful clothes x2 [small]
obj men: man in colorful clothes x2 [small]
rel women near men
```
PRED
```
setting: city | time: day | weather: clear
layer sky: sky
layer ground: grass
obj people: person in colorful clothes x4 [small]
obj people2: person in colorful clothes x4 [small]
obj people3: person in colorful clothes x4 [small]
obj people4: person in colorful clothes x4 [small]
obj building: building [large]
rel people near building
```

**[localized_narratives]** `This is a picture of inside of the vehicle in this picture we could see a FM, and one toy and on the left side there is a steering and on the right side there are some buttons.`

GOLD
```
setting: car interior | time: day | weather: clear
obj radio: car radio [small]
obj toy: toy [tiny]
obj wheel: steering wheel [small]
obj buttons: button x3 [tiny]
rel wheel left_of buttons
```
PRED
```
setting: none | time: day | weather: clear
obj vehicle: car [medium]
obj radio: radio [small]
obj toy: toy [tiny]
obj buttons: button x3 [tiny]
rel buttons on vehicle
```

**[localized_narratives]** `A person is holding a bat wearing helmet and gloves and standing. In the background there are many other persons, banners, people sitting on stadium, grass lawn and a ground.`

GOLD
```
setting: stadium | time: day | weather: clear
layer ground: grass
layer far: seats
obj batter: person with helmet and gloves [small]
obj bat: baseball bat [tiny]
obj spectators: person x5 [small]
obj banners: banner x3 [medium]
rel batter hold bat
rel spectators behind batter
```
PRED
```
setting: stadium | time: day | weather: clear
layer ground: grass
obj person: person with helmet and gloves [small]
obj bat: baseball bat [tiny]
obj people: person x5 [small]
obj banners: banner x5 [small]
obj people_seated: person x5 [small]
rel person hold bat
```

**[pickapic_raw]** `young brown skinned boy, michevious look, holding stolen candy behind his back`

GOLD
```
setting: none | time: day | weather: clear
obj boy: mischievous boy [small]
obj candy: candy [tiny]
rel boy hold candy
```
PRED
```
setting: none | time: day | weather: clear
obj boy: brown-skinned boy [small]
obj candy: candy [tiny]
rel boy hold candy
```

**[t2i_compbench_spatial]** `a sofa in front of a plate`

GOLD
```
setting: none | time: day | weather: clear
obj sofa: sofa [medium]
obj plate: plate [tiny]
rel sofa in_front_of plate
```
PRED
```
setting: none | time: day | weather: clear
obj sofa: sofa [medium]
obj plate: plate [tiny]
rel sofa in_front_of plate
```

**[coco]** `The sandwich is ready to be eaten.`

GOLD
```
setting: none | time: day | weather: clear
obj sandwich: sandwich [tiny]
```
PRED
```
setting: none | time: day | weather: clear
obj sandwich: sandwich [tiny]
```

**[pickapic]** `a bunny with real beadies as eyes`

GOLD
```
setting: none | time: day | weather: clear
obj bunny: rabbit with bead eyes [tiny]
```
PRED
```
setting: none | time: day | weather: clear
obj bunny: rabbit with eye [tiny]
```

**[pickapic]** `chicago in a stempunk future with a hovering baloon city over the lake`

GOLD
```
setting: city | time: day | weather: clear
layer sky: sky
layer water: lake
obj city: floating city [huge]
rel city above water
```
PRED
```
setting: lake | time: day | weather: clear
layer sky: sky
layer water: lake
obj city: futuristic city [huge]
obj balloon: floating billboard [huge]
rel balloon above city
```

**[coco]** `A group photo of men and boys from the Goodmayes Boys School dated April 1929.`

GOLD
```
setting: school | time: day | weather: clear
obj men: man x5 [small]
obj boys: boy x5 [small]
```
PRED
```
setting: school | time: day | weather: clear
obj men: man x3 [small]
obj boys: boy x3 [small]
rel men near boys
```

**[pickapic]** `modern youth in a museum exhibit that displays what life was like in German Occupied Netherlands during WW2. They should be somber, realizing the horrors that the germans inflicted upon the jewish community at that time. One young beautiful girl is standing on`

GOLD
```
setting: museum | time: day | weather: clear
layer wall: wall
layer floor: floor
obj man: young man [small]
obj girl: young girl [small]
obj bench: wooden bench [medium]
obj display: art gallery [large]
rel girl on bench
rel girl near man
```
PRED
```
setting: museum | time: day | weather: clear
layer wall: wall
layer floor: floor
obj girl: young girl [small]
obj bench: bench [small]
rel girl on bench
```

**[partiprompts]** `a black t-shirt with the peace sign on it`

GOLD
```
setting: none | time: day | weather: clear
obj shirt: black t-shirt with peace sign [tiny]
```
PRED
```
setting: none | time: day | weather: clear
obj shirt: black shirt [small]
```

**[t2i_compbench_spatial]** `a dog near a key`

GOLD
```
setting: none | time: day | weather: clear
obj dog: dog [small]
obj key: key [tiny]
rel dog near key
```
PRED
```
setting: none | time: day | weather: clear
obj dog: dog [small]
obj key: key [tiny]
rel dog near key
```

## 6. ONNX export for transformers.js (`webapp/models/smollm2-scene/`)
Tools: `.venv-export` (optimum-onnx 0.1, transformers 4.57, onnxruntime 1.32): `optimum-cli export onnx --task text-generation-with-past --opset 17` of the merged checkpoint (`onnx_export.py`), then
`MatMulNBitsQuantizer` (onnxruntime) for q4 and `convert_float_to_float16(keep_io_types=True)` of the q4 graph for q4f16 (inputs/outputs and KV cache stay float32 so no `kv_cache_dtype` config is needed).
Layout (transformers.js v3): `config.json, generation_config.json, tokenizer.json, tokenizer_config.json (with chat_template, from the original SmolLM2-Instruct snapshot), special_tokens_map.json, vocab.json, merges.txt, planner.json, onnx/model.onnx, onnx/model_q4.onnx, onnx/model_q4f16.onnx`.
`planner.json` carries the exact system line, the chat format, `max_new_tokens` 256, greedy decoding and the dtype preference per backend (`webgpu`: q4f16, q4; `wasm`: q4, fp32), read by `webapp/pixel-scene/index.html`.

| file | size |
|---|---|
| onnx/model_q4.onnx | 219.7 MB |
| onnx/model_q4f16.onnx | 146.6 MB |
| onnx/model.onnx (fp32, reference only) | 652.5 MB |
| tokenizer + configs | about 4 MB |
| **whole directory** | **975 MB** (about 224 MB if you ship only q4 + tokenizer/config; about 151 MB for q4f16 only) |
The fp32 graph is not needed by the browser (transformers.js loads `model_<dtype>.onnx`); it is included because the requested layout lists it. The tied embedding is duplicated as the lm_head in the exported graph; the fp32 embedding table (113 MB) is why q4 is not smaller.

**Parity (onnxruntime CPU vs HF fp32 CPU, greedy, 50 random test items, seed 0)** - the shipped q4 (block 16, asymmetric) and q4f16:
| | exact string agreement with HF | valid (v3 validator) | obj F1 vs gold | size acc vs gold |
|---|---|---|---|---|
| HF fp32 | (reference) | 0.90 (45/50) | 0.809 | 0.897 |
| ONNX q4 | **21/50 = 42%** | 0.90 (45/50) | 0.766 | 0.887 |
| ONNX q4f16 | **21/50 = 42%** | 0.90 (45/50) | 0.766 | 0.875 |
Per-item validity: the invalid items are the same five (indices 2, 5, 7, 11, 40 of the sample) for q4 and q4f16, and the fp32 model's own invalid count is also 5/50. The q4 and q4f16 outputs are identical to each other on all 50.
**So the quantised model does not reproduce the fp32 model token for token: only 42% of outputs are byte-identical** (divergences usually start inside the first line or two; greedy decoding amplifies tiny logit changes), validity is the same, but quality drops a little (obj F1 0.77 vs 0.81 on this sample; 50 items is a small sample, +-0.05).
Choice of quantisation: my first q4 attempt (block 32, symmetric, the transformers.js defaults) was worse: 18/50 identical, 86% valid, obj F1 0.704. Variants tried on the same 50 items: block 32/symmetric with the lm_head left unquantised
(18/50 identical, valid 0.78, obj F1 0.680), block 32/asymmetric with lm_head unquantised (15/50, 0.84, 0.711), and block 16/asymmetric (shipped: 21/50, 0.90, 0.766).
Picking among variants on the same 50 items is mild selection on the parity set, so treat the 42% as slightly optimistic. If exact fidelity matters, use `model.onnx` (fp32) or add a q8 variant; neither was shipped to the browser.
The ONNX models were verified only with onnxruntime in Python, **not in a browser/transformers.js** (no headless Chrome per the throttling request).

## 7. Caveats and remaining failure modes
- All gold is LLM-generated (gpt-6-luna, prompt `spec2-a` + size pass `size-a`); section 2 bounds label noise (relations 75-90% agreement with human VG predicates where comparable; T2I template agreement 90%). Object-level numbers are more trustworthy than relation-level ones; sizes are an unverified LLM pass.
- Dev/test `none` counts are tiny (8 / 22), so `none` P/R is noisy. Test is dominated by pickapic-style prompts; per-source rows have n = 40-198.
- Selection of epoch (4 vs 3/5/6) is within noise; only two learning rates (2e-5, 5e-5) were tried; no LoRA comparison; one seed.
- The system prompt is a fixed generic line; the format is entirely learned from SFT.
- Main model failure modes: out-of-vocab words (6% of outputs), long multi-object narratives (dup ids / too many objs / merged people), invented or dropped secondary objects, relation direction/omission, caption wording drift; ONNX q4 diverges from fp32 on most outputs.

## 8. Files
`experiments/scene_graph/`: `SPEC.md` (v3), `validate.py`, `label.py` (v2 labeller), `label_size.py` (v3 size pass), `run_label_all.py`, `run_v2_check.py`, `eval_lib.py`, `t2i_gold.py`, `sanity_t2i.py`, `sanity_vg.py`, `prep_sft.py`, `train_run.py`, `dev_eval.py`, `final_eval.py`, `mlx_to_hf.py`,
`onnx_export.py`, `onnx_parity.py`, `quant_variants.py`, `report_parts.py`, queues `queue*.sh`; `runs/` (checkpoints, dev/test predictions, metrics, parity json); data in `data/scene_graph/{labels,labels_v3,sft,sft_v3,vg}/`; envs `.venv` (labelling/sanity), `.venv-onnx` (mlx training/eval), `.venv-export` (optimum/ONNX).

## 9. RoPE fix (supersedes the HF-side numbers in sections 5 and 6)
**Bug.** `runs/base_fp32/config.json` (written by transformers 5) stores `rope_theta` only under `rope_parameters` (100000). mlx-lm's llama `ModelArgs` reads a top-level `rope_theta` and defaults to 10000, so **every mlx training run and every mlx dev eval above ran at theta 10000**, while the HF-side evals (`ft_v3_test`, the `onnx_parity` HF reference) loaded the merged checkpoint at theta 100000 - mismatched with how the weights were trained and understated them. The shipped ONNX was not touched here. SmolLM2-135M's true pre-training theta is 100000.
**Fix.** `runs/base_fp32_rope/` = base_fp32 + top-level `"rope_theta": 100000` (rope_parameters kept; weights/tokenizer symlinked). `gen_lib.BASE` now defaults to it (env `BASE_DIR` overrides), used by `train_run.py`, `dev_eval.py`, `mlx_to_hf.py`.
Check: mlx prints `rope_theta = 100000`; base-model greedy outputs of mlx and HF agree on **10/10** prompts (`rope_check.py`).
**Retrain** (`v3r_lr5e-5`: sft_v3 data, lr 5e-5, 6 epochs, batch 16, seed 0, throttled; its training ran concurrently with a CPU job by the quant agent). Dev (mlx, theta 100000):

| iter | valid | obj F1 | exact-cap F1 | rel F1 | layer F1 | size acc | select |
|---|---|---|---|---|---|---|---|
| 494 | 0.867 | 0.755 | 0.564 | 0.552 | 0.687 | 0.897 | 0.715 |
| 988 | 0.839 | 0.738 | 0.567 | 0.598 | 0.696 | 0.896 | 0.718 |
| 1482 | 0.910 | 0.780 | 0.592 | 0.624 | 0.748 | 0.881 | 0.765 |
| 1976 | 0.894 | 0.779 | 0.603 | 0.650 | 0.707 | 0.888 | 0.758 |
| 2470 | 0.889 | 0.791 | 0.613 | 0.632 | 0.728 | 0.887 | 0.760 |
| 2964 | 0.887 | 0.772 | 0.593 | 0.630 | 0.727 | 0.896 | 0.754 |

Selected by `select`: **iter 1482 (epoch 3)**, select 0.765, valid 0.910 (epochs 3-6 are within 0.011 of each other; same noise caveat as before). Written to `runs/smollm2-scene-v3r/` (HF format, `rope_theta` 100000 in `rope_parameters` and top level).
**mlx vs HF greedy parity of the chosen model on 50 dev items: 50/50 identical** (120-token cap, HF on CPU fp32, mlx on GPU). The old model's config was copied to `runs/smollm2-scene-v3_rope10k/` with theta 10000 (`rope_parameters` and top level) so its eval matches its training.
**Frozen test (597 items, greedy; HF checkpoint; the old model on CPU, v3r on MPS), plain and with `repair.py` (`repair(raw)`, default size `small`; changed 79 / 73 of 597 outputs for old / v3r):**

| model | valid | none P | none R | obj F1 | exact-cap F1 | count acc | size acc | rel F1 | layer F1 | vocab |
|---|---|---|---|---|---|---|---|---|---|---|
| old weights, HF eval at theta 100k (MISMATCHED; the section 5 numbers) | 0.883 | 0.667 | 0.545 | 0.738 | 0.580 | 0.927 | 0.917 | 0.629 | 0.760 | 0.981 |
| old (v3 lr 5e-5 ep 4), HF eval at theta 10k (matches its training) | 0.869 | 0.652 | 0.682 | 0.764 | 0.601 | 0.921 | 0.904 | 0.651 | 0.774 | 0.978 |
| old + repair | 1.000 | 0.652 | 0.682 | 0.805 | 0.631 | 0.920 | 0.898 | 0.639 | 0.813 | 1.000 |
| **v3r (retrained at theta 100k, lr 5e-5, epoch 3)** | 0.883 | 0.667 | 0.455 | 0.781 | 0.620 | 0.925 | 0.901 | 0.615 | 0.774 | 0.981 |
| **v3r + repair** | 1.000 | 0.667 | 0.455 | 0.809 | 0.637 | 0.919 | 0.903 | 0.607 | 0.790 | 1.000 |

Per-source object F1, v3r vs old (theta 10k): pickapic_raw: 0.695 vs 0.659 | localized_narratives: 0.736 vs 0.700 | t2i_compbench_spatial: 1.000 vs 0.994 | pickapic: 0.647 vs 0.626 | coco: 0.866 vs 0.869 | partiprompts: 0.843 vs 0.817.
Template-gold view (T2I spatial, n=90) object F1 / direction-normalised rel F1: old 0.972 / 0.882, v3r 0.978 / 0.860.
**Reading.** Fixing the eval theta moves the old model from obj F1 0.738 to 0.764 (the earlier 0.738 was an artefact). The retrained model is a bit better on objects and captions when raw (0.781 / 0.620 vs 0.764 / 0.601), equal on valid (0.883 vs 0.869: both below 0.9 before repair),
and worse on relations (rel F1 0.615 vs 0.651, none recall 0.45 vs 0.68). With repair both are 100% valid and nearly tied on objects (0.809 vs 0.805); repair adds about +0.04 obj F1 and +0.04 layer F1 by deleting OOV words / invalid lines, and slightly lowers relation F1 (removed rels).
Differences between v3r and old are within the noise of one seed and a one-epoch selection choice, so **neither is clearly better**; v3r is the self-consistent one (train/eval/export theta agree if exported from `smollm2-scene-v3r`), the old one is only consistent if run at theta 10000.
Not done (per instructions): no ONNX export of v3r. I did not independently verify which theta the shipped ONNX in `webapp/models/smollm2-scene/` carries (the orchestrator states 10000, matching the old weights' training); the section 6 parity numbers compare that ONNX with an HF reference loaded at config theta 100000, so treat them as unreliable until the model is re-exported from `runs/smollm2-scene-v3r` with the quant recipe.
