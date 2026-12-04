# Few-shot / instruction prompting for horizon (`layer far:`) lines

Question: can prompting alone make the fine-tuned planner emit `layer far:` lines it currently omits (dunes, skyline, treeline, hills),
and what does that cost on normal prompts?

**Model used: `runs/smollm2-scene-v3r`** (retrained, rope_theta 100000; mlx vs HF greedy agreement 50/50 on dev, `rope_check_dev.json`).
Decoding: greedy, max_new_tokens 256, HF fp32 on CPU, 2 threads, `nice 15`, batch 1 (one model process).
Code: `fewshot_probe.py` (sets), `fewshot_shots.py` (prompts), `fewshot_run.py` (generation), `fewshot_score.py` (metrics), `fewshot_prefill.py`.
Raw outputs: `runs/fewshot/{a,b,c,d}.jsonl`; scores: `runs/fewshot/summary.json`.

## Conditions
- **a** baseline: trained system line only.
- **b** system line + 3 short examples inside the system message (`Input: ... / Output: ...`): desert dunes (`layer far: sand dune`), city skyline at night (`layer far: city building`), ordinary rain scene with no far layer. SPEC v3 format, validated with `validate.py`.
- **c** the same 3 examples as prior user/assistant chat turns.
- **d** system line + ``Add a `layer far:` line for any distant backdrop the text mentions.``

## Sets
- **Horizon probe, 68 prompts**: 53 held-out + 15 hand-written. Held-out = dev/test inputs (11) plus filtered Pick-a-Pic / COCO-val / Localized-Narratives pool items whose group hashes to dev/test, not in `train_inputs.jsonl` by text or group (42). Selected by keyword (dune, skyline/cityscape, hill, treeline, mountain, horizon, "X in the background/distance"), then lightly curated by hand to drop hits where the keyword is not a backdrop (film title "Dune", "climb a mountain", skiing *down* a hill, ...). Few-shot nouns (camel, bench, umbrella) were excluded. Caveat: real dune prompts are rare in the held-out pools (4 held-out, 3 own), and the held-out pools lean mountain/hill/skyline, which the training labels already cover.
- **Regression: 150 dev items** (seeded random sample of `labels_v3/dev.jsonl`), standard metrics from `eval_lib.evaluate`, plain and +`repair.py`. Gold has 13/150 items with a far layer.
- Horizon-line rate = output has a `layer far` line. Match (strict) = far-layer words share a lemma with the prompt's backdrop noun or a WordNet synonym of it (first 2 synsets). Match (related) = strict, plus the 2 words before the noun (e.g. "city" in "city skyline") and WordNet-valid splits of compounds (treeline -> tree). `skyline -> building` is NOT a strict match, though it is what the training labels do, so match rates understate semantic correctness on skyline prompts.

## Results

| cond | far-line rate (all / held-out / own) | match strict | match related | valid plain | obj F1 plain / +rep | rel F1 plain / +rep | layer F1 plain / +rep | size acc plain / +rep | far FP on regression (no gold far) | prompt tokens | latency/item |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a baseline | 35% (42 / 13) | 19% | 22% | 0.887 | 0.777 / 0.816 | 0.608 / 0.591 | 0.742 / 0.761 | 0.867 / 0.867 | 4 (gold far 13: 8 hit, 5 missed) | 42 | 0.42 s |
| b 3 shots in system | 76% (79 / 67) | 34% | 38% | 0.873 | 0.752 / 0.796 | 0.589 / 0.591 | 0.583 / 0.597 | 0.898 / 0.888 | 29 (11 hit, 2 missed) | 225 | 0.47 s |
| c 3 shots as chat turns | 1.5% (2 / 0) | 0% | 0% | 0.673 | 0.736 / 0.813 | 0.623 / 0.617 | 0.045 / 0.143 | 0.884 / 0.869 | 0 (1 hit, 12 missed) | 230 | 0.41 s |
| d one instruction sentence | 74% (79 / 53) | 43% | 49% | 0.907 | 0.800 / 0.832 | 0.603 / 0.601 | 0.658 / 0.692 | 0.875 / 0.877 | 24 (11 hit, 2 missed) | 57 | 0.37 s |

n = 68 probe, 150 regression; differences of about 0.02-0.03 in obj/rel/size F1 are within noise. Layer F1 and setting accuracy (a 0.74, b 0.57, c 0.37, d 0.75 plain) are the real signals.

Hand-judged on the 15 own prompts (does the far line name a plausible backdrop?): a 2/15, b 7/15, d 7/15. Dunes specifically (3 own prompts): a 0/3, b 0/3, d 1/3.

### Latency (native CPU, 2 threads, fp32; not WASM)
Mean wall time per item (prefill + greedy decode, mixed probe+regression): a 0.42 s, b 0.47 s, c 0.41 s, d 0.37 s. Differences are dominated by output length (45 / 48 / 41 / 43 new tokens, ~9-10 ms per new token) and are partly noise (other jobs were running on the machine). Isolated prefill only: a 25 ms (45 tok), d 27 ms (60 tok), b 62 ms (228 tok), c 63 ms (233 tok), i.e. about 0.2 ms/token, so +37 ms for the 3-shot prompt. On native CPU this is negligible. In WASM the cost scales with prompt tokens: b/c are ~5.4x the baseline prompt (+183 tokens), d only ~1.4x (+15 tokens). A static few-shot prefix could be KV-cached, but that is not available in the stock browser runtime path.

## What happened
- **c (chat turns) is harmful.** The model was trained only on single-turn chats. With prior turns it copies example content (hallucinates "robot ... umbrella" objects), validity drops to 0.67, setting accuracy to 0.37, and it almost never writes far layers. Do not use.
- **b (examples in system)** raises far-line rate to 76% but the model over-applies it: 29 of 137 prompts without a gold far layer get one (usually `building`), layer F1 drops 0.74 -> 0.58, setting accuracy drops 0.74 -> 0.57, and it copies example words ("`desert building`" for dunes and for pyramids; it ignored the `sand dune` example). Dune horizon is still 0/3 on own prompts.
- **d (one instruction sentence)** is the best condition: strict match 43% vs 19%, near-zero extra prompt cost, no drop in obj/rel/size/setting. But it also over-fires (24 false far lines on regression, e.g. `building` for "photo handsome guy in a bar", "a sketch of a skyscraper"), costing layer F1 0.74 -> 0.66 (0.76 -> 0.69 with repair).
- Far-line presence goes up a lot, but far-line correctness stays below 50% strict. When it fires, the content is drawn from the training prior (building/mountain/tree/hill/city), not from the prompt: "sand dunes" -> `sand dune` only once in 3, "wide desert with tall dunes" -> no far line, "city skyline at night with full moon" -> no far line in d. Dune-class backdrops are absent from training labels, so no prompt can reliably produce them.

## Example outputs, condition d (best), probe set
(baseline emitted no far line on any of the first 8 below, except where noted)

```
[own] a red fox walking through a snowy field with a dark pine treeline in the distance
setting: snowy field | time: day | weather: clear
layer far: pine tree
layer ground: snow
obj fox: red fox [small]
rel fox near ground

[own] a little robot on a rooftop watching the downtown skyline at dusk
setting: rooftop | time: dusk | weather: clear
layer sky: sunset sky
layer far: building
obj robot: small robot [small]
rel robot near far

[own] a herd of sheep grazing on green rolling hills
setting: rolling hill | time: day | weather: clear
layer far: green hill
layer ground: grass
obj sheep: sheep x5 [small]

[own] a vineyard with a small villa and hills behind it
setting: vineyard | time: day | weather: clear
layer far: hill
layer ground: grass
obj villa: small house [small]
obj hills: hill x3 [large]            <- duplicates the far layer as an obj

[own] a motorcycle on a desert highway with sand dunes on both sides
setting: desert highway | time: day | weather: clear
layer far: sand dune
layer ground: road
obj motorcycle: motorcycle [medium]
rel motorcycle on ground

[own] a glowing city skyline at night with a full moon above it      (miss: skyline becomes an obj)
setting: city | time: night | weather: clear
layer sky: night sky
obj city: glowing city [huge]
obj moon: full moon [huge]
rel moon above city

[own] a wide desert at dawn with tall dunes stretching to the horizon     (miss: dunes become an obj)
setting: desert | time: dawn | weather: clear
layer sky: sky
layer ground: sand
obj dunes: tall desert sand [huge]

[held-out dev] A man walking next to a snowy hill.
setting: hill | time: day | weather: clear
layer far: snowy hill
obj man: man [small]
rel man near far        <- the hill is the ground here, arguably wrong

[held-out Localized Narratives] ... cars in front of a signal light and there is a building in the background
setting: street | time: day | weather: clear
layer far: building
layer ground: road
obj cars: black and white car x2 [medium]
obj light: traffic light [small]
obj signal: traffic light [small]
rel cars in_front_of light
rel cars near signal

[held-out Localized Narratives] two bears in the water roaring. In the background rock visible and mountain ...
setting: water | time: day | weather: clear
layer far: mountain
layer water: water
obj bears: roaring bear x2 [medium]
obj rock: rock [small]
rel bears in water
```
False far lines on regression under d: "photo handsome guy in a bar" -> `layer far: building`; "a sketch of a skyscraper" -> `layer far: building`; "In this image I can see a woman ... wearing a red dress" -> `layer far: wall`.

## Verdict
Prompting partly works for distant-backdrop *presence* on in-distribution backdrops (hills, mountains, skyline->building, trees): far-line rate roughly doubles with either one added sentence (d) or in-system examples (b), and d does it essentially for free (+15 prompt tokens). It does not work for out-of-distribution horizons (sand dunes, desert horizon): no condition reliably produces them, b copies the skyline example's "building" into the desert, and every far-line-boosting prompt over-fires on ordinary prompts (layer F1 -0.08 to -0.16). Chat-turn few-shot breaks the model. For dune/desert-type horizons and for precise far-layer selection, relabelling the training data (add dune/horizon far layers, and far-layer negatives) and retraining is needed; d is a reasonable cheap interim if some over-firing is acceptable, ideally paired with a repair rule that drops a far layer lacking any backdrop word in the prompt (not tested here).

Latency cost: negligible on native CPU (+37 ms prefill for 3 shots, ~0 for d); in WASM the 3-shot prompt is 5.4x longer (225 vs 42 tokens), the instruction sentence only 1.4x.
