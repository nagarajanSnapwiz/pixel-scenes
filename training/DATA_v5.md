# v5 data: surroundings + stories (Phase 1)

Format: `SPEC_v5.md` (v4 lines unchanged; adds `surround`, `scene` and `beat` lines). Validator: `validate_v5.py`.
Labeller: gpt-6-luna only (Responses API, strict JSON schema). No other paid model was used.

## Pipeline and files
| step | script | output |
|---|---|---|
| shared helpers, budget guard, cache | `v5_common.py` | `data/scene_graph/cache_v5/` (per-item response cache + `usage.jsonl` cost ledger) |
| sprite-vocab categories for story briefs | `vocab_categories_v5.py` | `data/vocab_v5/categories.json` |
| surround add-on for the v4 prompts | `label_surround_v5.py` | `data/scene_graph/labels_v5/surround_{train,valid}.jsonl` (+ pilots) |
| story generation (seeded briefs) | `gen_stories_v5.py`, `dedupe_v5.py` | `data/story_v5/train_chunks/gen_<seed>.jsonl` |
| story labelling | `label_story_v5.py` (`story_examples_v5.py`) | `data/story_v5/train_chunks/labels_<seed>.jsonl` (+ `_dropped`, `_summary`) |
| chunk runner (resumable) | `run_story_chunks_v5.sh START N CHUNK` | logs in `data/logs/` |
| test sets | `build_test_v5.py`, `apply_test_corrections_v5.py` | `data/story_v5/test_gold.jsonl`, `surround_test30_gold.jsonl` + `*_corrections.jsonl` |
| SFT build | `build_sft_v5.py` | `data/scene_graph/sft_v5/{train,valid,test,test_story,test_surround30}.jsonl`, `stats.json` |

Every response is cached by a hash of the prompt version and item, so all runs can be resumed and re-running costs nothing.

## Surround add-on (v4 prompts)
Input: the v4 graph from `sft_v4` (train 9,531, valid 398). Luna adds 0–4 `surround` lines (effort none, 25 items per call).
The output is checked with `validate_v5`. Failures get one retry with the problems listed and the nearest in-vocab words.
After that, a deterministic repair drops the bad captions.

| split | first pass ok | retry ok | repaired (captions dropped) | graph is `none` | items with ≥1 surround line |
|---|---|---|---|---|---|
| train | 7,407 | 1,582 | 103 | 439 | 4,943 |
| valid | 313 | 67 | 4 | 14 | 180 |

- **Items with no surround lines.** 4,105 of the 4,588 train items with zero lines are `setting: none`, i.e. object-only prompts. That is the intended result.
- **Role counts in train:** far 4,835, ground 4,539, fore 2,961, ceiling 1,527 (ceiling appears only for enclosed settings).
- **Caption variety is low on the ceiling.** `ceiling lamp` makes up 70% of ceiling captions, despite a variety hint in the prompt. Far, ground and fore are varied: the top caption is ≤13% of each role.

## Stories
**Briefs.** Each seed produces a brief (`gen_stories_v5.brief`) that sets:
- 2–7 sentences;
- 1–4 scenes (weights .62/.25/.09/.04);
- 1–5 actors, drawn from the sprite-vocab categories with about 18% rare words;
- a setting (outdoor, indoor, underwater, space or cave), props, time, weather and style;
- 0–2 hard phenomena out of 13: pronoun chains, passives, negation, modals, phrasal verbs, synonyms, dialogue, names, groups, clauses, object handling, thinking and odd verbs.

**Generation.** Luna writes 10 stories per call (effort none).

**Deduplication.** Stories are deduplicated (`dedupe_v5.py`) against:
- every string in `animal-rigs/motion/eval/*.json`;
- the fewshot-extract luna stories;
- each other.

The rule: reject on an exact sentence match (≥5 words), or when ≥40% of the 6-grams are shared. `build_sft_v5` repeats the check across all chunks and against the 100 test stories.

**Labelling.** Luna labels 8 stories per call at effort low. The prompt contains:
- the SPEC text;
- 7 worked examples;
- sentence numbers `[sN]` taken from `split_sentences`;
- a checklist.

**Clean-up and validation.** `normalise()` / `fix_vocab()` then apply deterministic clean-up. The counts below are from the first 1,000 seeds:
- surround captions that duplicate an obj or another role were dropped (243);
- rel aliases were applied, e.g. near/beside became to or at (232);
- surround captions not in the vocab were dropped (150);
- layers were reordered (117);
- layer words not in the vocab were replaced (102);
- a patient on a non-patient motion was turned into a rel target (65);
- unknown motions were mapped to an alias (48) or to `other` (44).

After clean-up, strict validation runs. Failures get one retry with the problems listed; anything still invalid is dropped (about 5%).

Training stories come from seeds 60–9059, in 16 chunks. Pilot seeds 0–119 are not used.

| | count |
|---|---|
| generated and kept by dedupe | 8,936 (a few generation calls failed or were blocked; 0 dedupe drops in-run) |
| first-pass valid | 5,350 (60%) |
| valid after retry and normalisation | 8,375 (94%) |
| dropped as still invalid | 561 |
| scenes per story | 1: 5,939 · 2: 2,125 · 3: 296 · 4: 15 |
| mean beats per scene | about 5.1 |

Motions are dominated by carry, walk, work, look and emote. `other` is about 4% of beats. Rels are to, at, on, toward, follow, with, chase, away and (rarely) flee.

## Test sets (hand-checked; never used for training)
**(a) `data/story_v5/test_gold.jsonl`.** This is 100 stories from seeds 900000+, generated the same way as the training stories.
- Luna drafted the labels; I checked every story line by line. Each edit is recorded with a category and a note in `test_corrections.jsonl`.
- **87 of 100 stories needed at least one correction**: 301 edit ops in total.
- 12.3% of gold lines and **29% of gold beat lines** are not in the draft.
- 5 drafts were invalid (OOV words, more than 8 objs, an undeclared id).
- Corrections by category:

| category | stories |
|---|---|
| missing `&` on while/as | 51 |
| wrong motion | 42 |
| wrong or missing rel target | 38 |
| wrong agent or group | 23 |
| invented obj | 16 |
| obj caption | 14 |
| missing beat | 12 |
| invented beat, e.g. from a negation or a state | 9 |
| layer | 8 |
| surround | 8 |
| invented rel | 6 |
| indirect speech given as quoted text | 6 |
| time (morning written as dawn) | 5 |

The scene count of the gold set is 71 one-scene, 26 two-scene and 3 with three or more scenes.

**(b) `data/story_v5/surround_test30_gold.jsonl`.** This is 30 unusual scene prompts, such as a candy factory with chocolate rivers or a beehive interior.
- Luna drafted the v4 graph and the surround lines; I corrected 15 of them (20 ops).
- 3 drafts were invalid: two OOV obj words and one empty graph.

**(c)** The v4 test split is `sft_v5/test.jsonl`, a byte-identical copy of `sft_v4/test.jsonl`.

## SFT set (`data/scene_graph/sft_v5`)
- **System line:** the same as v4, `Convert the scene description into a scene graph.`
- **Input:** the raw prompt or story text. The model must number sentences the same way `v5_common.split_sentences` does, so the browser needs that splitter to map `sN` back to the text.
- **train:** the v4 train items with surround lines appended, plus the training stories, shuffled.
- **valid:** the v4 valid items with surround lines, plus 300 held-out stories.

Of the 8,375 valid stories, 3 were dropped by the cross-chunk dedupe and 0 were near-duplicates of a test story.
Token counts below use the SmolLM2-135M-Instruct chat template; "full" is the whole example.

| file | n | full mean / p95 / p99 / max | output mean / p95 / p99 / max | full >640 | output >300 |
|---|---|---|---|---|---|
| train (all) | 17,603 | 219 / 468 / 581 / 907 | 149 / 360 / 455 / 730 | 74 | 1,860 |
| train prompts | 9,531 | 113 / 219 / 277 / 373 | 63 / 134 / 170 / 228 | 0 | 0 |
| train stories | 8,072 | 344 / 524 / 632 / 907 | 251 / 406 / 503 / 730 | 74 | 1,860 |
| valid | 698 (398 prompts + 300 stories) | 207 / 466 / 558 / 681 | 141 / 357 / 426 / 544 | 2 | 71 |
| test (v4, unchanged) | 594 | 90 / 175 / 241 / 261 | 46 / 98 / 142 / 161 | 0 | 0 |
| test_story | 100 | 349 / 514 / 650 / 733 | 252 / 394 / 526 / 585 | 2 | 26 |
| test_surround30 | 30 | 88 / 108 / 129 / 135 | 57 / 75 / 96 / 103 | 0 | 0 |

Train examples longer than max_seq: 74 over 640, 23 over 704, 4 over 768, 1 over 832, 0 over 1024.

- **max_seq:** v4 used 640, which truncates 0.9% of the stories. **Use max_seq 768**: it truncates only 4 examples, which can also be dropped.
- **Eval MAX_NEW:** the current 300 would cut off 23% of story outputs (p95 is 406 tokens). It needs to be at least 600; 768 is safe.
- **Surround on the v4 test:** `test.jsonl` has no surround lines. Score surround and stories on `test_surround30` and `test_story`, and score the v4 test after removing the surround lines from the predictions.

## Cost
The conservative ledger uses label_v4's assumed prices ($0.25 in / $0.025 cached / $2.00 out per 1M tokens). The
recorded list price is in `semantic-search-pipeline/server/lib/agents/modelPricing.json` ($0.10 / $0.01 / $0.50).

Total for all of v5, including pilots, test drafts and the vocab categories, is **$11.74 on the conservative ledger and $3.16 at list price**.

| stage | requests | conservative $ | list $ |
|---|---|---|---|
| vocab categories | 22 | 0.12 | 0.03 |
| surround (pilots + train + valid, incl. retries) | 473 | 0.84 | 0.26 |
| story generation (pilots + train + test) | 914 | 1.61 | 0.44 |
| story labelling (pilots + train, incl. retries) | 1,886 | 9.03 | 2.40 |
| test drafts (stories + 30 prompts) | 40 | 0.13 | 0.04 |
| probes | 2 | 0.00 | 0.00 |

Per training story, generation plus labelling cost about $0.0013 on the conservative ledger (about $0.00035 at list price). Exact per-stage totals are in `data/scene_graph/cache_v5/usage.jsonl`.

## Pilot issues found and fixed
- **Surround (200-item pilot)**
  - A caption was repeated across two roles: added a validator check and a prompt rule.
  - Vocab words in the prompt examples were OOV: replaced them.
  - Effort none was as good as effort low, so the full run used none.
- **Stories (2 pilots, 116 stories)**
  - **Low first-pass validity (22–32%).** The errors were:
    - invalid rels (near, past, into);
    - motions outside the set (point, guard, put);
    - patients on motions that cannot take one;
    - `morning` as a time value;
    - OOV words in layers and the setting;
    - surround lines placed after beats;
    - more than 8 objs.
  - **Fixes:** a checklist and mapping hints in the prompt, plus the deterministic `normalise()` / `fix_vocab()`. The rel alias also had to run after a beat parsed, not only when parsing failed.
  - **Result:** first-pass validity rose to about 60%, and to about 95% after the retry.
  - Effort low beat effort none on coreference and verbs.
  - Some outputs had no surround lines: fixed with a checklist item.
  - A worked example contained an inferred flee beat, which was removed to keep the "only stated actions" rule.
  - Random briefs made surreal stories, so the generator prompt was changed to ask for coherent stories that use the props and time only if they fit (gen5-b).
- **Sentence splitter**
  - It split after `Mr.`: fixed by adding an abbreviation list.
  - `"Hey!" Rosie shouted.` was split into two sentences: speech tags now stay with their quote.
