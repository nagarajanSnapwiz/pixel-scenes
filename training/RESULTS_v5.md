# SPEC v5 planner (unified scene + story, SmolLM2-135M-Instruct fine-tune) -- RESULTS_v5

Run `smollm2-scene-v5`: the v4 recipe on the v5 data (`DATA_v5.md`). All numbers are on test sets only. Checkpoints were picked on
valid loss plus a dev generation metric; nothing was tuned on test. No paid API was called in this phase. The planner prompt and system
line are unchanged from v4.

## 1. Training
- **Recipe.** Base `runs/base_fp32_rope`, symlinked from scene-project (rope_theta 100000). Full fine-tune (106.2M of 134.5M params), AdamW
  wd 0.01, lr 5e-5, batch 16, 3 epochs, 10% warm-up then cosine to 5%, `mask_prompt`, seed 0. Started from base, not from v4.
- **Data.** `sft_v5`: 17,603 train (9,531 prompts + 8,072 stories), 698 valid. 1,101 iters per epoch, 3,303 in total.
- **Changes from v4.** `max_seq_length` 768. Val loss is computed on the whole valid set. **Gradient checkpointing is on**: batch 16 × 768
  tokens ran out of Metal memory at iter 1 without it. It only recomputes; the maths is the same.
  - Script: `train_run_v5.py`. Run throttled with `nice -n 15 taskpolicy -b`.
  - Four examples longer than 768 tokens are truncated (longest 799).
- **Speed.** 0.51 it/s, about 1,250 tok/s, peak 9.9 GB. **Wall time 112 min** (6,710 s) for 3 epochs on the GPU. The first launch was
  killed by the session interrupt and the second ran out of memory; both died within a minute and are not counted.
- **Loss.** Val loss 3.066 at iter 1, then 0.263 / 0.233 / 0.228 at epochs 1 / 2 / 3. Train loss 0.183 at the end.

**Checkpoint selection.** `dev_select_v5.py` uses MLX greedy on the first 150 valid prompts and the first 60 valid stories; gold is the
luna labels.

| epoch | val loss | prompt obj / rel / layer F1 (surround stripped, repair_v4) | prompt valid raw | ceiling acc | story valid | story (who, motion) F1 | (who, motion, rel, target) F1 |
|---|---|---|---|---|---|---|---|
| 1 | 0.263 | 0.788 / 0.580 / 0.744 | 0.800 | 0.920 | 0.550 | 0.568 | 0.414 |
| 2 | 0.233 | 0.800 / 0.574 / 0.752 | 0.887 | 0.933 | 0.567 | 0.590 | 0.440 |
| **3** | **0.228** | 0.795 / 0.597 / 0.789 | 0.900 | 0.940 | 0.683 | 0.632 | 0.474 |

**Picked epoch 3** (`runs/smollm2-scene-v5_ep3`, HF via `mlx_to_hf.py`). It is best on val loss and on every story and surround metric.
Still improving at epoch 3, so a 4th epoch may help; I did not try it.

## 2. Evaluation setup
- **Model rows.** HF fp32 on CPU, plain greedy, batched 8 (the v4 "free" mode). Max new tokens: 400 for prompts, 768 for stories (one
  story hit the cap).
- **Scripts.** `final_eval_v5.py` (gen / score), `run_story_eval_v5.py` + `story_eval_v5.py` (beat scorer), `surround_rules_v5.mjs`
  (runs `scene_surround.js` `deriveSurround` read-only in node).
- **Outputs** are in `runs/v5_eval/`.

## 3. Eval 1: v4 regression (594 v4 test prompts)
Surround lines are stripped from the predictions, then scored with `eval_lib_v4` as in `final_eval_v4`. The repair pass is `repair_v4` with
`web/pixel-scene/vocab_priors.json`. My scoring reproduces v4's numbers exactly from v4's saved predictions (free rel F1 0.637,
free+repair 0.627).

| metric | v4 free | **v5 free** | v4 free+repair | **v5 free+repair** | v4 lookahead+repair (shipped) |
|---|---|---|---|---|---|
| valid | 0.884 | 0.855 | 1.000 | 0.998 | 1.000 |
| obj F1 | 0.782 | 0.775 | 0.817 | 0.811 | 0.818 |
| cap F1 | 0.630 | 0.627 | 0.656 | 0.657 | 0.658 |
| **rel F1** | **0.637** | **0.589** | 0.627 | 0.578 | 0.615 |
| layer F1 | 0.777 | 0.772 | 0.810 | 0.795 | 0.810 |
| size acc | 0.881 | 0.870 | 0.881 | 0.871 | 0.881 |
| anim acc | 0.953 | 0.958 | 0.954 | 0.958 | 0.954 |
| far F1 | 0.756 | 0.761 | 0.756 | 0.766 | 0.761 |
| none P / R | 0.667 / 0.692 | 0.750 / 0.577 | 0.643 / 0.692 | 0.682 / 0.577 | 0.667 / 0.692 |

- Obj, caption, anim and far hold, within about 1 point.
- **Rel F1 drops about 5 points** (0.637 → 0.589 free). Layer F1 drops 1.5 points after repair, and none-recall drops (n = 26, so
  15 → 11 items).
- **Why rel F1 drops.** v5 emits more positional rels than gold and v4:
  - `left_of`: 70 for v5, 26 for v4, 31 in gold;
  - `on`: 332 for v5, 313 for v4, 257 in gold.
  The likely cause is the story scenes, which stage several actors with `left_of` / `near`.
- v5 adds `surround` lines to 38% of the v4 test prompts and never emits beats on them. 99.9% of those captions are in-vocab.

## 4. Eval 2: stories (test_story, 100 hand-checked gold stories, 700 gold beats)
**Rows.**
- (a) The v5 model, HF fp32, plus the shipped int8 fast bundle in node.
- (b) **Teacher reference**: luna's raw drafts (`test_gold.jsonl` field `draft`) scored against the corrected gold.
- (c) The animal-rigs parser: the demo server `/api/parse`, which is the page flow with the verb-classifier second pass.

**Scoring.** Matching is per story. Predicted obj ids are first mapped to gold ids by Hungarian head-noun matching. Beat keys are then
intersected as multisets over the whole story. Sync, speech, verb and sN are scored on (who, motion)-aligned pairs. Per-sentence
agreement uses the sN indices; parser sentences are mapped to `split_sentences` indices by word overlap.

| metric | luna draft (teacher) | **v5 (HF fp32)** | v5 int8 fast bundle | animal-rigs parser |
|---|---|---|---|---|
| valid (validate_v5, strict) | 0.950 | 0.630 | 0.580 | - |
| predicted beats (gold 700) | 706 | 729 | 733 | 41 |
| (who, motion) P / R / **F1** | 0.848 / 0.856 / **0.852** | 0.647 / 0.674 / **0.661** | 0.647 / 0.677 / 0.662 | 0.268 / 0.016 / **0.030** |
| (who, motion, rel, target) F1 | 0.781 | 0.537 | 0.521 | 0.013 |
| (who, verb lemma) F1 | 0.908 | 0.700 | 0.708 | n/a (no open verb) |
| on aligned pairs: rel+target / verb / sN acc | 0.912 / 0.975 / 0.985 | 0.801 / 0.919 / 0.956 | 0.774 / 0.922 / 0.966 | 0.455 / - / 0.818 |
| sync `&` acc / P / R | 0.898 / 0.897 / 0.486 | 0.873 / 0.760 / **0.260** | 0.873 / 0.850 / 0.230 | 0.909 / 1.0 / 0.5 (n = 11) |
| speech text-present acc (n aligned say/think) | 0.800 (30) | 0.929 (28) | 0.926 (27) | 1.0 (1) |
| order LCS | 0.836 | 0.647 | 0.648 | 0.015 |
| per-sentence (who, motion) F1 / exact sentences | 0.852 / 0.767 | 0.644 / 0.528 | 0.651 / 0.530 | 0.027 / 0.029 |
| cast caption: cast R / exact caption / word F1 | 0.977 / 0.974 / 0.977 | 0.884 / 0.852 / 0.870 | 0.891 / 0.859 / 0.876 | 0.087 / 0.026 / 0.036 |
| story obj F1 / scene-count acc | 0.963 / 0.990 | 0.833 / 0.940 | 0.830 / 0.940 | 0.042 / 0.280 |
| recall on the 57 gold beats the parser can represent: (who, motion) / +rel+target | 0.877 / 0.789 | 0.772 / 0.632 | 0.719 / 0.561 | 0.193 / 0.088 |

**Parser coverage.** **91.9% of gold beats (643 / 700) have an actor the parser cannot represent at all**: a non-animal or a species
outside its 26. Only 57 beats are on its home turf, and even there v5 recalls 4× more (0.77 vs 0.19).

**Parser mapping** (`story_eval_v5.PARSER_DO` / `PARSER_REL`).
- **Verbs:**
  - gallop, trot → run (as briefed; SPEC_v5 itself maps trot → walk);
  - bound → hop; graze → eat; bow → crouch;
  - stand, sit, lie, crouch, rear, alert, walk, jump, turn, say, think are unchanged.
- **Rels:**
  - toward, chase, away, follow, at are unchanged; speech `to` → at; `meet` → toward;
  - `exit` with no target → motion `exit`; `exit` with a threat target → rel `flee`.
- **Props** (rock / tree / bush / pond) become pseudo-objs. Prop rel `on` → on, `behind` → to, other → to when travelling, else at.
- **Species ids** map to gold objs through the gold caption's head noun and the parser's alias table (elk → deer, puppy → dog, ...). When
  gold has one obj of a species, all of the parser's split individuals map to it.

**v5 validity errors** (stories with at least one; 37 invalid):
- `oov` 11, `beat_id` (a beat uses an undeclared id) 10;
- `surround_cross_dup` / `surround_is_obj` / `surround_dupcap` 11;
- `obj_id` 5, `beat_s` 3, `beat_syntax` 3, `too_many_beats` 2, `beat_self` 2, `surface_obj` 2, `too_many_objs` 1.

Almost all are mechanically repairable (see integration). Raw validity is not what the renderer sees once it parses leniently.

**Per phenomenon** ((who, motion) F1 per story; n = 5–12 each, so noisy):

| phenomenon | v5 | draft |
|---|---|---|
| passive | 0.84 | 0.88 |
| handling | 0.79 | 0.89 |
| dialogue / pronoun chain | 0.72 | 0.85–0.89 |
| negation | 0.69 | 0.86 |
| names | 0.63 | 0.87 |
| modal | 0.57 | 0.78 |
| group | 0.57 | 0.67 |

## 5. Eval 3: surround
**Rules row.** The keyword rules are `scene_surround.js` `deriveSurround`, given the **gold** graph's setting, layers and objs, so the
rules get the best possible input. With the vocab filter and without it, the rules produced identical captions.

| test_surround30 (30 hand-checked prompts) | luna draft (teacher) | **v5** | keyword rules (gold graph) | rules (v5's own graph) |
|---|---|---|---|---|
| caption in vocab | 1.000 (159) | 1.000 (151) | 1.000 (152) | 1.000 |
| **ceiling decision acc** (gold has 21 ceilings) | 0.900 | **0.833** | 0.667 | 0.600 |
| ceiling P / R | 0.95 / 0.905 | 0.944 / 0.810 | 1.00 / 0.524 | 1.00 / 0.429 |
| role presence F1 | 0.965 | 0.888 | 0.825 | 0.813 |
| (role, exact caption) F1 / (role, head noun) F1 | 0.922 / 0.922 | 0.319 / 0.358 | 0.057 / 0.076 | 0.058 / 0.077 |

**Test_story scenes.** This compares the per-scene gold surround over 118 scenes where v5's scene count matches.
- v5: ceiling acc **0.958** (P 0.96, R 0.94); caption F1 0.53; head-noun F1 0.58.
- Rules on the gold scene graphs (133 scenes): ceiling acc 0.842 (R 0.655); caption F1 0.04.

**Where the rules miss a ceiling** (all recovered by v5 except the two noted):
- haunted ballroom, bakery, ice hotel lobby, pirate ship's hold, greenhouse on a space station, circus tent, blacksmith forge:
  `ENCLOSED_WORDS` has no ballroom / bakery / lobby / hold / forge / tent;
- museum and subway platform (v5 also misses these).

**Where v5 misses:** volcano lair, robot repair shop on the moon, museum, subway. Its one false positive is "underwater train station".

**The 9 renderer prompts (no gold)**: v5 output vs the rules on v5's own graph.

| prompt | v5 setting | v5 surround | rules (biome: captions) |
|---|---|---|---|
| an astronaut walking in crystal mines | mine | far: mine cart, mine shaft; **ceiling: stalactite**; ground: crystal shard, pebble; fore: rock | cave: far cave rock; ceiling cave rock; ground cave rock, boulder; fore boulder |
| a robot in a mushroom cave | cave | far: rock, stalactite; **ceiling: stone beam**; ground: pebble, mushroom; fore: fern | mushroom: far red mushroom; ceiling hanging vine, cave rock; ground giant / glowing blue / purple mushroom; fore giant mushroom |
| a knight walking through a dark forest | forest | far: dead tree, dead bush; ground: fallen leaf, mushroom; fore: fern | forest (dark): far dark pine tree; ground dark pine tree, dark bush; fore dark bush |
| a fox in a snowy pine forest | pine forest | far: pine tree, mountain; ground: pine cone, snowball; fore: pine branch | snow: far snowy pine tree; ground snowy pine tree, snowy rock; fore snowy rock |
| a camel in the desert at dusk | desert | far: cactus, desert rock; ground: dry bush, pebble; fore: tumbleweed | desert: far desert rock; ground desert rock, cactus; fore desert rock |
| a cat in a cozy library room | library room | far: bookshelf, window, painting; **ceiling: ceiling lamp**; ground: rug, book | library: far bookshelf; ceiling chandelier; ground stack of books, potted plant; fore bookshelf |
| a diver swimming in a coral reef | coral reef | far: coral reef, seaweed; ground: seashell, pebble; fore: coral, seaweed | reef: far coral; ground coral, red coral, kelp; fore kelp |
| a candy factory | candy factory | far: candy shelf, machine; **ceiling: pipe, ceiling lamp**; ground: candy wrapper, candy wrapper (dup, invalid) | **meadow**: far oak tree; ground green bush, flower, oak tree; fore tall grass (wrong biome, no ceiling) |
| a volcano lair | volcano | far: rock, crater; ground: ash, pebble; fore: dry bush (no ceiling: "lair" was lost; obj `volcano`) | volcano: far lava rock; ground lava rock, boulder; fore lava rock |

**Reading the 9-prompt table.**
- v5 is more varied and place-specific: mine cart, tumbleweed, painting, pine cone.
- It gets ceilings right for the mine, cave, library and factory.
- It is less consistent with the theme than the rules on the mushroom cave and the snowy forest: it writes no "mushroom" as a big sprite,
  and none of its sprites are snowy.
- On "a candy factory" the rules fall back to a meadow; v5 is correct there apart from a duplicated caption.
- **Caption in vocab: 100% of v5's 50 captions** and 100% of the rules' 43.

## 6. Eval 4: stress stories (16 parser-audit probes)
Gold is in parser terms, so the numbers are indicative only.
- **Score.** (species, motion) hits: v5 19 of 43 predicted, parser 22 of 34; gold has 46.
- **Convention conflicts.** The stress gold uses animal-rigs conventions that SPEC_v5 does not: phrasal "take off" = exit, "scampered up"
  = rear, trot = run.

**Five revealing cases.**
1. **passive**, "The rabbit was chased by a fox. The fox was spotted by a bear.":
   - Parser: `rabbit gallop`, `fox alert`; the agent is wrong in both.
   - **v5: `setting: none`, three objs, no beats.** It read the text as an object-only scene prompt. The same failure appears on
     *negation* ("did not run. It stood still": stand is missed) and *relative* ("The fox, who had been sleeping, woke up and chased...").
   - Short, setting-less 1–2 sentence stories can fall into prompt mode because there is no input marker. On the 100 test stories this
     never happened (0 stories without beats).
2. **named**, "Rosie trotted to the pond. Max followed her. Rosie and Max drank together.":
   - Parser: nothing; it declines rosie, max and pond.
   - v5: `rosie: woman`, `max: man`, `walk to max "trot"` (wrong target), `max: walk follow rosie`, `rosie,max: eat "drink"`.
3. **unk_species**, "An otter slid into the river. A heron watched the otter. A hedgehog curled up under a bush.":
   - Parser: nothing; it declines all three animals.
   - v5: `otter: swim "slide"`, `heron: look at otter "watch"`, `hedgehog: lie to bush "curl up"`; all correct under SPEC_v5.
4. **negation2**, "The cat wanted to chase the mouse but it was too tired. The mouse did not notice the cat.":
   - Gold has no beats.
   - Parser invents `cat gallop chase mouse` and `mouse alert`.
   - v5 emits none; correct.
5. **clauses**, "While the zebras grazed, a lion crept closer, and when it pounced, the zebras scattered.":
   - Parser: 4 / 4, including both sync flags.
   - v5: `lion sneak toward zebras "creep"`, `lion jump toward zebras "pounce"`, `zebras run "scatter"`. It misses the backgrounded
     "grazed" and every `&`. Sync recall is v5's weakest beat field (0.26 on test_story).

**Other v5 slips.**
- dialogue: the rabbit's question gets the fox's line as its text.
- synonyms2: "cantered home" becomes two beats with garbled verbs "crant" / "caner", plus a duplicate `barn2`.

## 7. Speed (int8 fast bundle, node + onnxruntime-node 1.20.1, CPU, 2 threads, nice 15, batch 1)
`onnx_fast_run_v5.mjs` uses the same algorithm as `simple_gen_fast.js`: cached system prefix, chunked sessions,
`disable_quant_qdq=1`, last-position subset head.

| bundle | input | decode tok/s | prefill (median) | tokens / item | **time per item** (mean / median / max) |
|---|---|---|---|---|---|
| v4-fast | 30 v4 test prompts | 21.6 | 66 ms | 43 | 2.1 / 1.8 / 5.1 s |
| v5-fast | 30 v4 test prompts | 21.1 | 67 ms | 53 (+surround) | 2.6 / 2.0 / 6.6 s |
| v4-fast | 10 five-sentence test stories | 21.3 | 143 ms | 137 (scene only, no beats) | 6.5 / 5.8 / 14.4 s |
| **v5-fast** | **10 five-sentence test stories** | 20.7 | 143 ms | 268 | **13.1 / 12.5 / 17.5 s** |
| v5-fast | all 100 test stories | 20.7 | 131 ms | 256 | 12.5 / 11.2 / 38.2 s |

- **Per-token speed is the same** as v4 (−2 to −3%, from the larger 18k-token head versus 10.5k). The browser's WASM tok/s differ from
  node's, but the ratio should hold.
- **A story costs about 2× v4's time** because the output is about 2× longer (beats). Streaming the scene lines first, before the beats,
  keeps time-to-first-picture near v4.

## 8. Export and parity
`build_bundle_v5.sh` → **`web/models/smollm2-scene-v5-fast/`**, 144 MB.
- **Steps:**
  - `mlx_to_hf`;
  - `export_browser.py`: optimum fp32, with rope theta checked at 100000 in the graph;
  - `fast_v4/build_fast.py --layers dq8 --head sub`: the int8 per-channel weights of `model_int8wo`, the QUANT_v4 decision;
  - `split_chunks.py`: 10 chunks, with sha256 recorded in chunks.json.
- **Copied from v4:** the tokenizer and config files, unchanged.
- **New `vocab_subset.json`** with 18,097 ids, from `build_vocab_subset_v5.py`:
  - **The v4 subset misses tokens in 100 of 100 test_story gold outputs**, so v4's head cannot be reused.
  - The new subset is the v4 subset + all v5 train/valid output tokens + the tokens of the lowercased train/valid input words.
  - HF greedy never left the subset on test_story, surround30, nine or stress. On the v4 test it left it for 25 of 34,183 tokens.
- **`planner.json`:** spec v5, `max_new_tokens` 768, `max_seq` 768, plus notes on input and output.
- **Parity:**
  - **fp32 ONNX vs HF greedy: 20 / 20 test stories token-identical** (`onnx_parity_v5.py`, 254–387 tokens each).
  - **int8 fast bundle vs HF fp32:** 4 / 20 (24 / 100) stories byte-identical. Long outputs drift after a near-tie token. The metrics
    are equal: (who, motion) F1 0.662 vs 0.661; (who, motion, rel, target) 0.521 vs 0.537; validity 0.58 vs 0.63.
  - **Unsplit `model_int8wo.onnx` (python ORT) vs the chunked subset bundle:** also only 7 / 20 identical. The first divergence comes
    after 39–293 tokens. So the drift is numeric: int8 rounding plus different kernels (DQ+MatMul vs folded fp32) on near-tie tokens in
    long outputs. It is not caused by the subset head: HF greedy never leaves the subset on these stories.
  - For reference, v4 int8 was 78% identical on outputs about 50 tokens long.
- **Constrained decoding.** `constrained_v4.py` / `scene_constraint.js` know only v4 lines (no `surround`, `beat` or `scene`), so they
  **cannot** be used with v5. Do not enable the constrained/lookahead toggle for this bundle. Use free decoding plus repair.
  `scene_constraint.js` was not modified.

## 9. Integration points (not wired; `simple.html`, the v4 bundle and runtime files untouched)
- **Worker.** `simple_planner_worker_fast.js` should work unchanged with `modelId: "smollm2-scene-v5-fast"`: same chunk layout, session
  options and vmap mechanism.
- **Max tokens.** It reads `max_new_tokens` 768 from planner.json. Pass a smaller `maxNewTokens` (about 300) for plain scene prompts if
  you want to cap them.
- **Prompt format.** It is identical for prompts and stories: system `Convert the scene description into a scene graph.` plus the raw
  text, with **no marker**. The model decides. A prompt gives one scene with surround and no beats; a story gives scene / beat lines.
  - Short, setting-less 1–2 sentence stories can come back in prompt mode (stress example 1).
  - Suggested guard: if the text has 2 or more sentences and the output has no beat, show "no actions found". A story marker would be a
    v6 data change.
- **Sentence splitter.** Beats carry `s<N>` from `v5_common.split_sentences`. The page needs a JS port of its three rules:
  - split after `.!?` plus closing quotes, before an uppercase letter / digit / opening quote;
  - no split after Mr / Mrs / Ms / Dr / St / Prof / Mt;
  - no split between a quote ending in `.!?` and a speech tag (a `SPEECH_VERBS` word within 5 words).
  Use it to map sN back to the text for captions and highlighting.
- **Repair / leniency for v5.** The renderer must parse v5 output leniently. Needed fixes:
  - drop OOV words (as v4);
  - drop surround captions that repeat an obj or another role;
  - drop beats whose ids are undeclared in that scene (or declare them);
  - clamp sN to the sentence count;
  - keep at most 12 beats per scene;
  - drop self-targets;
  - repair bad ids.
  `repair_v4` alone deletes surround / beat lines, so run it per scene on the v4 lines only.

## 10. Assessment
- **v5 vs the parser on open stories: yes, by a wide margin.** On the hand-checked open stories v5 gets (who, motion) F1 0.66 against
  the parser's 0.03.
  - 92% of gold beats involve actors the parser cannot represent (people, robots, unlisted animals, objects).
  - Even on the parser's own 57 beats, v5 recalls 0.77 vs 0.19.
  - The parser is better only at sync on simple animal clauses (stress "clauses"), where v5's `&` recall is weak (0.26).
- **v5 is still well short of the teacher.** Luna's raw drafts reach 0.85 (who, motion) F1 against the gold they were corrected into,
  vs v5's 0.66.
  - The biggest gaps: rel / target (0.54 vs 0.78 F1), sync recall, and 37% strictly-invalid raw outputs (mostly repairable).
  - Prompt-mode collapse on very short abstract stories.
- **Does v5 hold v4 quality: mostly, but not fully.**
  - Obj, caption, anim and far F1 hold within about 1 point; valid after repair is 0.998.
  - **Rel F1 regresses about 5 points** (0.589 vs 0.637 free; 0.578 vs 0.627 with repair), from over-produced `left_of` / `on`.
  - Layer F1 −1.5 points after repair; none-recall is lower (n = 26).
  - If the v4 rel quality matters for plain prompts, options are: keep v4 for scene prompts and v5 for stories, or retrain v5 with
    stories' positional rels thinned or a 4th epoch. Neither was tried; no test tuning.
- **Surround:** v5 beats the keyword rules on the ceiling decision (0.83 vs 0.67 on surround30; 0.96 vs 0.84 on story scenes) and on
  matching gold captions. Every caption it wrote was in-vocab.

## 10b. Files
- **Scripts:** `train_run_v5.py`, `dev_select_v5.py`, `final_eval_v5.py`, `story_eval_v5.py`, `run_story_eval_v5.py`,
  `surround_rules_v5.mjs`, `build_vocab_subset_v5.py`, `build_bundle_v5.sh`, `onnx_parity_v5.py`, `onnx_fast_prep_v5.py`,
  `onnx_fast_run_v5.mjs`.
- **Runs:**
  - `runs/smollm2-scene-v5/` (log, adapters, `dev_select.json`), `runs/smollm2-scene-v5_ep{1,2,3}/` (HF);
  - `runs/quant_v5/` (fp32 / int8wo ONNX, dq8_sub, subset);
  - `runs/v5_eval/`:
    - `ep3/*.jsonl` (preds), `ep3/scores.json`;
    - `story_test.json`, `parser_ir.json`;
    - `int8_*.jsonl`, `parity_*.json`.
- **Bundle:** `web/models/smollm2-scene-v5-fast/`.
