---
license: apache-2.0
base_model: HuggingFaceTB/SmolLM2-135M-Instruct
language: [en]
tags: [scene-graph, text-to-scene, story, pixel-art, onnx]
---

# smollm2-scene-v5-fast

Turns a short English scene prompt OR a 2-7 sentence story into a SPEC v5 scene graph for the Pixel Scenes renderer: v4 lines (setting, layers,
objects, relations) plus `surround` lines (decorative sprites) and, for stories, `beat` lines (who does what, to whom, in which sentence) and
`scene` separators. Format: [training/SPEC_v5.md](../../../training/SPEC_v5.md).

- **Base model:** SmolLM2-135M-Instruct (Apache-2.0), full fine-tune (lr 5e-5, 3 epochs, batch 16, max_seq 768, MLX), epoch 3.
- **Training data:** the v4 prompts with surround lines added (9,531) + 8,072 generated stories; labels by `gpt-6-luna` (no human review);
  test stories and the surround test set are hand-checked ([training/DATA_v5.md](../../../training/DATA_v5.md)).
- **Bundle:** int8 weights in 10 chunk graphs (folded to fp32 at load), an 18,097-token output head (vocab_subset.json), stock SmolLM2 tokenizer.
  Same runtime as smollm2-scene-v4-fast (`simple_planner_worker_fast.js`). Free greedy decoding only: the v4 constrained decoder does not know v5 lines.
- **Input:** raw text, no marker; beats index sentences with the SPEC v5 splitter (`training/v5_common.split_sentences`), which the page must port.

## Results (test sets; details in [training/RESULTS_v5.md](../../../training/RESULTS_v5.md))

| set | metric | v5 |
|---|---|---|
| v4 test (594 prompts, surround stripped, + repair) | obj / rel / layer F1 | 0.811 / 0.578 / 0.795 (v4: 0.817 / 0.627 / 0.810) |
| test_story (100 hand-checked stories) | (who, motion) F1 / + rel, target | 0.661 / 0.537 (teacher drafts 0.852 / 0.781) |
| test_surround30 | ceiling decision acc / captions in vocab | 0.833 / 100% |

## Limits

- Relations on plain prompts are about 5 points weaker than v4; sync (`&`) recall in stories is low; about a third of raw story outputs need a
  lenient parse / repair (undeclared beat ids, duplicate surround captions, out-of-vocab words).
- Very short stories with no place can come back as a single scene with no beats.
- English only; scores are against labeller graphs or hand-corrected labeller drafts. Not meant for anything beyond drawing pictures.

## License

Apache-2.0 (see [LICENSE](../../../LICENSE) and [NOTICE](../../../NOTICE)); data attributions in [ATTRIBUTION.md](../../../ATTRIBUTION.md).
