---
license: apache-2.0
base_model: HuggingFaceTB/SmolLM2-135M-Instruct
language: [en]
tags: [scene-graph, text-to-scene, pixel-art, onnx]
---

# smollm2-scene-v4-fast

Turns a short English prompt into a SPEC v4 scene graph (setting, time, weather, layers, objects with size/count/animation, relations) for the Pixel Scenes renderer. Format: [training/SPEC.md](../../../training/SPEC.md).

- **Base model:** [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) (Apache-2.0), full fine-tune (lr 5e-5, 3 epochs, batch 16, MLX).
- **Training data:** 9,531 train / 398 dev / 594 test prompts from Pick-a-Pic v2, COCO Captions, Localized Narratives, PartiPrompts, T2I-CompBench, DiffusionDB and Visual Genome (see [ATTRIBUTION.md](../../../ATTRIBUTION.md)). Target graphs were written by OpenAI `gpt-6-luna` (`training/label_v4.py`) and checked by a validator; no human review.
- **Format of this bundle:** ONNX int8 weights in 10 chunks, a 10,536-token output head (tokens the grammar can emit), stock SmolLM2 tokenizer. The browser folds int8 to fp32 at load ([docs/FAST_PLANNER.md](../../../docs/FAST_PLANNER.md)); 98.9% of outputs are identical to the unsplit int8 model.

## Results (test, 594 prompts, constrained decoding + repair)

| valid | obj F1 | caption F1 | layer F1 | rel F1 | anim acc | size acc |
|---|---|---|---|---|---|---|
| 1.000 | 0.818 | 0.658 | 0.810 | 0.615 | 0.954 | 0.881 |

Scores are against the labeller's graphs, not human labels. Details: [training/RESULTS_v4.md](../../../training/RESULTS_v4.md).

## Limits

- English only; long prompts are truncated to the trained length.
- Relations are the weakest part (F1 0.62); `on far` relations are rarely right.
- Object captions are limited to the sprite model's vocabulary, so unusual objects map to the nearest known word.
- Inherits the biases of the source prompts and of the labeller. Not meant for anything beyond drawing pictures.

## License

Apache-2.0 (see [LICENSE](../../../LICENSE) and [NOTICE](../../../NOTICE)). Training data attributions, including the CC BY 4.0 notices for COCO, Localized Narratives and Visual Genome, are in [ATTRIBUTION.md](../../../ATTRIBUTION.md).
