# Training and evaluation

Scripts that produced the SPEC v4 planner shipped in `web/models/smollm2-scene-v4-fast/`. They are research scripts, kept as they were run; datasets, labels and checkpoints are not in this repository.

| Step | Scripts | Write-up |
|---|---|---|
| Scene-graph format | `validate.py`, `validate_v4.py` | [SPEC.md](SPEC.md) (v4), [SPEC_v3.md](SPEC_v3.md) |
| Labelling (LLM labeller → v4 graphs) | `label_v4.py`, `mine_extra.py`, `run_label_v4_all.py`, `fix_agent_dir_v4.py` | |
| SFT data | `build_sft_v4.py` | |
| Training (MLX LoRA on SmolLM2-135M-Instruct) | `train_run_v4.py`, `mlx_lora_shim.py` | [RESULTS_v4.md](RESULTS_v4.md) |
| Decoding / repair | `constrained_v4.py`, `repair_v4.py` | [CONSTRAINED.md](CONSTRAINED.md) |
| Evaluation | `eval_lib_v4.py`, `final_eval_v4.py`, `run_v4_dev.sh`, `run_v4_test.sh`, `test_v4.py` | [RESULTS_v4.md](RESULTS_v4.md) |
| Quantisation for the browser | `v4_parity.py`, `v4_speed.py` | [QUANT_v4.md](QUANT_v4.md), [QUANT.md](QUANT.md) |
| Fast browser planner | `fast_v4/` (`build_fast.py`, `split_chunks.py`, `build_vocab_subset.py`, `score_gate.py`, `bench_driver.mjs`) | [../docs/FAST_PLANNER.md](../docs/FAST_PLANNER.md) |
| Animation / horizon priors | `build_vocab_priors.py` → `web/pixel-scene/vocab_priors.json` | |

Most scripts resolve data relative to the original project layout:

```
$SCENE_PROJECT/
  data/scene_graph/{labels_v4,splits_v4,sft_v4,cache_v4}/
  data/caption_corpora/raw/mini-pixel-art/vocab.json
  experiments/scene_graph/        (these scripts)
  experiments/scene_graph/runs/   (checkpoints, ONNX exports)
```

Set `SCENE_PROJECT` to that folder (several scripts default to `..`). The labelling scripts call an OpenAI model and read `OPENAI_API_KEY` from the environment or a local `.env`, which is git-ignored.

`SCENE_PROJECT=/path/to/project npm test` additionally runs the compiler sweep over the pilot labels.
