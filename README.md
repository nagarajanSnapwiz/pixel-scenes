# Pixel Scenes

Type a sentence, get an animated 2.5D pixel-art scene, entirely in the browser on the CPU (WebAssembly, no server, no GPU).

**Live:** https://nagarajansnapwiz.github.io/pixel-scenes/

![Expanded scene](docs/screens/sharp2_expanded.png)

## How it works

```
prompt ──► planner (SmolLM2-135M fine-tune, 143 MB, WASM)
              │  scene graph:  setting / time / weather, layers (sky, far ~shape, ground …),
              │                objects (caption, count, size, ~animation), relations
              ▼
         compiler (scene_compiler.js) ── repairs the graph, picks layer colours, places objects
              ▼
         sprites (AnticPan/mini-pixel-art l-p1 diffusion, 35 MB, WASM) ── one 16×16 sprite per caption, shared by all samples
              ▼
         renderer (scene_render.js + scene_anim.js + scene_horizon.js) ── bands, horizons, contact-aware layout,
                                                                          Scale2x/3x sprite enlargement, 12-tick animation
```

* **Planner**: SmolLM2-135M-Instruct fine-tuned on ~9.5k prompt → scene-graph pairs (spec: [training/SPEC.md](training/SPEC.md), results: [training/RESULTS_v4.md](training/RESULTS_v4.md)). In the browser the int8 weights are folded to fp32 once at load and the model is split into 10 chunks, which makes decoding ~20× faster than the stock int8 path with the same outputs ([docs/FAST_PLANNER.md](docs/FAST_PLANNER.md)).
* **Sprites**: [AnticPan/mini-pixel-art](https://huggingface.co/AnticPan/mini-pixel-art) (`l-p1`), loaded from Hugging Face at a pinned revision.
* **Everything else is deterministic code**: layout, horizons, colour grading (OKLab, aerial perspective, figure/ground contrast — `scene_aesthetics.js`) and animation (breathe, sway, bob, flicker + flame sway, patrol).
* Model files are cached in the browser (Cache API, content-hashed), so a revisit downloads nothing.

## Pages

| Page | What it is |
|---|---|
| `web/pixel-scene/simple.html` | The app: 1–4 sampled plans per prompt, expand, edit the scene graph and drag objects. |
| `web/pixel-scene/index.html` | Developer studio: graph editor, layout inspector, sprite gallery. Expects the older `smollm2-scene-v4` int8 bundle (not in this repo) and falls back to an untuned few-shot planner. |
| `web/pixel-scene/aesthetics_grid.html` | Before/after grid for the colour grading on 30 test scenes. |
| `web/pixel-scene/bench_planner.html` | Planner speed benchmark. |

## Run locally

```bash
python3 tools/serve.py                 # http://localhost:8765/pixel-scene/simple.html
npm test                               # compiler, animation and colour-grading unit tests (no install needed)
npm install && npm run test:browser    # headless-Chrome page checks (needs Google Chrome; tools/serve.py running)
```

The dev server sends the COOP/COEP headers WASM threads need. On static hosts such as GitHub Pages, `coi-serviceworker.js` adds them through a service worker (the page reloads once on the first visit).

## Repository layout

```
web/                  everything GitHub Pages serves
  pixel-scene/        pages, renderer, compiler, workers, tests
  models/smollm2-scene-v4-fast/   planner bundle (10 ONNX chunks + tokenizer + token subset)
training/             labelling, SFT data building, training, quantisation and evaluation scripts + write-ups
  fast_v4/            browser speed work (chunking, vocab subset, benchmarks, accuracy gate)
tools/                dev server, optional surge.sh deploy
docs/                 fast planner notes, screenshots
```

Training data, labels and checkpoints are not included; the scripts in `training/` expect them under `$SCENE_PROJECT` (see [training/README.md](training/README.md)).

## License and credits

Code and planner weights: [Apache-2.0](LICENSE). Third-party notices are in [NOTICE](NOTICE). Dataset and model attributions, including the CC BY 4.0 notices, are in [ATTRIBUTION.md](ATTRIBUTION.md). Planner model card: [web/models/smollm2-scene-v4-fast/README.md](web/models/smollm2-scene-v4-fast/README.md).

* Planner base model: [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) (Apache-2.0).
* Sprite model: [AnticPan/mini-pixel-art](https://huggingface.co/AnticPan/mini-pixel-art) (MIT).
* Training prompts: Pick-a-Pic v2, COCO Captions, Localized Narratives, PartiPrompts, T2I-CompBench, DiffusionDB, Visual Genome. Labels were written by an OpenAI model.
* Runtime: [onnxruntime-web](https://github.com/microsoft/onnxruntime) (MIT), [transformers.js](https://github.com/huggingface/transformers.js) (Apache-2.0, tokenizer).
* [coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker) (MIT).
