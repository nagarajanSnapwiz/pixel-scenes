# Browser quantisation of the SmolLM2-135M scene planner

Goal: smallest browser ONNX whose output stays close to fp32, measured plain and with constrained decoding + repair.
Scope note: this covers the v3 (SPEC v3) model family. The v3r checkpoint (`runs/smollm2-scene-v3r`, retrained with the rope_theta fix) is used for the full-test numbers; the SPEC v4 model is exported separately by another agent. **`webapp/models/` and `planner.json` were NOT changed by this work** (bundle finalisation was deferred to the v4 build).

## 1. Where the bytes were (existing `model_q4.onnx`, 220 MB; `quant_inspect.py`, `runs/quant/inspect_existing.txt`)
| tensor | fp32 graph | q4 (block 16, asym, fp32 scales) |
|---|---|---|
| `model.embed_tokens.weight` 49152x576 (Gather) | 113.3 MB | **113.3 MB, still fp32** (the quantiser only touches MatMul) |
| lm_head weight (transposed duplicate of the tied embedding) 576x49152 | 113.3 MB | 22.1 MB (Q4 14.2 + fp32 scales 7.1 + zero points 0.9) |
| 210 decoder projections (q,k,v,o,gate,up,down) | 3.5 MB each, 424 MB in all | ~63 MB + about 2 bits/weight of fp32 scales/zero points at block 16 |
| 61 activation MatMuls, norms, RoPE tables | small | small |

So: **52% of the q4 file is the fp32 embedding Gather**; the tied embedding is stored twice in the fp32 graph (Gather table + lm_head copy) and the lm_head copy is the only one quantised; block 16 with fp32 scales costs 6.5 bits/weight instead of ~4.5. q4f16 (147 MB) just halves those fp32 leftovers (embedding to fp16 56.6 MB).

## 2. What was built (`quant_build.py`, `export_browser.py`)
Everything is graph surgery on the fp32 ONNX using only ops that onnxruntime-web 1.20.1 WASM runs. Tested op support (tiny graphs run in ort-web 1.20.1 WASM under node, `runs/quant/web_check/`):

| op / pattern | ort-web 1.20.1 WASM |
|---|---|
| MatMulNBits 4-bit (sym and asym with zero points), fp16 scales stored + Cast to fp32 | works |
| MatMulNBits 8-bit | **fails** (not supported in 1.20) |
| GatherBlockQuantized (quantised embedding) | **fails** |
| DequantizeLinear (per-channel int8) + MatMul | works (not constant-folded, see speed below) |
| DynamicQuantizeLinear + MatMulInteger (what transformers.js calls `q8`) | works, and is by far the fastest on WASM |
| uint8 Gather + BitShift (nibble unpack), `And` on uint8 | works / `And` is bool-only |

Recipes (names are `quant_build.py` specs):
* **table: q4** (default). The embedding and lm_head are one table: the lm_head's MatMulNBits weight `[49152, K/blk, blk/2]` has exactly the row-blockwise layout of the embedding, so the embedding becomes `Gather(Q4 rows) -> BitShift nibble unpack -> (q - zp) * scale` on the *same* initializers (no GatherBlockQuantized needed). Saves 113 MB plus the duplicate.
* **table: i8**: one int8 table with per-row scales; embedding = Gather+Cast+Mul, lm_head = DequantizeLinear + Gemm(transB).
* **layers**: q4 MatMulNBits (block 32/64/128, asym or sym), or int8 per-output-channel `DequantizeLinear + MatMul` ("int8 weight-only", `int8wo`); mixed: `attn:i8`, `edge8:N` (first and last N decoder layers int8, rest q4).
* scales are stored fp16 and cast to fp32 at load (`f16s`), compute stays fp32 (WASM has no fp16 kernels).
* `dyn:1`: onnxruntime `quantize_dynamic` (MatMul + Gather, uint8, per-channel) = `int8dyn`.

`export_browser.py HF_DIR OUT_DIR --recipe NAME [--rope-theta X]` is the reusable pipeline (optimum export -> fp32 ONNX -> recipe -> tokenizer/config copy). It reads the RoPE frequency constant back out of the exported graph and aborts if theta differs from the requested / configured value. `quant_eval.py` runs the greedy loop (onnxruntime CPU, 2 threads, `nice 15 taskpolicy -b`) with `constrained.SceneConstraint` applied to the logits and `repair.repair_scene_graph` on the text; `quant_report.py` aggregates.

All variants load and run in **onnxruntime-web 1.20.1 WASM** (one prefill + decode steps in node; first-token top-3 equals the python-ORT result for every variant except the int8-dynamic ones, `runs/quant/web_check/*.log`). They were not run in a browser or on WebGPU by me. Orchestrator's browser test: `q4_b32` (asym zero points) loads in Chrome but fails on WebGPU (`MatMulNBits ... cannot convert shape`), so no variant here is verified for WebGPU; planner.json should list `"webgpu": []` for these files (a symmetric no-zero-point variant `q4_b32_sym`, 77 MB, was built but not tried on WebGPU).

## 3. Pilot: 100 frozen test items, v3 model (`runs/quant/test100_ids.json`, `runs/quant/summary.json`)
Greedy, max 256 new tokens, onnxruntime CPU 2 threads. "ident%" = byte-identical raw output vs fp32 in the same mode. con = constrained decoding, then repair. Plain is raw (no repair).

| variant | MB | plain ident% | valid% | obj F1 | rel F1 | size acc | con ident% | con+repair valid% | obj F1 | rel F1 | size acc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | 653 | 100 | 87 | 0.771 | 0.733 | 0.903 | 100 | 100 | 0.808 | 0.713 | 0.911 |
| int8wo (int8 W-only, int8 table) | 137 | 74 | 88 | 0.764 | 0.766 | 0.914 | 74 | 100 | 0.808 | 0.726 | 0.923 |
| q4_b32i8tab (q4 b32 layers, int8 table) | 92 | 37 | 83 | 0.722 | 0.600 | 0.886 | 37 | 100 | 0.792 | 0.567 | 0.889 |
| mix_edge8 (q4 b32, first/last 2 layers int8) | 86 | 33 | 83 | 0.694 | 0.778 | 0.914 | 33 | 100 | 0.787 | 0.661 | 0.930 |
| q4_b32 (tied q4 table) | 80 | 37 | 83 | 0.707 | 0.687 | 0.925 | 38 | 100 | 0.777 | 0.638 | 0.929 |
| q4_b64 (table block 64) | 74 | 26 | 83 | 0.695 | 0.582 | 0.884 | 26 | 100 | 0.765 | 0.555 | 0.904 |
| int8dyn (MatMulInteger, uint8 per-channel) | 166 | 29 | 89 | 0.710 | 0.649 | 0.894 | 29 | 100 | 0.771 | 0.651 | 0.889 |

Not evaluated (orchestrator trimmed the chain for time; all were built, size listed, and run in ort-web): q4_b32_sym 77 MB, q4_b128 77 MB (K=576 is not a multiple of 128, so padding makes it larger than b64), mix_attn8 91 MB; the previously shipped q4 (block 16, fp32 scales, 220 MB) and q4f16 (147 MB) were measured earlier on 50 items only (42% identical, obj F1 0.766 vs 0.809 fp32, RESULTS.md section 6).
100 items is a small sample: rel F1 in particular moves by +-0.05 between variants (q4_b64's 0.555 is the only clear outlier). The pilot was used to pick the three recipes for the full test.

## 4. Full test (all 597 items), v3r model (RoPE 100000, `runs/smollm2-scene-v3r`), fp32 and three recipes
Check first: the v3r fp32 ONNX equals HF greedy token-for-token on 30 dev items (30/30, `runs/quant/verify_v3r.log`); the exported graph has theta 100000.1 (the check built into `export_browser.py`). Same loop, CPU 2 threads, `nice 15 taskpolicy -b`, one model process at a time, other jobs (mlx training, another agent's evals, macOS mediaanalysisd) running at times, so **tok/s is only comparable roughly** (it ranges 8-16 for the same graph depending on load; fp32 ran in quieter periods than some quantised ones).

| model | MB | plain: ident% | valid% | obj F1 | cap F1 | rel F1 | layer F1 | size acc | tok/s | con+repair: ident% (raw con) | valid% | obj F1 | cap F1 | rel F1 | layer F1 | size acc | tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 (ORT) | 653 | 100 | 88.3 | 0.781 | 0.620 | 0.615 | 0.774 | 0.901 | 11.6 | 100 | 100 | 0.809 | 0.641 | 0.609 | 0.790 | 0.904 | 16.4 |
| int8wo | 137 | 74.4 | 86.4 | 0.774 | 0.610 | 0.635 | 0.772 | 0.899 | 14.0 | 74.4 | 100 | 0.805 | 0.633 | 0.617 | 0.794 | 0.902 | 13.4 |
| mix_edge8 | 86 | 28.8 | 88.4 | 0.738 | 0.577 | 0.650 | 0.724 | 0.889 | 11.2 | 28.5 | 99.8 | 0.779 | 0.610 | 0.617 | 0.751 | 0.890 | 10.5 |
| q4_b32 | 80 | 28.1 | 85.8 | 0.727 | 0.560 | 0.669 | 0.690 | 0.889 | 10.3 | 28.1 | 99.8 | 0.774 | 0.592 | 0.613 | 0.742 | 0.890 | 8.4 |

Raw constrained output is already 99.0-99.7% valid (dead ends: 0 for every model); repair then fixes the last few. Repair alone on the plain output gives nearly the same numbers (fp32 0.809 obj F1; int8wo 0.809; mix_edge8 0.777; q4_b32 0.774), i.e. on this test set most of the gain over plain comes from repair, constraint adds at most +0.6 point of caption F1.

Per-source rel F1, constrained + repair:
| model | pickapic_raw (60) | localized_narratives (69) | t2i_compbench_spatial (90) | pickapic (198) | coco (140) | partiprompts (40) |
|---|---|---|---|---|---|---|
| fp32 | 0.550 | 0.466 | 0.822 | 0.510 | 0.672 | 0.703 |
| int8wo | 0.465 | 0.484 | 0.833 | 0.526 | 0.685 | 0.686 |
| mix_edge8 | 0.640 | 0.509 | 0.831 | 0.440 | 0.627 | 0.647 |
| q4_b32 | 0.643 | 0.455 | 0.854 | 0.487 | 0.642 | 0.667 |

What the full test says:
* int8 weight-only is statistically indistinguishable from fp32 on the scored metrics (obj F1 -0.4 pt, rel +0.8, size acc -0.2) and reproduces 74% of outputs byte for byte (the earlier q4 files: 28-42%).
* Both 4-bit recipes lose about 3-3.5 points of object F1 and 3-5 points of caption F1 after constraint+repair (more objects dropped / re-worded), but rel F1 does not move beyond noise (0.61-0.62 everywhere after repair; raw plain rel F1 is 0.62-0.67, i.e. not lower).
* mix_edge8 buys +0.5 pt obj F1 over q4_b32 for +6 MB (+7%) and slower decode; it is not a real improvement at this sample size.
* Block 64 (pilot) hurt rel F1 clearly; the 4-bit tied embedding itself seems to cost little: q4_b32 and q4_b32i8tab (int8 table, +12 MB) were within pilot noise of each other.

## 5. Speed in onnxruntime-web 1.20.1 WASM (node, 2 threads, loaded machine, one prompt of ~60 tokens, mean ms/decoded token, `web_check/*.log`)
| file | ms/tok |
|---|---|
| int8dyn (MatMulInteger) | **83-144** |
| q4_b32 | 360-520 |
| mix_edge8 | 380-560 |
| int8wo (DequantizeLinear+MatMul) | 560-810 |
The int8wo graph keeps the int8 weights but ORT does not fold the DequantizeLinear nodes, so each step dequantises 106M weights: about 1.5x slower than q4 on WASM. The MatMulInteger path (`int8dyn`, what transformers.js ships as `q8`) is about 4x faster than q4 in WASM, at 166 MB, but its quality is no better than the 4-bit files (pilot: 29% identical, con+repair obj F1 0.771 vs 0.808 fp32, because it also quantises activations dynamically); on python ORT CPU it also ran about 2x faster plain (35 vs 14-21 tok/s).

## 6. Recommendation
* **Quality floor (within ~1 pt obj F1 of fp32 constrained): `int8wo`, 137 MB** (obj 0.805 vs 0.809, rel 0.617 vs 0.609, 74% identical). It is the smallest variant that meets the floor, but it is also the slowest on WASM (see section 5).
* **Top two per MB** (obj F1 / MB, rel F1 / MB): `q4_b32` (0.0097 / 0.0077) and `mix_edge8` (0.0091 / 0.0072); `int8wo` is 0.0059 / 0.0045 and fp32 0.0012 / 0.0009. They are 80 and 86 MB and 3 points of object F1 behind; `q4_b64` has the best obj/MB in the pilot but the worst rel F1 and is excluded. Prefer `q4_b32` over `mix_edge8` (6 MB smaller, within noise).
* So: ship `q4_b32` (80 MB) if download size is the constraint and a 3-point object-F1 loss (all other metrics flat) is acceptable; ship `int8wo` (137 MB) to stay at fp32 quality; if WASM decode speed matters most `int8dyn` (166 MB) is about 4x faster than q4 but has the same 3-4 point object-F1 loss as the 4-bit files, so it only makes sense if the q4 files are too slow in the browser.
* Naming for transformers.js: it picks `onnx/model_<suffix>.onnx` from `dtype`; `q4` -> `model_q4.onnx`, `int8` -> `model_int8.onnx`, `q8` -> `model_quantized.onnx`. Using `export_browser.py --out-name model_q4.onnx` keeps planner.json `dtype`/`files` consistent. planner.json should list `"webgpu": []` for these files.
* Recipe to re-run on a new model: `export_browser.py HF_DIR OUT_DIR --recipe q4_b32 --out-name model_q4.onnx` (or `--recipe int8wo --out-name model_int8.onnx`); it checks rope_theta against the graph.

## 7. Files
`quant_inspect.py`, `quant_build.py`, `export_browser.py`, `quant_eval.py`, `quant_busy.py`, `quant_report.py`; `runs/quant/` holds `onnx/` (v3 pilot variants), `v3r/` (v3r fp32 + three recipes, tokenizer/config), `gen/` and `gen597/` (raw generations, per item), `summary.json` / `summary597.json`, `web_check/` (ort-web 1.20.1 tests), `test100_ids.json`, `test597_ids.json`, `verify_v3r.log`. The bundle under `webapp/models/smollm2-scene/` still holds the earlier v3 model.onnx / model_q4 / model_q4f16 files untouched.
