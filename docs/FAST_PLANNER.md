# smollm2-scene-v4-fast -- same planner, ~17x faster decode in the browser

Same weights as `smollm2-scene-v4` (int8 per-channel weight-only, bit-identical dequantised values). Nothing about the model changed; only how ORT executes it.
Measured in headless Chrome (Apple M-series), 20 fixed test prompts, greedy, see `experiments/scene_graph/fast_v4/results/` and the table at the bottom.

## Why the shipped int8 is slow (profile)
Decode is ~148 ms/token regardless of batch (1 or 4) and nearly regardless of threads, prefill of 33 tokens only ~235 ms. Ablation (same graph, only the weight handling changed):

| graph / session | decode ms/token (2 threads) |
|---|---|
| shipped `model_int8.onnx` (int8 + DequantizeLinear), ort-web 1.20.1 / 1.22.0-dev (the one bundled in transformers.js 3.4) / 1.23 / 1.24 | **144-156** |
| same, ort-web 1.31.1 (DQ+MatMul fused to an 8-bit MatMulNBits kernel) | 75 |
| same file, `session.disable_quant_qdq=1` (ORT folds DequantizeLinear into fp32 weights at load) | **7.3** (1.20.1, 1.22-dev, 1.31) |
| fp32 weights stored in the file (no DQ at all, 455 MB) | 7.8 |
ORT never constant-folds DequantizeLinear (it keeps the QDQ pattern), so every decode step re-dequantised all 106 M weights in one thread (~140 ms) while the actual fp32 matmuls take ~7 ms. Threads, batch size, tensor wrapping in simple_gen.js, KV copies, lm_head are all small next to that. (No in-WASM per-op profiler is exposed by ort-web; the numbers above are the ablation.)

## What the fast bundle does
1. `session.disable_quant_qdq = "1"`: ORT dequantises int8 -> fp32 **once at load**. Decode 148 -> 7 ms/token. Cost: weights live as fp32 (424 MB) in the wasm heap.
2. The graph is cut into 10 chunk graphs (`onnx/chunks.json`, `model_c0..c9.onnx`, 3 layers each; bit-identical to the monolith, verified) and the sessions are created one after the other. Creating the folded monolith peaks at ~1.3 GB wasm heap; chunked creation peaks ~0.75 GB (wasm memory never shrinks, so the high-water mark is what the phone pays). Speed is the same (6.7 ms/token for 3..15 chunks).
3. Logits for the LAST position only and only for `vocab_subset.json` (10,536 of 49,152 tokens: every token of every sft_v4 output + every token of the tokenisation of every word of mini-pixel-art/vocab.json with/without leading space + byte singletons + EOS). Output `logits` is `[B,1,10536]`; token id = `vocab_subset[argmaxIndex]`. Embedding input still uses the full table. Prefill no longer projects the prompt positions (exact), the lm_head costs 5x less.
4. The constant prefix (system line + `<|im_start|>user\n`, 17 tokens) is run once per session (`planner.warmPrefix()`); its KV is reused (tiled over the batch) for every prompt. Exact equivalent, ~35% fewer prefill tokens.

## What the page / worker must change (simple.html / simple_planner_worker.js are NOT edited by this work)
* `simple_planner_worker.js` -> `simple_planner_worker_fast.js` (same message protocol: init/progress/ready, generate/gen/row/done; `done` additionally carries `prefixLen`). In simple.html: `planner = new Worker("./simple_planner_worker_fast.js", { type: "module" });` and `PLANNER_ID` default `"smollm2-scene-v4-fast"`; `EST_PLANNER_BYTES` 140.5e6 -> 146.3e6 (bundle is +6 MB: the subset lm_head table).
* The worker imports onnxruntime-web **directly**: `planner.json -> fast.ort` = `https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/` (`ort.wasm.min.mjs`, `wasmPaths` = same dir, `numThreads` = the page's planner thread count, `proxy=false`). transformers.js 3.4.0 is only used for the tokenizer + chat template (it keeps its own bundled ort-web for that; nothing else changes). The page already needs cross-origin isolation for >1 thread. Thread counts: 2 is enough (6.6 ms/token vs 8.7 at 1 and ~6 at 4).
* `simple_gen_fast.js` is the drop-in sibling of `simple_gen.js`: `generateBatchFast({planner, messages, rows, maxNewTokens, onRow, onStep})` has the same row specs / callbacks / return value. Greedy and sampled rows run on the subset logits and are mapped back through the logits index map (`vmap = Int32Array(vocab_subset.json)`; token id = `vmap[idx]`). Rows sample from the subset only (words outside the sprite vocabulary cannot be emitted).
* If a page keeps using transformers.js for the model instead: the one-line win that needs NO new files is `AutoModelForCausalLM.from_pretrained(id, { device:"wasm", dtype:"int8", session_options:{ extra:{ session:{ disable_quant_qdq:"1" } } } })` on the existing `smollm2-scene-v4` bundle (148 -> 7 ms/token, same ort-web 1.22-dev, measured), at ~+0.8 GB wasm heap (monolith creation peak); the chunked bundle is the phone-friendly version of the same idea.
* Low-memory switch: add `"session.disable_prepacking":"1"` to `fast.session` in planner.json: wasm heap ~640 MB instead of ~750 MB, decode 16 ms/token instead of 7 (still 9x faster than shipped).

## Accuracy gate (200 fixed test ids `runs/quant/test200_v4_ids.json` + 68 probes, greedy, unconstrained as in simple_gen.js)
Reference = current shipped int8 on the same loop (native ORT and, for 40 items, browser ort-web 1.22-dev: 40/40 identical to each other).
| variant | identical test / probe | obj F1 raw / +repair | cap F1 | rel F1 | layer F1 | anim acc | far F1 | probe far F1 |
|---|---|---|---|---|---|---|---|---|
| shipped int8 | - | 0.783 / 0.804 | 0.634 / 0.657 | 0.661 / 0.643 | 0.814 / 0.840 | 0.949 / 0.952 | 0.783 | 0.930 |
| fast (browser, ort-web 1.23.2 and 1.31.1 give the same 268 outputs, 10 chunks, subset head, prefix cache) | 99.0% / 98.5% | 0.784 / 0.805 | 0.634 / 0.658 | 0.661 / 0.643 | 0.814 / 0.840 | 0.949 / 0.952 | 0.783 | 0.930 |
Last-position-only head: 100% identical. The 3 differing outputs are items where the full-vocab argmax was a token outside the subset (e.g. ` grey`, ` dwellings`, free words that are not sprite-vocabulary words); over all 594 test + 398 dev + 68 probe prompts that happens in 45/1060 items (111 of 51,671 decode steps, 0.2%).

## Benchmark (headless Chrome 157 on Apple M-series, nice 15, 20 fixed test prompts `runs/quant/test200_v4_ids.json[:20]`, batch rows are identical greedy rows, 40.1 generated tokens/prompt on average)
Baseline = shipped `smollm2-scene-v4/onnx/model_int8.onnx` through ort-web 1.22.0-dev (the build bundled in transformers.js 3.4.0; 1.20.1 gives the same numbers). Fast = this bundle, ort-web 1.23.2. "wasm+js MB" = `performance.measureUserAgentSpecificMemory()` after load / after the run (wasm heap never shrinks).
| threads | batch | baseline prefill / ms per step / total per prompt | fast prefill / ms per step / total per prompt | speedup (total) |
|---|---|---|---|---|
| 1 | 1 | 353 ms / 147 ms / 6255 ms | 96 / 8.7 / 444 | 14x |
| 1 | 4 | 960 / 177 / 8065 | 371 / 22.4 / 1270 | 6.4x |
| 2 | 1 | 253 / 149 / 6246 | 51 / 6.6 / 318 | 20x |
| 2 | 4 | 561 / 162 / 7044 | 193 / 14.3 / 767 | 9x |
| 4 | 1 | 202 / 149 / 6192 | 30 / 6.5 / 291 | 21x |
| 4 | 4 | 364 / 156 / 6632 | 104 / 11.0 / 544 | 12x |
Memory (wasm+js after load / after run, 2 threads, batch 1): baseline 369 / 455 MB (batch 4: 580 at the end); fast 756 / 764 MB (batch 4: 785); fast low-memory (`disable_prepacking`) 654 / 661 MB at 16 ms/token; monolith (unchunked) folded graph 955 MB (subset head) / 1203 MB (full head). Load time: baseline ~0.9 s, fast ~1.0 s (+ 10 sequential fetches).
Other measurements: prefix KV cache saves 35 ms of prefill (86 -> 51 ms, 2 threads); `freeDimensionOverrides`, `graphOptimizationLevel extended`, `enableCpuMemArena:false/enableMemPattern:false` give no change in decode; ort-web 1.31.1 on the UNCHANGED shipped file gives 75 ms/token (about 2x) without any model change; 8-bit MatMulNBits (block 32/64, works from ort-web 1.23) is 70 ms/token and only 79% identical (blockwise re-quantisation) -> not used. WebGPU (headless Chrome, Apple GPU, ort-web 1.23.2, int8 graph with DQ, subset head): 34-45 ms/token, slower than the folded WASM path; fp16 WebGPU export did not convert cleanly and was not benchmarked (output correctness on WebGPU was not checked either).
