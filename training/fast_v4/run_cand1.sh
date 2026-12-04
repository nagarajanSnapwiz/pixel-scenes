#!/bin/zsh
R=experiments/scene_graph/runs/quant/v4_fast; VM=experiments/scene_graph/fast_v4/vocab_subset.json; out=results/cand1.jsonl
run() { nice -n 15 node bench_driver.mjs --threads 2 --n 6 --out $out "$@" 2>&1 | cut -c1-30 ; }
run --ort ort1311 --model $R/dq8_sub.onnx --vmap $VM --tag dq8_sub
run --ort ort1311 --model $R/nb8b64_sub.onnx --vmap $VM --tag nb8b64_sub
run --ort ort1311 --model $R/nb8b32_sub.onnx --vmap $VM --tag nb8b32_sub
run --ort ort1311 --model $R/nb8b64_subnb8.onnx --vmap $VM --tag nb8b64_subnb8
run --ort ort1311 --model $R/dq8_last.onnx --tag dq8_last
run --ort ort1311 --model $R/fp32_sub.onnx --vmap $VM --tag fp32_sub
run --ort ort1230 --model $R/nb8b64_sub.onnx --vmap $VM --tag nb8b64_sub
run --ort ort1201 --model $R/dq8_sub.onnx --vmap $VM --tag dq8_sub
run --ort ort1201 --model $R/dq8_last.onnx --tag dq8_last
run --ort ort1201 --model $R/fp32_sub.onnx --vmap $VM --tag fp32_sub
