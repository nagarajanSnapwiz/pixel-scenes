#!/bin/zsh
R=experiments/scene_graph/runs/quant/v4_fast; VM=experiments/scene_graph/fast_v4/vocab_subset.json; out=results/cand3.jsonl; BASE=webapp/models/smollm2-scene-v4/onnx/model_int8.onnx
run() { nice -n 15 node bench_driver.mjs --threads 2 --n 4 --out $out "$@" 2>&1 | cut -c1-30 ; }
run --ort ort1311 --model $BASE --cfg '{"session.disable_quant_qdq":"1"}' --tag base+noqdq
run --ort ort1311 --model $BASE --cfg '{"session.disable_quant_qdq":"1","session.disable_prepacking":"1"}' --tag base+noqdq+noprepack
run --ort ort1311 --model $BASE --cfg '{"session.disable_quant_qdq":"1","session.disable_prepacking":"1","session.use_device_allocator_for_initializers":"1"}' --tag base+noqdq+noprepack+devalloc
run --ort ort1311 --model $BASE --cfg '{"session.disable_quant_qdq":"1","session.use_device_allocator_for_initializers":"1"}' --tag base+noqdq+devalloc
run --ort ort1311 --model $BASE --tag base_default
run --ort ort122dev --model $BASE --cfg '{"session.disable_quant_qdq":"1","session.disable_prepacking":"1","session.use_device_allocator_for_initializers":"1"}' --tag base+noqdq+noprepack+devalloc
