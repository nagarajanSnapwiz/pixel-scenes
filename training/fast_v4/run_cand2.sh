#!/bin/zsh
R=experiments/scene_graph/runs/quant/v4_fast; VM=experiments/scene_graph/fast_v4/vocab_subset.json; out=results/cand2.jsonl; BASE=webapp/models/smollm2-scene-v4/onnx/model_int8.onnx
Q='{"session.disable_quant_qdq":"1"}'
run() { nice -n 15 node bench_driver.mjs --threads 2 --n 6 --out $out "$@" 2>&1 | cut -c1-30 ; }
run --ort ort1311 --model $R/dq8_sub.onnx --vmap $VM --cfg $Q --tag dq8_sub+noqdq
run --ort ort122dev --model $BASE --cfg $Q --tag base+noqdq
run --ort ort1201 --model $BASE --cfg $Q --tag base+noqdq
run --ort ort1311 --model $BASE --cfg $Q --tag base+noqdq
run --ort ort1311 --model $R/dq8_sub.onnx --vmap $VM --cfg $Q --so '{"enableCpuMemArena":false,"enableMemPattern":false}' --tag dq8_sub+noqdq+noarena
run --ort ort1311 --model $R/dq8_sub.onnx --vmap $VM --cfg $Q --so '{"freeDimensionOverrides":{"batch_size":1,"sequence_length":1}}' --tokenwise 1 --tag dq8_sub+noqdq+freedim
run --ort ort1311 --model $R/dq8_sub.onnx --vmap $VM --cfg $Q --so '{"graphOptimizationLevel":"extended"}' --tag dq8_sub+noqdq+extended
