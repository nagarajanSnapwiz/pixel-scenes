#!/bin/zsh
# waits for any running bench_driver, then runs the final benchmark matrix (20 fixed prompts, greedy)
while pgrep -f "bench_driver" > /dev/null; do sleep 5; done
R=experiments/scene_graph/runs/quant/v4_fast; VM=experiments/scene_graph/fast_v4/vocab_subset.json; out=results/matrix.jsonl; BASE=webapp/models/smollm2-scene-v4/onnx/model_int8.onnx
Q='{"session.disable_quant_qdq":"1"}'; QP='{"session.disable_quant_qdq":"1","session.disable_prepacking":"1"}'
run() { nice -n 15 node bench_driver.mjs --n 20 --out $out "$@" > /dev/null 2>&1; }
# fast bundle (final): ort 1.23.2, 10 chunks, DQ folded, subset head, prefix cache
for t in 1 2 4; do for b in 1 4; do run --threads $t --batch $b --ort ort1230 --chunks $R/chunks10 --vmap $VM --cfg $Q --prefix 1 --tag FAST; done; done
# ablation ladder at threads 2, batch 1
run --threads 2 --ort ort1230 --chunks $R/chunks10 --vmap $VM --cfg $Q --prefix 0 --tag fast_noprefix
run --threads 2 --ort ort1230 --chunks $R/chunks10 --vmap $VM --cfg $QP --prefix 1 --tag fast_lowmem_noprepack
run --threads 2 --ort ort1230 --model $R/dq8_sub.onnx --vmap $VM --cfg $Q --prefix 1 --tag monolith_fold_sub_prefix
run --threads 2 --ort ort1230 --model $BASE --cfg $Q --tag monolith_fold_fullhead
run --threads 2 --ort ort1311 --model $BASE --tag base_model_ort1311_default
# baseline = shipped model, ort-web bundled by transformers.js 3.4 (1.22.0-dev)
for t in 1 2 4; do for b in 1 4; do run --threads $t --batch $b --ort ort122dev --model $BASE --tag BASELINE; done; done
echo finished > results/matrix_done
