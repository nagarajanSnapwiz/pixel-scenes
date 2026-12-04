#!/bin/zsh
R=experiments/scene_graph/runs/quant/v4_fast; VM=experiments/scene_graph/fast_v4/vocab_subset.json
for sk in 0 54 108 162 216; do
 nice -n 15 node bench_driver.mjs --ort ort1230 --threads 2 --n 54 --skip $sk --prompts prompts_gate.json --chunks $R/chunks10 --vmap $VM --cfg '{"session.disable_quant_qdq":"1"}' --prefix 1 --gen gen/g1230_$sk.jsonl --tag gate1230_$sk --out results/gate_browser.jsonl > /dev/null 2>&1
done
echo done > gen/g1230_done
