#!/bin/zsh
cd "$(dirname "$0")"   # data and runs live under $SCENE_PROJECT (see training/README.md)
export OMP_NUM_THREADS=2
M=runs/smollm2-scene-v4_ep3
for m in free lookahead; do
  nice -n 15 .venv/bin/python final_eval_v4.py v4_ep3_${m} $M --split test --decode $m --device cpu --threads 2 > runs/v4_ep3_${m}_test.out 2>&1
  nice -n 15 .venv/bin/python final_eval_v4.py v4_ep3_${m} $M --probe ../../data/scene_graph/labels_v4/probe.jsonl --decode $m --device cpu --threads 2 > runs/v4_ep3_${m}_probe.out 2>&1
done
rm -rf runs/v3r_on_v4_test
nice -n 15 .venv/bin/python v3r_on_v4.py --limit 5 > runs/v3r_smoke.out 2>&1
rm -rf runs/v3r_on_v4_test
nice -n 15 .venv/bin/python v3r_on_v4.py > runs/v3r_on_v4.out 2>&1
echo done > runs/v4_test.done
