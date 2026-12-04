#!/bin/zsh
cd "$(dirname "$0")"   # data and runs live under $SCENE_PROJECT (see training/README.md)
export OMP_NUM_THREADS=2
for e in 1 2 3; do for m in free lookahead; do
  nice -n 15 .venv/bin/python final_eval_v4.py v4_ep${e}_${m} runs/smollm2-scene-v4_ep$e --split dev --decode $m --device cpu --threads 2 > runs/v4_ep${e}_${m}_dev.out 2>&1
done; done
echo done > runs/v4_dev.done
