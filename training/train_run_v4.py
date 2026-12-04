"""One full-fine-tune run with mlx-lm.  usage: train_run_v4.py NAME LR EPOCHS [BATCH=16]
Writes runs/NAME/{config.yaml,train.log,adapters/<epoch checkpoints>}.  The cosine schedule spans all EPOCHS (10% warm-up, floor 5% of peak)."""
import json, os, subprocess, sys, math
import yaml
from gen_lib import DATA, HERE, BASE
SFT = f"{DATA}sft_v4/"   # v4 data (SPEC v4); train_run.py (v3, sft_v3) is untouched
name, lr, epochs = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
bs = int(sys.argv[4]) if len(sys.argv) > 4 else 16
n = sum(1 for _ in open(f"{SFT}train.jsonl"))
ipe = math.ceil(n / bs)
iters = ipe * epochs
run = f"{HERE}/runs/{name}"
os.makedirs(run, exist_ok=True)
cfg = {"model": BASE, "train": True, "data": SFT[:-1], "fine_tune_type": "full", "optimizer": "adamw",
       "optimizer_config": {"adamw": {"weight_decay": 0.01}},
       "mask_prompt": True, "num_layers": -1, "batch_size": bs, "iters": iters, "val_batches": 25, "learning_rate": lr,
       "lr_schedule": {"name": "cosine_decay", "warmup": int(0.1 * iters), "warmup_init": lr / 100, "arguments": [lr, iters, lr * 0.05]},
       "steps_per_report": 50, "steps_per_eval": ipe, "save_every": ipe, "adapter_path": f"{run}/adapters",
       "max_seq_length": 640, "seed": 0}
yaml.safe_dump(cfg, open(f"{run}/config.yaml", "w"))
with open(f"{run}/train.log", "w") as log:
    subprocess.run([sys.executable, f"{HERE}/mlx_lora_shim.py", "-c", f"{run}/config.yaml"], stdout=log, stderr=subprocess.STDOUT, check=True)
print("done", name, iters, "iters")
