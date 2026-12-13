"""One full-fine-tune run of the SPEC v5 planner with mlx-lm (v4 recipe, v5 data).  usage: train_run_v5.py NAME [LR=5e-5] [EPOCHS=3] [BATCH=16] [INIT=base]
Same recipe as train_run_v4.py: base runs/base_fp32_rope (rope_theta 100000), full fine-tune, AdamW wd 0.01, 10% warm-up then cosine to 5% of peak,
mask_prompt, seed 0.  Changes for v5: data data/scene_graph/sft_v5 (17,603 train / 698 valid), max_seq_length 768 (640 truncates 74 story examples),
val loss over the whole valid set (val_batches -1) at every epoch, gradient checkpointing on (batch 16 x 768 tokens
ran out of Metal memory at iter 1 without it; same maths, recompute only).
Writes runs/NAME/{config.yaml,train.log,adapters/<epoch checkpoints>}.  Run throttled: nice -n 15 taskpolicy -b <venv python> train_run_v5.py ..."""
import math, os, subprocess, sys
import yaml
HERE = os.path.dirname(os.path.abspath(__file__))
PIX = os.path.dirname(HERE)
SFT = f"{PIX}/data/scene_graph/sft_v5"
BASE = f"{HERE}/runs/base_fp32_rope"          # symlink to scene-project/experiments/scene_graph/runs/base_fp32_rope
name = sys.argv[1]
lr = float(sys.argv[2]) if len(sys.argv) > 2 else 5e-5
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
bs = int(sys.argv[4]) if len(sys.argv) > 4 else 16
n = sum(1 for _ in open(f"{SFT}/train.jsonl"))
ipe = math.ceil(n / bs)
iters = ipe * epochs
run = f"{HERE}/runs/{name}"
os.makedirs(run, exist_ok=True)
cfg = {"model": BASE, "train": True, "data": SFT, "fine_tune_type": "full", "optimizer": "adamw",
       "optimizer_config": {"adamw": {"weight_decay": 0.01}},
       "mask_prompt": True, "num_layers": -1, "batch_size": bs, "iters": iters, "val_batches": -1, "learning_rate": lr,
       "lr_schedule": {"name": "cosine_decay", "warmup": int(0.1 * iters), "warmup_init": lr / 100, "arguments": [lr, iters, lr * 0.05]},
       "steps_per_report": 50, "steps_per_eval": ipe, "save_every": ipe, "adapter_path": f"{run}/adapters",
       "max_seq_length": 768, "seed": 0, "grad_checkpoint": True}
yaml.safe_dump(cfg, open(f"{run}/config.yaml", "w"))
with open(f"{run}/train.log", "w") as log:
    subprocess.run([sys.executable, f"{HERE}/mlx_lora_shim.py", "-c", f"{run}/config.yaml"], stdout=log, stderr=subprocess.STDOUT, check=True)
print("done", name, iters, "iters")
