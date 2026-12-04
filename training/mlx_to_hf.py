"""Merge an mlx-lm full-fine-tune checkpoint (trainable tensors only) into the fp32 base -> HF-format dir.
usage: mlx_to_hf.py CKPT.safetensors OUT_DIR"""
import sys, os, shutil, json
from safetensors.torch import load_file, save_file
import torch
from gen_lib import HERE, BASE
ck, out = sys.argv[1], sys.argv[2]
base = load_file(f"{BASE}/model.safetensors")
from safetensors import safe_open
upd = {}
with safe_open(ck, "pt") as f:
    for k in f.keys():
        upd[k] = f.get_tensor(k)
missing = [k for k in upd if k not in base]
assert not missing, missing[:5]
for k, v in upd.items():
    assert base[k].shape == v.shape
    base[k] = v.to(torch.float32)
os.makedirs(out, exist_ok=True)
save_file({k: v.contiguous() for k, v in base.items()}, f"{out}/model.safetensors", metadata={"format": "pt"})
for fn in os.listdir(BASE):
    if fn != "model.safetensors":
        shutil.copy(f"{BASE}/{fn}", out)
print("merged", len(upd), "tensors ->", out)
