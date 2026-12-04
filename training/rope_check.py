"""mlx vs HF greedy agreement for a model dir.  usage: rope_check.py DIR [N] [base|dev]  (base: generic prompts with few-shot-free chat; dev: first N dev items)"""
import sys, json, torch
from gen_lib import read_jsonl, LABELS, mlx_generate, hf_generate
d = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 10; kind = sys.argv[3] if len(sys.argv) > 3 else "base"
adapter = sys.argv[4] if len(sys.argv) > 4 else None
if kind == "dev":
    texts = [r["input"] for r in read_jsonl(f"{LABELS}dev.jsonl")[:n]]
else:
    texts = ["a red apple on a wooden table", "two cats sleeping on a couch", "a knight with a sword in front of a castle", "a boat on a calm lake at sunset",
             "a girl holding a balloon in a park", "a tall tree next to a small house", "a dog running on the beach", "a robot standing in a city street at night",
             "three birds on a wire", "a wizard casting a spell in a dark forest"][:n]
import mlx.core as mx
from mlx_lm import load
m, _ = load(d); print("mlx rope_theta =", m.args.rope_theta, flush=True); del m
a = mlx_generate(d, texts, adapter_file=adapter, max_tokens=120)
h = hf_generate(d, texts, device="cpu", batch=4, max_new=120)
same = [x == y for x, y in zip(a, h)]
print("match", sum(same), "/", len(same))
for t, x, y, s in zip(texts, a, h, same):
    if not s: print("DIFF", t[:60], "\n MLX:", x[:150].replace("\n", " / "), "\n HF :", y[:150].replace("\n", " / "))
json.dump({"match": sum(same), "n": len(same)}, open(f"{d}/rope_check_{kind}.json", "w"))
