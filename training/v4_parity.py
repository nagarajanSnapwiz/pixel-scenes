"""mlx (base + epoch adapter) vs HF (merged dir) greedy agreement on N dev items (v4 labels).  usage: v4_parity.py ADAPTER.safetensors HF_DIR [N]"""
import sys, json
from gen_lib import read_jsonl, DATA, BASE, mlx_generate, hf_generate
ck, d = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
texts = [r["input"] for r in read_jsonl(f"{DATA}labels_v4/dev.jsonl")[:n]]
import torch; torch.set_num_threads(2)
a = mlx_generate(BASE, texts, adapter_file=ck, max_tokens=300)
h = hf_generate(d, texts, device="cpu", batch=4, max_new=300)
same = [x == y for x, y in zip(a, h)]
print("match", sum(same), "/", len(same))
for t, x, y, s in zip(texts, a, h, same):
    if not s: print("DIFF", t[:60], "\n MLX:", x[:200].replace("\n", " / "), "\n HF :", y[:200].replace("\n", " / "))
json.dump({"match": sum(same), "n": len(same)}, open(f"{d}/parity_dev20.json", "w"))
