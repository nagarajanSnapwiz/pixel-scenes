"""Build chat-format SFT data (mlx-lm 'messages' jsonl) from labelled train/dev; write fp32 copy of the base model."""
import json, os, collections
from gen_lib import SYSTEM, DATA, HERE, LABELS, SFT
from transformers import AutoTokenizer

os.makedirs(SFT[:-1], exist_ok=True)
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
lens = []
for split, out in (("train", "train"), ("dev", "valid")):
    n = 0
    with open(f"{SFT[:-1]}/{out}.jsonl", "w") as f:
        for l in open(f"{LABELS}{split}.jsonl"):
            r = json.loads(l)
            m = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["input"]}, {"role": "assistant", "content": r["output"]}]
            lens.append(len(tok.encode(tok.apply_chat_template(m, tokenize=False), add_special_tokens=False)))
            f.write(json.dumps({"messages": m}, ensure_ascii=False) + "\n"); n += 1
    print(out, n)
import numpy as np
print("tokens/example mean %.0f p95 %.0f max %d total %.2fM" % (np.mean(lens), np.percentile(lens, 95), max(lens), sum(lens) / 1e6))
