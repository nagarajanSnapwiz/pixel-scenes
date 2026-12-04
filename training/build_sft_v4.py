"""Build data/scene_graph/sft_v4 (chat format, same system line as planner.json / sft_v3):
train = labels_v4/train + labels_v4/train_extra (shuffled, seed 20261126), valid = dev, test = test.  Reports token-length stats."""
import collections, json, os, random
from gen_lib import SYSTEM, DATA
L = f"{DATA}labels_v4/"; O = f"{DATA}sft_v4/"
os.makedirs(O, exist_ok=True)
rd = lambda n: [json.loads(l) for l in open(f"{L}{n}.jsonl")]
sets = {"train": rd("train") + rd("train_extra"), "valid": rd("dev"), "test": rd("test")}
random.Random(20261126).shuffle(sets["train"])
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
except Exception:
    tok = None
import numpy as np
for name, rows in sets.items():
    lens, out_lens = [], []
    with open(f"{O}{name}.jsonl", "w") as f:
        for r in rows:
            m = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["input"]}, {"role": "assistant", "content": r["output"]}]
            if tok:
                lens.append(len(tok.encode(tok.apply_chat_template(m, tokenize=False), add_special_tokens=False)))
                out_lens.append(len(tok.encode(r["output"], add_special_tokens=False)))
            f.write(json.dumps({"messages": m}, ensure_ascii=False) + "\n")
    st = f"tokens/example mean {np.mean(lens):.0f} p95 {np.percentile(lens,95):.0f} max {max(lens)}; output tokens mean {np.mean(out_lens):.0f} p95 {np.percentile(out_lens,95):.0f} p99 {np.percentile(out_lens,99):.0f} max {max(out_lens)} (>256: {sum(x>256 for x in out_lens)})" if tok else ""
    print(name, len(rows), collections.Counter(r["source"] for r in rows).most_common(), st)
