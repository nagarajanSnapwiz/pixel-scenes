"""Greedy parity of the exported fp32 ONNX graph (optimum, text-generation-with-past) against HF fp32 greedy token ids.
usage (.venv-export): onnx_parity_v5.py MODEL.onnx TOK_DIR ref.jsonl OUT.json [--n 20] [--max 768]
ref.jsonl rows: {input, ids (HF greedy generated ids, EOS excluded)} (final_eval_v5 gen output).  Batch 1, CPU, 2 threads."""
import json, sys, argparse
import numpy as np, onnxruntime as ort
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument("onnx"); ap.add_argument("tok"); ap.add_argument("ref"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=20); ap.add_argument("--max", type=int, default=768)
a = ap.parse_args()
SYSTEM = "Convert the scene description into a scene graph."
tok = AutoTokenizer.from_pretrained(a.tok)
so = ort.SessionOptions(); so.intra_op_num_threads = 2
s = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
names = [i.name for i in s.get_inputs()]; outn = [o.name for o in s.get_outputs()]
L = sum(1 for n in names if n.startswith("past_key_values") and n.endswith(".key"))
rows = [json.loads(l) for l in open(a.ref)][:a.n]
res = []
for r in rows:
    ids = tok.encode(tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["input"]}], add_generation_prompt=True, tokenize=False), add_special_tokens=False)
    past = {f"past_key_values.{l}.{k}": np.zeros([1, 3, 0, 64], np.float32) for l in range(L) for k in ("key", "value")}
    cur = ids; total = len(ids); gen = []
    for _ in range(a.max):
        feed = {"input_ids": np.array([cur], np.int64), "attention_mask": np.ones((1, total), np.int64)}
        if "position_ids" in names:
            feed["position_ids"] = np.arange(total - len(cur), total, dtype=np.int64)[None]
        o = s.run(outn, {**feed, **past})
        past = {n.replace("present", "past_key_values"): v for n, v in zip(outn[1:], o[1:])}
        t = int(o[0][0, -1].argmax())
        if t in (0, 2):
            break
        gen.append(t); cur = [t]; total += 1
    same = gen == r["ids"]
    first = next((i for i, (x, y) in enumerate(zip(gen, r["ids"])) if x != y), None if same else min(len(gen), len(r["ids"])))
    res.append({"input": r["input"][:80], "identical": same, "n_onnx": len(gen), "n_ref": len(r["ids"]), "first_diff": first})
    print(len(res), same, len(gen), len(r["ids"]), flush=True)
json.dump({"identical": sum(x["identical"] for x in res), "n": len(res), "items": res}, open(a.out, "w"), indent=1)
print("identical", sum(x["identical"] for x in res), "/", len(res))
