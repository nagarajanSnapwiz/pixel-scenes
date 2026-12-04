"""v4 variant of quant_eval.py: greedy generation with an onnxruntime session (CPU), v4 token-mask constraint (constrained_v4.SceneConstraint).
usage: quant_eval_v4.py MODEL.onnx NAME [--set test200|probe] [--threads 2]
Writes runs/quant/gen_v4/NAME_{set}_con.jsonl rows {i, id, raw, secs, ntok, dead_ends} (resumable).
Items: test200 = fixed random sample (seed 0) of labels_v4/test.jsonl (ids in runs/quant/test200_v4_ids.json); probe = all 68 labels_v4/probe.jsonl."""
import argparse, json, os, random, sys, time
import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_lib import messages, DATA, read_jsonl
from constrained_v4 import build_tables, SceneConstraint

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("name")
ap.add_argument("--set", default="test200"); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--maxnew", type=int, default=300)
ap.add_argument("--bundle", default=f"{HERE}/runs/quant/v4")
a = ap.parse_args()
OUT = f"{HERE}/runs/quant/gen_v4"; os.makedirs(OUT, exist_ok=True)
if a.set == "probe":
    items = read_jsonl(f"{DATA}labels_v4/probe.jsonl")
else:
    test = read_jsonl(f"{DATA}labels_v4/test.jsonl")
    ids_path = f"{HERE}/runs/quant/test200_v4_ids.json"
    if not os.path.exists(ids_path):
        json.dump([r["id"] for r in random.Random(0).sample(test, 200)], open(ids_path, "w"))
    byid = {r["id"]: r for r in test}
    items = [byid[i] for i in json.load(open(ids_path))]
tok = AutoTokenizer.from_pretrained(a.bundle)
EOS = tok.convert_tokens_to_ids("<|im_end|>")
tables = build_tables(a.bundle, fmt="v4")
assert tables.eos == EOS
torch.set_num_threads(a.threads)
so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
ins = {i.name: i for i in sess.get_inputs()}
outn = [o.name for o in sess.get_outputs()]
pk = [n for n in ins if n.startswith("past_key_values")]


def gen(prompt_ids, proc):
    past = {}
    for n in pk:
        shp = [1 if isinstance(d, str) else d for d in ins[n].shape]; shp[2] = 0
        past[n] = np.zeros(shp, np.float32)
    cur = np.array([prompt_ids], np.int64); total = len(prompt_ids); out = []
    for _ in range(a.maxnew):
        feed = {"input_ids": cur, "attention_mask": np.ones((1, total), np.int64), **past}
        if "position_ids" in ins:
            feed["position_ids"] = np.arange(total - cur.shape[1], total, dtype=np.int64)[None]
        res = sess.run(outn, feed)
        lg = res[0][0, -1]
        sc = proc(torch.tensor([prompt_ids + out], dtype=torch.long), torch.from_numpy(lg[None].copy()))
        nxt = int(np.argmax(sc[0].numpy()))
        out.append(nxt)
        if nxt == EOS:
            break
        for n, v in zip(pk, res[1:]):
            past[n] = v
        cur = np.array([[nxt]], np.int64); total += 1
    return out


path = f"{OUT}/{a.name}_{a.set}_con.jsonl"
done = {json.loads(l)["i"] for l in open(path)} if os.path.exists(path) else set()
f = open(path, "a")
for i, r in enumerate(items):
    if i in done:
        continue
    p = tok.apply_chat_template(messages(r["input"]), add_generation_prompt=True, tokenize=False)
    ids = tok(p)["input_ids"]
    proc = SceneConstraint(tables, len(ids))
    t0 = time.perf_counter()
    g = gen(ids, proc)
    secs = time.perf_counter() - t0
    raw = tok.decode([t for t in g if t != EOS], skip_special_tokens=True).strip()
    f.write(json.dumps({"i": i, "id": r["id"], "raw": raw, "secs": secs, "ntok": len(g), "dead_ends": proc.dead_ends}) + "\n"); f.flush()
    if i % 20 == 0:
        print(a.name, a.set, i, f"{secs:.1f}s", len(g), "tok", flush=True)
