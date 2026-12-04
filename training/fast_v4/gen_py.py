"""Greedy unconstrained generation with native onnxruntime (CPU) for a planner ONNX; same token loop as the page (no mask).
usage: gen_py.py MODEL OUT.jsonl [--prompts prompts_gate.json] [--threads 2] [--shard i/n] [--vmap vocab_subset.json] [--subset vocab_subset.json (record argmax-outside-subset flags)] [--maxnew 300] [--ortvenv ...]
rows: {id, set, ids, text, ntok, oos}   oos = number of steps whose FULL-vocab argmax was outside the subset (only meaningful for full-vocab models)"""
import sys, json, time, numpy as np, onnxruntime as ort, argparse, os
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("--prompts", default="prompts_gate.json"); ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--shard", default="0/1"); ap.add_argument("--vmap"); ap.add_argument("--subset"); ap.add_argument("--maxnew", type=int, default=300); ap.add_argument("--so", default="")
a = ap.parse_args()
so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
for kv in filter(None, a.so.split(",")):
    k, v = kv.split("="); so.add_session_config_entry(k, v)
sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
ins = {i.name: i for i in sess.get_inputs()}; pk = [n for n in ins if n.startswith("past_key_values")]; outn = [o.name for o in sess.get_outputs()]
vmap = np.array(json.load(open(a.vmap))) if a.vmap else None
sub = np.zeros(49152, bool); 
if a.subset: sub[json.load(open(a.subset))] = True
from transformers import AutoTokenizer
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
tok = AutoTokenizer.from_pretrained(f"{ROOT}/webapp/models/smollm2-scene-v4")
P = json.load(open(a.prompts)); i0, n0 = map(int, a.shard.split("/")); P = P[i0::n0]
done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
f = open(a.out, "a"); t00 = time.time()
for k, p in enumerate(P):
    if p["id"] in done: continue
    ids = p["ids"]; past = {n: np.zeros([1, 3, 0, 64], np.float32) for n in pk}
    cur = np.array([ids], np.int64); total = len(ids); out = []; oos = 0
    for _ in range(a.maxnew + 1):
        feed = {"input_ids": cur, "attention_mask": np.ones((1, total), np.int64), "position_ids": np.arange(total - cur.shape[1], total, dtype=np.int64)[None], **past}
        res = sess.run(outn, feed); lg = res[0][0, -1]
        t = int(lg.argmax())
        if vmap is not None: t = int(vmap[t])
        elif a.subset and not sub[t]: oos += 1
        if t == 2 or len(out) >= a.maxnew: break
        out.append(t)
        for n, v in zip(pk, res[1:]): past[n] = v
        cur = np.array([[t]], np.int64); total += 1
    f.write(json.dumps({"id": p["id"], "set": p["set"], "ids": out, "text": tok.decode(out, skip_special_tokens=True).strip(), "ntok": len(out), "oos": oos}) + "\n"); f.flush()
    if k % 25 == 0: print(k, len(P), f"{time.time()-t00:.0f}s", flush=True)
