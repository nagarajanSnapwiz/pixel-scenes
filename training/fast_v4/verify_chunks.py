import sys, json, numpy as np, onnxruntime as ort
mono, d = sys.argv[1], sys.argv[2]
meta = json.load(open(f"{d}/chunks.json"))
so = ort.SessionOptions(); so.intra_op_num_threads = 2
sm = ort.InferenceSession(mono, so, providers=["CPUExecutionProvider"])
sc = [ort.InferenceSession(f"{d}/{c['file']}", so, providers=["CPUExecutionProvider"]) for c in meta]
ids = json.load(open("prompts20.json"))[3]["ids"]
def init_past(): return {f"past_key_values.{l}.{k}": np.zeros([1, 3, 0, 64], np.float32) for l in range(30) for k in ("key", "value")}
pm = init_past(); pc = init_past(); cur = np.array([ids], np.int64); total = len(ids); ok = 0; n = 0
for step in range(12):
    base = {"input_ids": cur, "attention_mask": np.ones((1, total), np.int64), "position_ids": np.arange(total - cur.shape[1], total, dtype=np.int64)[None]}
    outn = [o.name for o in sm.get_outputs()]
    r = sm.run(outn, {**base, **pm}); lm = r[0]; pm = {n.replace("present", "past_key_values"): v for n, v in zip(outn[1:], r[1:])}
    T = {**base, **pc}
    for s, c in zip(sc, meta):
        o = s.run(c["outputs"], {k: T[k] for k in c["inputs"]}); T.update(dict(zip(c["outputs"], o)))
    lc = T["logits"]; pc = {k.replace("present", "past_key_values"): v for k, v in T.items() if k.startswith("present")}
    print(step, "maxdiff", float(np.abs(lm - lc).max()), "argmax", int(lm[0, -1].argmax()), int(lc[0, -1].argmax()), lm.shape)
    nxt = int(lm[0, -1].argmax()); cur = np.array([[nxt]], np.int64); total += 1
