# native onnxruntime op profile of decode steps (op_type aggregate). usage: prof_py.py MODEL [threads] [nsteps]
import sys, json, time, numpy as np, onnxruntime as ort, collections
model = sys.argv[1]; th = int(sys.argv[2]) if len(sys.argv) > 2 else 1; ns = int(sys.argv[3]) if len(sys.argv) > 3 else 30
so = ort.SessionOptions(); so.intra_op_num_threads = th; so.enable_profiling = True; so.profile_file_prefix = "/tmp/prof_" + str(abs(hash(model)) % 9999)
sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
ins = {i.name: i for i in sess.get_inputs()}; pk = [n for n in ins if n.startswith("past_key_values")]; outn = [o.name for o in sess.get_outputs()]
ids = json.load(open("prompts20.json"))[0]["ids"]
past = {n: np.zeros([1, 3, 0, 64], np.float32) for n in pk}
cur = np.array([ids], np.int64); total = len(ids); times = []
for s in range(ns):
    feed = {"input_ids": cur, "attention_mask": np.ones((1, total), np.int64), "position_ids": np.arange(total - cur.shape[1], total, dtype=np.int64)[None], **past}
    t = time.perf_counter(); res = sess.run(outn, feed); times.append((time.perf_counter() - t) * 1000)
    lg = res[0][0, -1]; nxt = int(lg.argmax())
    for n, v in zip(pk, res[1:]): past[n] = v
    cur = np.array([[nxt]], np.int64); total += 1
print("prefill ms %.0f decode ms/step median %.1f mean(5:) %.1f" % (times[0], np.median(times[1:]), np.mean(times[5:])))
f = sess.end_profiling(); ev = json.load(open(f))
# only node kernel events; separate prefill (first run) from decode: events come in run order -> use ts
ker = [e for e in ev if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
runs = [e for e in ev if e.get("name") == "model_run"]
runs.sort(key=lambda e: e["ts"]); t1 = runs[1]["ts"]
agg = collections.defaultdict(lambda: [0, 0.0]); tot = 0; nn = 0
for e in ker:
    if e["ts"] >= t1:
        op = e["args"].get("op_name", "?"); agg[op][0] += 1; agg[op][1] += e["dur"]; tot += e["dur"]
nr = len(runs) - 1
print("decode steps profiled", nr, "kernel total ms/step %.1f" % (tot / 1000 / nr), "node execs/step", sum(v[0] for v in agg.values()) / nr)
for op, (c, d) in sorted(agg.items(), key=lambda x: -x[1][1])[:12]:
    print(f"  {op:28s} n/step {c/nr:7.1f}  ms/step {d/1000/nr:7.2f}  {100*d/tot:5.1f}%")
