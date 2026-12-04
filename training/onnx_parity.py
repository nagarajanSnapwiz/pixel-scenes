"""Parity + CPU speed: HF fp32 (torch, CPU) vs ONNX variants (onnxruntime CPU) on 50 test items, greedy, batch 1.
usage: onnx_parity.py HF_DIR BUNDLE_DIR OUT.json [variants...]   (default variants: model_q4 model_q4f16)"""
import json, os, random, statistics, sys, time
import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from gen_lib import messages, LABELS, read_jsonl, MAX_NEW
from validate import validate
from eval_lib import evaluate

hf_dir, bundle, outp = sys.argv[1:4]
variants = sys.argv[4:] or ["model_q4", "model_q4f16"]
N_THREADS = int(os.environ.get("OMP_NUM_THREADS", "2"))
torch.set_num_threads(N_THREADS)
test = read_jsonl(f"{LABELS}test.jsonl")
items = random.Random(0).sample(test, 50)
tok = AutoTokenizer.from_pretrained(bundle)
prompts = [tok.apply_chat_template(messages(r["input"]), add_generation_prompt=True, tokenize=False) for r in items]
EOS = 2


def hf_run():
    m = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float32).eval()
    outs, lat, ntok = [], [], []
    for p in prompts:
        ids = tok(p, return_tensors="pt")
        t0 = time.time()
        with torch.no_grad():
            o = m.generate(**ids, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=EOS)
        lat.append(time.time() - t0)
        g = o[0, ids["input_ids"].shape[1]:].tolist()
        ntok.append(len(g)); outs.append(g)
    return outs, lat, ntok


def ort_run(path):
    so = ort.SessionOptions(); so.intra_op_num_threads = N_THREADS
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    ins = {i.name: i for i in sess.get_inputs()}
    outn = [o.name for o in sess.get_outputs()]
    pk = [n for n in ins if n.startswith("past_key_values")]
    outs, lat, ntok = [], [], []
    for p in prompts:
        ids = tok(p)["input_ids"]
        past = {}
        for n in pk:
            shp = [1 if isinstance(d, str) else d for d in ins[n].shape]
            shp[2] = 0
            dt = np.float16 if "float16" in ins[n].type else np.float32
            past[n] = np.zeros(shp, dt)
        cur = np.array([ids], dtype=np.int64); total = len(ids); gen = []
        t0 = time.time()
        for step in range(MAX_NEW):
            feed = {"input_ids": cur, "attention_mask": np.ones((1, total), np.int64), **past}
            if "position_ids" in ins:
                feed["position_ids"] = np.arange(total - cur.shape[1], total, dtype=np.int64)[None]
            res = sess.run(outn, feed)
            logits = res[0]
            nxt = int(np.argmax(logits[0, -1]))
            gen.append(nxt)
            if nxt == EOS: break
            for n, v in zip(pk, res[1:]): past[n] = v
            cur = np.array([[nxt]], dtype=np.int64); total += 1
        lat.append(time.time() - t0); ntok.append(len(gen)); outs.append(gen)
    return outs, lat, ntok


def dec(g):
    return tok.decode([t for t in g if t != EOS], skip_special_tokens=True).strip()


res = {"n": len(items), "threads": N_THREADS, "ids": [r["id"] for r in items]}
ref, lat, ntok = hf_run()
refs = [dec(g) for g in ref]
res["hf_fp32_cpu"] = {"valid": sum(validate(t).ok for t in refs) / len(refs), "tok_per_s": sum(ntok) / sum(lat), "latency_p50_s": statistics.median(lat),
                      "latency_mean_s": statistics.mean(lat), "mean_new_tokens": statistics.mean(ntok)}
for v in variants:
    outs, lat, ntok = ort_run(f"{bundle}/onnx/{v}.onnx")
    txt = [dec(g) for g in outs]
    same = [a == b for a, b in zip(txt, refs)]
    div = []
    for a, b in zip(outs, ref):
        k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        div.append(k if k is not None else (None if len(a) == len(b) else min(len(a), len(b))))
    res[v] = {"exact_agreement": sum(same) / len(same), "n_identical": sum(same), "valid": sum(validate(t).ok for t in txt) / len(txt),
              "valid_flags": [validate(t).ok for t in txt], "first_divergence_token": div,
              "tok_per_s": sum(ntok) / sum(lat), "latency_p50_s": statistics.median(lat), "latency_mean_s": statistics.mean(lat), "mean_new_tokens": statistics.mean(ntok),
              "outputs": txt}
    gold = [r["output"] for r in items]
    ev_o = evaluate([{"source": "x", "gold": g, "pred": p} for g, p in zip(gold, txt)])["ALL"]
    ev_h = evaluate([{"source": "x", "gold": g, "pred": p} for g, p in zip(gold, refs)])["ALL"]
    res[v]["obj_F1_vs_gold"] = ev_o["obj_F1"]; res["hf_fp32_cpu"]["obj_F1_vs_gold"] = ev_h["obj_F1"]
    res[v]["size_acc_vs_gold"] = ev_o["size_acc"]; res["hf_fp32_cpu"]["size_acc_vs_gold"] = ev_h["size_acc"]
res["hf_outputs"] = refs
json.dump(res, open(outp, "w"), indent=1)
print({k: ({a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if not isinstance(b, list)} if isinstance(v, dict) else v) for k, v in res.items() if k not in ("ids", "hf_outputs")})
