"""Greedy generation with an onnxruntime session (CPU, 2 threads), plain and constrained (constrained.SceneConstraint applied to the logits).
usage: quant_eval.py MODEL.onnx NAME [--modes plain,con] [--n 100] [--maxnew 256]
Writes runs/quant/gen/NAME_{plain,con}.jsonl rows {i, id, raw, secs, ntok, dead_ends} (resumable). Pauses while another model job (constrained_gen / mlx_lm / node e2e) runs.
Items: runs/quant/test100_ids.json (fixed random sample of the 597 v3 test items, seed 0), bundle tokenizer from webapp/models/smollm2-scene."""
import argparse, json, os, random, subprocess, sys, time
import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_lib import messages, LABELS, read_jsonl
from validate import load_vocab
from constrained import Tables, SceneConstraint

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("name")
ap.add_argument("--modes", default="plain,con"); ap.add_argument("--n", type=int, default=100); ap.add_argument("--maxnew", type=int, default=256)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--ids", default=None, help="json list of test ids (default runs/quant/test100_ids.json)"); ap.add_argument("--outdir", default="gen"); ap.add_argument("--bundle", default=None, help="dir with tokenizer.json etc (default webapp/models/smollm2-scene)")
a = ap.parse_args()
BUNDLE = a.bundle or f"{HERE}/../../webapp/models/smollm2-scene"
OUT = f"{HERE}/runs/quant/{a.outdir}"; os.makedirs(OUT, exist_ok=True)
IDS = a.ids or f"{HERE}/runs/quant/test100_ids.json"
test = read_jsonl(f"{LABELS}test.jsonl")
if not os.path.exists(IDS) and a.ids is None:
    json.dump([r["id"] for r in random.Random(0).sample(test, 100)], open(IDS, "w"))
byid = {r["id"]: r for r in test}
items = [byid[i] for i in json.load(open(IDS))][:a.n]
tok = AutoTokenizer.from_pretrained(BUNDLE)
EOS = tok.convert_tokens_to_ids("<|im_end|>")
tables = Tables.build(f"{BUNDLE}/tokenizer.json", sorted(load_vocab()))
torch.set_num_threads(a.threads)
so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
ins = {i.name: i for i in sess.get_inputs()}
outn = [o.name for o in sess.get_outputs()]
pk = [n for n in ins if n.startswith("past_key_values")]
ME = os.getpid()


from quant_busy import busy


def gen(prompt_ids, proc):
    past = {}
    for n in pk:
        shp = [1 if isinstance(d, str) else d for d in ins[n].shape]; shp[2] = 0
        past[n] = np.zeros(shp, np.float32)
    cur = np.array([prompt_ids], np.int64); total = len(prompt_ids); out = []; pt = 0.0
    for _ in range(a.maxnew):
        feed = {"input_ids": cur, "attention_mask": np.ones((1, total), np.int64), **past}
        if "position_ids" in ins:
            feed["position_ids"] = np.arange(total - cur.shape[1], total, dtype=np.int64)[None]
        res = sess.run(outn, feed)
        lg = res[0][0, -1]
        if proc is not None:
            t0 = time.perf_counter()
            sc = proc(torch.tensor([prompt_ids + out], dtype=torch.long), torch.from_numpy(lg[None].copy()))
            lg = sc[0].numpy(); pt += time.perf_counter() - t0
        nxt = int(np.argmax(lg))
        out.append(nxt)
        if nxt == EOS:
            break
        for n, v in zip(pk, res[1:]):
            past[n] = v
        cur = np.array([[nxt]], np.int64); total += 1
    return out, pt


for mode in a.modes.split(","):
    path = f"{OUT}/{a.name}_{mode}.jsonl"
    done = {json.loads(l)["i"] for l in open(path)} if os.path.exists(path) else set()
    f = open(path, "a")
    for i, r in enumerate(items):
        if i in done:
            continue
        while busy():
            print("other model job running; waiting 60s", flush=True); time.sleep(60)
        p = tok.apply_chat_template(messages(r["input"]), add_generation_prompt=True, tokenize=False)
        ids = tok(p)["input_ids"]
        proc = SceneConstraint(tables, len(ids)) if mode == "con" else None
        t0 = time.perf_counter()
        g, pt = gen(ids, proc)
        secs = time.perf_counter() - t0
        raw = tok.decode([t for t in g if t != EOS], skip_special_tokens=True).strip()
        f.write(json.dumps({"i": i, "id": r["id"], "raw": raw, "secs": secs, "mask_secs": pt, "ntok": len(g), "dead_ends": proc.dead_ends if proc else 0}) + "\n"); f.flush()
        if i % 20 == 0:
            print(a.name, mode, i, f"{secs:.1f}s", len(g), "tok", flush=True)
