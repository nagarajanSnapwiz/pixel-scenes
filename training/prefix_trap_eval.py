"""Prefix-trap measurement (CONSTRAINED.md): v3 token-mask constrained decoding (constrained.py) vs constrained_v4 in fmt="v3" with the word lookahead.
Same v3 model (constrained_work/hf_v3_lr2e-5_1976, rope theta 10000), same dev items: the 20 items of oov_head_examples.json plus N random other dev items.
usage: prefix_trap_eval.py [--n-extra 30] [--width 4] ; writes constrained_work/prefix_trap/{before,after}.jsonl and prints the comparison."""
import argparse, json, os, random, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList
from gen_lib import HERE, LABELS, read_jsonl, prompt_ids, clean_out, MAX_NEW

ap = argparse.ArgumentParser(); ap.add_argument("--n-extra", type=int, default=30); ap.add_argument("--width", type=int, default=4); ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
torch.set_num_threads(a.threads)
M = f"{HERE}/constrained_work/hf_v3_lr2e-5_1976"
OUT = f"{HERE}/constrained_work/prefix_trap"; os.makedirs(OUT, exist_ok=True)
dev = read_jsonl(f"{LABELS}dev.jsonl")
oov = json.load(open(f"{HERE}/constrained_work/dev_1976_r10k/oov_head_examples.json"))
items = sorted({x["item"] for x in oov})
rng = random.Random(11)
extra = rng.sample([i for i in range(len(dev)) if i not in items], a.n_extra)
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.float32).eval()
import constrained as C3
import constrained_v4 as C4
t3 = C3.build_tables(M); t4 = C4.build_tables(M, fmt="v3")
res = {"before": [], "after": []}
tm = {"before": 0.0, "after": 0.0}; beams = 0; first_changed = 0
for k, i in enumerate(items + extra):
    ids = torch.tensor([prompt_ids(tok, dev[i]["input"])])
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW, do_sample=False, eos_token_id=t3.eos, pad_token_id=tok.eos_token_id,
                             logits_processor=LogitsProcessorList([C3.make_logits_processor(t3, ids.shape[1])]))
    b = clean_out(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)); tm["before"] += time.time() - t0
    t0 = time.time()
    new, info = C4.generate(model, ids, t4, width=a.width, max_new=MAX_NEW)
    af = clean_out(tok.decode(new, skip_special_tokens=True)); tm["after"] += time.time() - t0
    beams += info["beams"]; first_changed += info["first_tok_changed"]
    res["before"].append({"item": i, "group": "oov" if i in items else "other", "input": dev[i]["input"], "gold": dev[i]["output"], "pred": b})
    res["after"].append({"item": i, "group": "oov" if i in items else "other", "input": dev[i]["input"], "gold": dev[i]["output"], "pred": af, "info": info})
    print(k + 1, len(items) + len(extra), "same" if b == af else "DIFF", flush=True)
for k in res:
    with open(f"{OUT}/{k}.jsonl", "w") as f:
        for r in res[k]: f.write(json.dumps(r) + "\n")
print("secs/item before %.2f after %.2f; lookahead runs %d, first token changed %d" % (tm["before"] / len(res["before"]), tm["after"] / len(res["after"]), beams, first_changed))
