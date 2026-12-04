"""usage: fewshot_run.py MODEL_DIR COND   (COND in a,b,c,d).  CPU, 2 threads, greedy, batch 1.  Resumable -> runs/fewshot/<COND>.jsonl"""
import json, os, sys, time
import torch
torch.set_num_threads(2)
from transformers import AutoModelForCausalLM, AutoTokenizer
from fewshot_shots import msgs
model_dir, cond = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32).eval()
probe = json.load(open("runs/fewshot/probe.json")); reg = json.load(open("runs/fewshot/regression.json"))
items = [("probe", i, p["text"]) for i, p in enumerate(probe)] + [("reg", i, r["input"]) for i, r in enumerate(reg)]
out = f"runs/fewshot/{cond}.jsonl"
done = {(r["set"], r["i"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
f = open(out, "a")
for st, i, text in items:
    if (st, i) in done: continue
    s = tok.apply_chat_template(msgs(cond, text), add_generation_prompt=True, tokenize=False)
    enc = tok(s, return_tensors="pt", add_special_tokens=False)
    t0 = time.perf_counter()
    with torch.no_grad():
        o = model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=2)
    dt = time.perf_counter() - t0
    new = o[0, enc["input_ids"].shape[1]:]
    pred = tok.decode(new, skip_special_tokens=True).replace("<|im_end|>", "").strip()
    f.write(json.dumps({"set": st, "i": i, "text": text, "pred": pred, "prompt_tokens": enc["input_ids"].shape[1], "new_tokens": int(new.shape[0]), "secs": dt}, ensure_ascii=False) + "\n"); f.flush()
