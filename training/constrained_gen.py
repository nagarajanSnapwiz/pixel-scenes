"""Greedy generation on the dev split, unconstrained vs vocab/grammar-constrained, batch size 1 (resumable, nice-friendly).
usage: constrained_gen.py MODEL_DIR OUT_DIR [--limit N] [--modes unc,con] [--split dev]
Writes OUT_DIR/{unc,con}.jsonl rows {i, pred, secs, ntok, proc_secs, dead_ends}; pauses while an mlx_lm process is running."""
import argparse, json, os, subprocess, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList
from gen_lib import LABELS, HERE, messages, read_jsonl, clean_out, MAX_NEW
from validate import load_vocab
from constrained import Tables, SceneConstraint

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--modes", default="unc,con"); ap.add_argument("--split", default="dev")
ap.add_argument("--threads", type=int, default=2); ap.add_argument("--ids", default="", help="comma-separated dev indices (overrides --limit)")
a = ap.parse_args()
torch.set_num_threads(a.threads)
os.makedirs(a.out, exist_ok=True)
rows = read_jsonl(f"{LABELS}{a.split}.jsonl")
if a.limit:
    rows = rows[:a.limit]
want = [int(x) for x in a.ids.split(",")] if a.ids else None
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).eval()
t0 = time.time()
tables = Tables.build(f"{a.model}/tokenizer.json", sorted(load_vocab()))
print(f"token tables built in {time.time() - t0:.2f}s", flush=True)


def training_running():
    return subprocess.run(["pgrep", "-f", "mlx_lm"], capture_output=True).stdout.strip() != b""


for mode in a.modes.split(","):
    path = f"{a.out}/{mode}.jsonl"
    done = {json.loads(l)["i"] for l in open(path)} if os.path.exists(path) else set()
    f = open(path, "a")
    for i, r in enumerate(rows):
        if i in done or (want is not None and i not in want):
            continue
        while training_running():
            print("mlx_lm training running; waiting 120s", flush=True)
            time.sleep(120)
        prompt = tok.apply_chat_template(messages(r["input"]), add_generation_prompt=True, tokenize=False)
        enc = tok(prompt, return_tensors="pt")
        kw = {}
        proc = None
        if mode == "con":
            proc = SceneConstraint(tables, enc["input_ids"].shape[1])
            kw["logits_processor"] = LogitsProcessorList([proc])
        s = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"),
                                 pad_token_id=2, **kw)
        secs = time.perf_counter() - s
        gen = out[0, enc["input_ids"].shape[1]:]
        pred = clean_out(tok.decode(gen, skip_special_tokens=True))
        f.write(json.dumps({"i": i, "pred": pred, "secs": secs, "ntok": int(gen.shape[0]), "dead_ends": proc.dead_ends if proc else 0}) + "\n")
        f.flush()
        if i % 20 == 0:
            print(mode, i, f"{secs:.2f}s", int(gen.shape[0]), "tok", flush=True)
