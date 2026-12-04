"""Run the v3r model (v3 constrained.py token masking + repair.py) on the v4 test prompts and score against v4 gold with SHARED metrics only.
usage: v3r_on_v4.py [--limit N]   -> runs/v3r_on_v4_test/{preds.jsonl, metrics.json}.  Gold = v4 text parsed with validate_v4 (anim / shape / faces ignored by eval_lib.score_item).
Prediction = v3 format scored with the v3 validator (valid = v3-valid)."""
import argparse, json, os, time, torch
from gen_lib import HERE, DATA, read_jsonl, prompt_ids, clean_out, MAX_NEW
import eval_lib, validate_v4
from repair import repair_scene_graph
ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--threads", type=int, default=2); a = ap.parse_args()
torch.set_num_threads(a.threads)
M = f"{HERE}/runs/smollm2-scene-v3r"; OUT = f"{HERE}/runs/v3r_on_v4_test"; os.makedirs(OUT, exist_ok=True)
rows = read_jsonl(f"{DATA}labels_v4/test.jsonl")
if a.limit: rows = rows[:a.limit]
path = f"{OUT}/preds.jsonl"
if not os.path.exists(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList
    from constrained import build_tables, make_logits_processor
    tok = AutoTokenizer.from_pretrained(M); model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32).eval()
    tables = build_tables(M); eos = tok.convert_tokens_to_ids("<|im_end|>")
    res = []
    for mode in ("free", "con"):
        t0 = time.time(); ntok = 0
        for i, r in enumerate(rows):
            ids = torch.tensor([prompt_ids(tok, r["input"])])
            kw = {"logits_processor": LogitsProcessorList([make_logits_processor(tables, ids.shape[1])])} if mode == "con" else {}
            with torch.no_grad():
                out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW, do_sample=False, eos_token_id=eos, pad_token_id=2, **kw)
            g = out[0, ids.shape[1]:]; ntok += int(g.shape[0])
            if mode == "free": res.append({"id": r["id"], "free": clean_out(tok.decode(g, skip_special_tokens=True))})
            else: res[i]["con"] = clean_out(tok.decode(g, skip_special_tokens=True))
            if i % 50 == 0: print(mode, i, flush=True)
        res[0][f"{mode}_secs"] = time.time() - t0; res[0][f"{mode}_ntok"] = ntok
    with open(path, "w") as f:
        for x in res: f.write(json.dumps(x, ensure_ascii=False) + "\n")
preds = read_jsonl(path)
# scoring: gold parsed with the v4 validator, preds with the v3 validator
_orig = eval_lib.validate; TAG = "\x00V4\x00"
eval_lib.validate = lambda t: validate_v4.validate(t[len(TAG):]) if t.startswith(TAG) else _orig(t)
out = {}
for mode in ("free", "con"):
    for rep in (False, True):
        pr = [(repair_scene_graph(p[mode])[0] if rep else p[mode]) for p in preds[:len(rows)]]
        ev = lambda rs: eval_lib.evaluate([{"source": r["source"], "gold": TAG + r["output"], "pred": p} for r, p in rs])["ALL"]
        allr = list(zip(rows, pr))
        noland = [(r, p) for r, p in allr if validate_v4.validate(r["output"]).parsed["objs"] or validate_v4.validate(r["output"]).parsed["none"]]
        out[f"{mode}{'+repair' if rep else ''}"] = {"all": ev(allr), "excl_landscape_only_gold": ev(noland), "n_landscape_only_gold": len(allr) - len(noland)}
json.dump({"metrics": out, "secs": {k: preds[0].get(k) for k in ("free_secs", "free_ntok", "con_secs", "con_ntok")}}, open(f"{OUT}/metrics.json", "w"), indent=1)
for k, v in out.items():
    print(k); print(eval_lib.fmt_table(v["all"], ("n", "valid", "none_P", "none_R", "obj_F1", "cap_F1", "size_acc", "rel_inv_F1", "layer_F1")))
