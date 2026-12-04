"""Evaluate mlx checkpoints on dev.  usage: dev_eval.py RUN_NAME [ckpt-glob-suffixes...]  (default: every epoch checkpoint of the run)"""
import glob, json, os, sys, time
from gen_lib import BASE, LABELS, SFT, HERE, DATA, read_jsonl, mlx_generate
from eval_lib import evaluate
run = sys.argv[1]
cks = sorted(glob.glob(f"{HERE}/runs/{run}/adapters/0*_adapters.safetensors"))
dev = read_jsonl(f"{LABELS}dev.jsonl")
texts = [r["input"] for r in dev]
res_all = {}
for ck in cks:
    it = int(os.path.basename(ck).split("_")[0])
    t0 = time.time()
    preds = mlx_generate(BASE, texts, adapter_file=ck)
    ev = evaluate([{"source": r["source"], "gold": r["output"], "pred": p} for r, p in zip(dev, preds)])["ALL"]
    ev["select"] = (ev["valid"] + ev["obj_F1"] + ev["rel_inv_F1"] + ev["layer_F1"]) / 4
    res_all[it] = ev
    json.dump(preds, open(f"{HERE}/runs/{run}/dev_preds_{it}.json", "w"))
    print(run, it, {k: round(ev[k], 3) for k in ("valid", "parse_ok", "none_P", "none_R", "obj_F1", "cap_F1", "count_acc", "rel_inv_F1", "layer_F1", "vocab_pct", "size_acc", "size_within1", "select")}, f"{time.time()-t0:.0f}s", flush=True)
json.dump(res_all, open(f"{HERE}/runs/{run}/dev_metrics.json", "w"), indent=1)
