"""Aggregate runs/quant/gen/*.jsonl into runs/quant/summary.json and a markdown table.  usage: quant_report.py [name ...]   (fp32 is the reference)"""
import json, os, sys, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_lib import LABELS, read_jsonl
from eval_lib import evaluate
from repair import repair_scene_graph

import argparse
_ap = argparse.ArgumentParser(); _ap.add_argument("names", nargs="*"); _ap.add_argument("--ids", default=f"{HERE}/runs/quant/test100_ids.json"); _ap.add_argument("--gendir", default="gen"); _ap.add_argument("--ref", default="fp32"); _ap.add_argument("--out", default="summary.json"); _A = _ap.parse_args()
G = f"{HERE}/runs/quant/{_A.gendir}"
test = {r["id"]: r for r in read_jsonl(f"{LABELS}test.jsonl")}
ids = json.load(open(_A.ids))


def load(name, mode):
    p = f"{G}/{name}_{mode}.jsonl"
    if not os.path.exists(p):
        return None
    rows = {json.loads(l)["i"]: json.loads(l) for l in open(p)}
    return rows if len(rows) == len(ids) else None


def metrics(raws, repair):
    preds = [repair_scene_graph(t)[0] if repair else t for t in raws]
    full = evaluate([{"source": test[i]["source"], "gold": test[i]["output"], "pred": p} for i, p in zip(ids, preds)])
    ev = full["ALL"]
    return {"valid": ev["valid"], "obj_F1": ev["obj_F1"], "cap_F1": ev["cap_F1"], "rel_F1": ev["rel_F1"], "size_acc": ev["size_acc"], "layer_F1": ev["layer_F1"],
            "per_source_rel_F1": {k: v["rel_F1"] for k, v in full.items() if k != "ALL"}}


SIZES = json.load(open(f"{HERE}/runs/quant/sizes.json")) if os.path.exists(f"{HERE}/runs/quant/sizes.json") else {}
names = _A.names or sorted({os.path.basename(p).rsplit("_", 1)[0] for p in glob.glob(f"{G}/*.jsonl")})
ref = {m: load(_A.ref, m) for m in ("plain", "con")}
out = {}
for n in names:
    d = {"size_mb": SIZES.get(n)}
    for mode in ("plain", "con"):
        rows = load(n, mode)
        if rows is None:
            continue
        raws = [rows[i]["raw"] for i in range(len(ids))]
        d[mode] = metrics(raws, False)
        d[mode]["tok_s"] = sum(r["ntok"] for r in rows.values()) / sum(r["secs"] for r in rows.values())
        d[mode]["mean_ntok"] = sum(r["ntok"] for r in rows.values()) / len(rows)
        if ref[mode]:
            d[mode]["identical"] = sum(raws[i] == ref[mode][i]["raw"] for i in range(len(ids))) / len(ids)
        if mode == "con":
            d["con_repair"] = metrics(raws, True)
            d["con_repair"]["dead_ends"] = sum(r["dead_ends"] for r in rows.values())
        else:
            d["plain_repair"] = metrics(raws, True)
    out[n] = d
json.dump(out, open(f"{HERE}/runs/quant/{_A.out}", "w"), indent=1)
f = lambda x, p=1: "-" if x is None else (f"{x * 100:.0f}" if p == 0 else f"{x:.3f}")
print("| variant | MB | plain: ident% | valid% | obj F1 | rel F1 | size acc | tok/s | con+repair: ident% (raw con) | valid% | obj F1 | rel F1 | size acc | tok/s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n, d in out.items():
    p, c, cr = d.get("plain"), d.get("con"), d.get("con_repair")
    row = [n, f(d["size_mb"] and d["size_mb"] / 1000, 1) if False else (f"{d['size_mb']:.0f}" if d["size_mb"] else "-")]
    row += [f(p.get("identical"), 0), f(p["valid"], 0), f(p["obj_F1"]), f(p["rel_F1"]), f(p["size_acc"]), f"{p['tok_s']:.1f}"] if p else ["-"] * 6
    row += [f(c.get("identical"), 0), f(cr["valid"], 0), f(cr["obj_F1"]), f(cr["rel_F1"]), f(cr["size_acc"]), f"{c['tok_s']:.1f}"] if c else ["-"] * 6
    print("| " + " | ".join(row) + " |")
