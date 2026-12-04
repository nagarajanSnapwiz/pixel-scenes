"""Accuracy gate: score gen_py/browser generations (jsonl rows {id,set,text,...}) against the v4 gold, and compare with the reference (current int8) run.
usage: score_gate.py REF.jsonl NAME=PATH [NAME=PATH ...]   -> markdown table + fast_v4/results/gate.json
metrics (eval_lib_v4.evaluate ALL; raw and +repair_v4): obj/cap/rel/layer F1, anim acc, far F1; identical% = text equal to the reference run on the same ids (test200 and probe separately)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); PAR = os.path.dirname(HERE); sys.path.insert(0, PAR)
os.chdir(PAR)
from gen_lib import DATA, read_jsonl
from eval_lib_v4 import evaluate, horizon_report
from repair_v4 import repair
test = {r["id"]: r for r in read_jsonl(f"{DATA}labels_v4/test.jsonl")}
probe = read_jsonl(f"{DATA}labels_v4/probe.jsonl"); probe_by = {r["id"]: r for r in probe}
ld = lambda p: {json.loads(l)["id"]: json.loads(l) for l in open(p)}
ref = ld(sys.argv[1]); res = {}
ids200 = set(json.load(open(f"{PAR}/runs/quant/test200_v4_ids.json")))
f = lambda x: "-" if x is None else f"{x:.3f}"
for spec in [sys.argv[1] if "=" not in sys.argv[1] else None] + sys.argv[2:]:
    if spec is None: continue
    name, p = spec.split("=", 1) if "=" in spec else ("ref", spec)
    g = ld(p); t = [g[i] for i in g if i in ids200 and i in test]; pr = [g[q["id"]] for q in probe if q["id"] in g]
    r = {"n_test": len(t), "n_probe": len(pr)}
    rows = [{"source": "all", "gold": test[x["id"]]["output"], "pred": x["text"]} for x in t]
    rows_r = [{**q, "pred": repair(q["pred"])[0]} for q in rows]
    r["raw"] = evaluate(rows)["ALL"]; r["rep"] = evaluate(rows_r)["ALL"]
    r["ident_test"] = sum(x["text"] == ref[x["id"]]["text"] for x in t if x["id"] in ref) / max(1, len(t))
    r["ident_probe"] = sum(x["text"] == ref[x["id"]]["text"] for x in pr if x["id"] in ref) / max(1, len(pr))
    r["ident_all"] = (sum(x["text"] == ref[x["id"]]["text"] for x in t + pr if x["id"] in ref)) / max(1, len(t) + len(pr))
    if pr:
        prows = [{"source": "probe", "gold": probe_by[x["id"]]["output"], "pred": repair(x["text"])[0], "input": probe_by[x["id"]]["input"]} for x in pr]
        r["probe"] = horizon_report(prows)
    res[name] = r
json.dump(res, open(f"{HERE}/results/gate.json", "w"), indent=1, default=str)
print("| variant | n test/probe | identical% test | probe | all | obj F1 raw/+rep | cap F1 | rel F1 | layer F1 | anim acc | far F1 | size acc | probe far F1 |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n, r in res.items():
    g, rp = r["raw"], r["rep"]; pv = r.get("probe", {}).get("vs_gold", {})
    c = lambda k: f"{f(g[k])} / {f(rp[k])}"
    print(f"| {n} | {r['n_test']}/{r['n_probe']} | {100*r['ident_test']:.1f} | {100*r['ident_probe']:.1f} | {100*r['ident_all']:.1f} | {c('obj_F1')} | {c('cap_F1')} | {c('rel_F1')} | {c('layer_F1')} | {c('anim_acc')} | {c('far_F1')} | {c('size_acc')} | {f(pv.get('far_F1'))} |")
