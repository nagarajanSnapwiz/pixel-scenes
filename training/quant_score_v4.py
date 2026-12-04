"""Score runs/quant/gen_v4/*_{test200,probe}_con.jsonl with eval_lib_v4 (raw and + repair_v4) and compare to the fp32 ONNX run.
usage: quant_score_v4.py [names...]   (default fp32 int8wo mix_edge8 q4_b32) -> prints markdown, writes runs/quant/summary_v4.json"""
import json, os, sys
from gen_lib import DATA, read_jsonl
from eval_lib_v4 import evaluate, horizon_report
from repair_v4 import repair
HERE = os.path.dirname(os.path.abspath(__file__))
names = sys.argv[1:] or ["fp32", "int8wo", "mix_edge8", "q4_b32"]
test = {r["id"]: r for r in read_jsonl(f"{DATA}labels_v4/test.jsonl")}
probe = read_jsonl(f"{DATA}labels_v4/probe.jsonl")
ld = lambda n, s: [json.loads(l) for l in open(f"{HERE}/runs/quant/gen_v4/{n}_{s}_con.jsonl")] if os.path.exists(f"{HERE}/runs/quant/gen_v4/{n}_{s}_con.jsonl") else None
ref = {s: ld("fp32", s) for s in ("test200", "probe")}
res = {}
for n in names:
    t = ld(n, "test200"); p = ld(n, "probe")
    r = {}
    if t:
        rows = [{"source": "all", "gold": test[x["id"]]["output"], "pred": x["raw"]} for x in t]
        rows_r = [{**q, "pred": repair(q["pred"])[0]} for q in rows]
        r["n_test"] = len(t); r["raw"] = evaluate(rows)["ALL"]; r["rep"] = evaluate(rows_r)["ALL"]
        r["tok_s"] = sum(x["ntok"] for x in t) / sum(x["secs"] for x in t)
        r["dead_ends"] = sum(x["dead_ends"] for x in t)
        if ref["test200"] and n != "fp32":
            rm = {x["id"]: x["raw"] for x in ref["test200"]}
            same = [x["raw"] == rm[x["id"]] for x in t if x["id"] in rm]
            r["identical"] = sum(same) / len(same)
    if p:
        rows = [{"source": "probe", "gold": q["output"], "pred": x["raw"], "input": q["input"]} for q, x in zip(probe, p)]
        r["probe_n"] = len(p)
        r["probe"] = horizon_report([{**q, "pred": repair(q["pred"])[0]} for q in rows])
        if ref["probe"] and n != "fp32":
            rm = {x["id"]: x["raw"] for x in ref["probe"]}
            r["probe_identical"] = sum(x["raw"] == rm[x["id"]] for x in p) / len(p)
    res[n] = r
json.dump(res, open(f"{HERE}/runs/quant/summary_v4.json", "w"), indent=1, default=str)
f = lambda x: "-" if x is None else f"{x:.3f}"
print("| variant | n | valid raw | obj F1 | cap F1 | rel F1 | layer F1 | size acc | anim acc | far F1 | identical vs fp32 | tok/s | probe far F1 | probe shape acc |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n, r in res.items():
    if "raw" not in r: continue
    g, rp = r["raw"], r["rep"]
    pv = r.get("probe", {}).get("vs_gold", {})
    print(f"| {n} (raw / +repair) | {r['n_test']} | {f(g['valid'])} | {f(g['obj_F1'])} / {f(rp['obj_F1'])} | {f(g['cap_F1'])} / {f(rp['cap_F1'])} | {f(g['rel_F1'])} / {f(rp['rel_F1'])} | {f(g['layer_F1'])} / {f(rp['layer_F1'])} | {f(g['size_acc'])} / {f(rp['size_acc'])} | {f(g['anim_acc'])} / {f(rp['anim_acc'])} | {f(g['far_F1'])} / {f(rp['far_F1'])} | {f(r.get('identical'))} | {r['tok_s']:.1f} | {f(pv.get('far_F1'))} | {f(pv.get('far_shape_acc'))} |")
