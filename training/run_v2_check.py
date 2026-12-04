"""Re-run the first 60 pilot items with the SPEC v2 labeller and compare v2-rule compliance against the pilot (v1) outputs."""
import json, collections, sys, os
import label
from label import label_items, cost_of
from validate import validate, LINT_CODES
sys.path.insert(0, os.path.join(label.ROOT, "experiments", "caption_analysis"))
from run_pilot import select

items = select(200)[:60]
recs = label_items(items, run="v2-check")
old = {json.loads(l)["id"]: json.loads(l) for l in open(f"{label.DATA}pilot/labels.jsonl")}
def stats(outs):
    c = collections.Counter(); n = 0
    for o in outs:
        if o is None: continue
        n += 1
        r = validate(o)
        for code in {e["code"] for e in r.errors}: c[code] += 1
        c["valid"] += r.ok
        c["none"] += o.strip() == "none"
    return n, c
n1, c1 = stats([old[i["id"]]["output"] for i in items if i["id"] in old and old[i["id"]]["output"]])
n2, c2 = stats([r["output"] for r in recs])
print("v1 pilot outputs checked with v2 validator:", n1, dict(c1))
print("v2 labeller outputs (after repair):", n2, dict(c2))
print("first-pass valid v2:", sum(r["first_valid"] for r in recs), "/", len(recs), " final valid:", sum(r["valid"] for r in recs))
print("first-pass error codes v2:", collections.Counter(e["code"] for r in recs for e in r["first_errors"]))
u = collections.Counter()
for r in recs:
    for k, v in (r["usage"] or {}).items(): u[k] += v
print("usage", dict(u), "cost", sum(cost_of(r["usage"]) for r in recs if r["usage"]))
json.dump([{k: r[k] for k in ("id","source","text","output","valid","first_valid")} for r in recs], open(f"{label.DATA}pilot/v2_check.json","w"), indent=1)
for r in recs:
    if "logo" in r["text"].lower() or "sticker" in r["text"].lower() or "poster" in r["text"].lower() or "patch" in r["text"].lower():
        print("---", r["text"][:150], "\n", r["output"].replace("\n"," / "), "| old:", (old.get(r["id"]) or {}).get("output","").replace("\n"," / ")[:100])
for r in recs:
    if not r["valid"]: print("DROPPED", r["text"][:100], r["errors"])
