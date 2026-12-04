"""Frozen-test evaluation.  usage: final_eval.py NAME MODEL_DIR [--fewshot] [--device mps|cpu]
Writes runs/<NAME>_test/{preds.jsonl,metrics.json,failures.json}"""
import argparse, collections, json, os, random, sys, time
from gen_lib import LABELS, SFT, HERE, DATA, read_jsonl, hf_generate
from eval_lib import evaluate, lenient, match_objs, fmt_table
from validate import validate
from t2i_gold import derive

ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("model")
ap.add_argument("--fewshot", action="store_true"); ap.add_argument("--device", default="mps"); ap.add_argument("--split", default="test")
a = ap.parse_args()
out_dir = f"{HERE}/runs/{a.name}_{a.split}"
os.makedirs(out_dir, exist_ok=True)
test = read_jsonl(f"{LABELS}{a.split}.jsonl")


def shots():
    """6 fixed few-shot examples drawn (seeded) from TRAIN labels: short, valid, covering none / layers / rels / count."""
    tr = read_jsonl(f"{LABELS}train.jsonl")
    rng = random.Random(3)
    pick = []
    want = [lambda p: p["none"], lambda p: not p["none"] and p["layers"] and p["rels"] and any(o["count"] > 1 for o in p["objs"]),
            lambda p: not p["none"] and len(p["objs"]) == 2 and p["rels"] and not p["layers"], lambda p: not p["none"] and len(p["layers"]) >= 2 and len(p["objs"]) >= 2,
            lambda p: not p["none"] and len(p["objs"]) == 1 and not p["rels"], lambda p: not p["none"] and any(r["b"] in ("ground", "water", "floor", "sky") for r in p["rels"])]
    for w in want:
        cands = [r for r in tr if len(r["input"].split()) <= 25 and len(r["output"]) < 400 and w(validate(r["output"]).parsed) and r not in pick]
        pick.append(rng.choice(cands))
    return [(r["input"], r["output"]) for r in pick]


t0 = time.time()
sh = shots() if a.fewshot else ()
preds = hf_generate(a.model, [r["input"] for r in test], device=a.device, shots=sh, batch=8 if a.fewshot else 16)
gen_secs = time.time() - t0
from repair import repair
rep = [repair(p) for p in preds]            # deterministic post-hoc repair (repair.py); raw predictions stay the primary numbers
preds_r = [t for t, _ in rep]
with open(f"{out_dir}/preds.jsonl", "w") as f:
    for r, p, (pr, rs) in zip(test, preds, rep):
        f.write(json.dumps({"id": r["id"], "source": r["source"], "input": r["input"], "gold": r["output"], "pred": p, "pred_repaired": pr, "repairs": [x["code"] for x in rs]}, ensure_ascii=False) + "\n")
rows = [{"source": r["source"], "gold": r["output"], "pred": p} for r, p in zip(test, preds)]
res = evaluate(rows)
res_rep = evaluate([{"source": r["source"], "gold": r["output"], "pred": p} for r, p in zip(test, preds_r)])
tg_r = [{"source": "t2i_compbench_spatial", "gold": d["text"], "pred": p} for r, p in zip(test, preds_r) if r["source"] == "t2i_compbench_spatial" and (d := derive(r["input"]))]
res_t2i_rep = evaluate(tg_r)["ALL"] if tg_r else None
# template-gold view for T2I-CompBench spatial
tg = [{"source": "t2i_compbench_spatial", "gold": d["text"], "pred": p} for r, p in zip(test, preds) if r["source"] == "t2i_compbench_spatial" and (d := derive(r["input"]))]
res_t2i = evaluate(tg)["ALL"] if tg else None


def categorize(gold, pred):
    cats = []
    g = validate(gold).parsed
    pp, ok, struct, rr = lenient(pred)
    if not struct: return ["unparseable (grammar)"]
    if not ok:
        codes = {e["code"] for e in rr.errors}
        if "oov" in codes: cats.append("out-of-vocab word")
        if "surface_obj" in codes or "worn_obj" in codes: cats.append("v2 lint (surface-as-obj / worn item as obj)")
    if g["none"] != pp["none"]:
        return cats + ["none mismatch: pred none, gold drawable" if pp["none"] else "none mismatch: gold none, pred drawable"]
    if g["none"]: return cats
    m = match_objs(g["objs"], pp["objs"])
    if len(m) < len(g["objs"]): cats.append("missing object")
    if len(m) < len(pp["objs"]): cats.append("extra/hallucinated object")
    if any(g["objs"][i]["count"] != pp["objs"][j]["count"] for i, j in m): cats.append("wrong count")
    if any(g["objs"][i].get("size") and g["objs"][i].get("size") != pp["objs"][j].get("size") for i, j in m): cats.append("wrong size class")
    if any(g["objs"][i]["caption"] != pp["objs"][j]["caption"] for i, j in m): cats.append("caption differs (same head noun)")
    gi = {i: j for i, j in m}; gid = {o["id"]: i for i, o in enumerate(g["objs"])}; pid = {o["id"]: i for i, o in enumerate(pp["objs"])}
    def cg(r):
        a_ = gi.get(gid.get(r["a"]));
        if a_ is None: return None
        if r["b"] in gid:
            b_ = gi.get(gid[r["b"]]);
            return None if b_ is None else (a_, r["rel"], b_)
        return (a_, r["rel"], r["b"])
    p2g = {j: i for i, j in m}
    def cp(r):
        if pid.get(r["a"]) not in p2g: return None
        a_ = pid[r["a"]]
        if r["b"] in pid: return (a_, r["rel"], pid[r["b"]]) if pid[r["b"]] in p2g else None
        return (a_, r["rel"], r["b"])
    G = {x for x in map(cg, g["rels"]) if x}; P = {x for x in map(cp, pp["rels"]) if x}
    pairs_g = {(x[0], x[2]) for x in G}; pairs_p = {(x[0], x[2]) for x in P}
    if G - P:
        if any(((x[0], x[2]) in pairs_p or (x[2], x[0]) in pairs_p) for x in G - P): cats.append("wrong relation / direction")
        else: cats.append("missing relation")
    if P - G and not any(((x[0], x[2]) in pairs_g or (x[2], x[0]) in pairs_g) for x in P - G): cats.append("extra relation")
    gl = {l["role"] for l in g["layers"]}; pl = {l["role"] for l in pp["layers"]}
    if gl - pl: cats.append("missing layer")
    if pl - gl: cats.append("extra layer")
    if g["time"] != pp["time"] or g["weather"] != pp["weather"]: cats.append("time/weather differs")
    return cats


fc = collections.Counter(); ex = collections.defaultdict(list); perfect = 0
for r, p in zip(test, preds):
    c = categorize(r["output"], p)
    if not c: perfect += 1
    for x in c:
        fc[x] += 1; ex[x].append({"input": r["input"], "gold": r["output"], "pred": p})
json.dump({"counts": fc, "perfect_items": perfect, "n": len(test), "examples": {k: v[:3] for k, v in ex.items()}}, open(f"{out_dir}/failures.json", "w"), indent=1)
json.dump({"metrics": res, "metrics_repair": res_rep, "t2i_template_gold": res_t2i, "t2i_template_gold_repair": res_t2i_rep, "n_repaired": sum(1 for _, rs in rep if rs), "gen_secs": gen_secs, "device": a.device}, open(f"{out_dir}/metrics.json", "w"), indent=1)
print(fmt_table(res)); print("WITH REPAIR"); print(fmt_table(res_rep))
print("T2I template-gold view:", {k: round(v, 3) for k, v in (res_t2i or {}).items() if isinstance(v, float)})
print("failure categories (items):", fc.most_common(), "perfect:", perfect, "/", len(test))
