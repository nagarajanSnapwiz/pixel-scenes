"""Metrics for constrained vs unconstrained decoding (+ repair) on the dev split, using eval_lib.evaluate (same code as final_eval.py).
usage: constrained_eval.py GEN_DIR [--mlx runs/v3_lr2e-5/dev_preds_1976.json]   (GEN_DIR from constrained_gen.py)"""
import argparse, collections, json, statistics, time
from gen_lib import LABELS, read_jsonl
from eval_lib import evaluate, lenient, lemma
from validate import validate, head_noun, load_vocab
from repair import repair_scene_graph

ap = argparse.ArgumentParser()
ap.add_argument("gen_dir"); ap.add_argument("--mlx", default=None); ap.add_argument("--n", type=int, default=0)
a = ap.parse_args()
dev = read_jsonl(f"{LABELS}dev.jsonl")
vocab = load_vocab()


def load(mode):
    rows = {}
    for l in open(f"{a.gen_dir}/{mode}.jsonl"):
        r = json.loads(l); rows[r["i"]] = r
    return rows


unc, con = load("unc"), load("con")
idx = sorted(set(unc) & set(con))
if a.n:
    idx = idx[:a.n]
print("items", len(idx))
rows = {}
rep_ms = []
repairs = {}
for name, src in (("unconstrained", unc), ("constrained", con)):
    rows[name] = [src[i]["pred"] for i in idx]
    t0 = time.perf_counter()
    out = [repair_scene_graph(p) for p in rows[name]]
    rep_ms.append((time.perf_counter() - t0) * 1000 / len(idx))
    rows[name + "+repair"] = [t for t, _ in out]
    repairs[name] = [r for _, r in out]
if a.mlx:
    m = json.load(open(a.mlx))
    rows["mlx_batch_ref"] = [m[i] for i in idx]
    rows["mlx_batch_ref+repair"] = [repair_scene_graph(p)[0] for p in rows["mlx_batch_ref"]]

METRICS = ["valid", "obj_F1", "cap_F1", "rel_F1", "size_acc", "layer_F1", "count_acc", "vocab_pct", "none_P", "none_R"]
res = {}
for name, preds in rows.items():
    ev = evaluate([{"source": dev[i]["source"], "gold": dev[i]["output"], "pred": p} for i, p in zip(idx, preds)])["ALL"]
    res[name] = {k: ev[k] for k in METRICS}


def oov_head_objs(text):
    r = validate(text or "")
    if r.parsed is None or r.parsed["none"]:
        return []
    return [o for o in r.parsed["objs"] if head_noun(o["words"]) not in vocab]


# head-noun OOV objects
stats = {}
for name in ("unconstrained", "constrained"):
    n_oov = sum(len(oov_head_objs(p)) for p in rows[name])
    lost = sum(1 for rp in repairs[name] for r in rp if r["code"] == "drop_obj")
    stats[name] = {"raw_oov_head_objs": n_oov, "objs_dropped_by_repair": lost,
                   "items_collapsed_to_none": sum(1 for rp in repairs[name] if any(r["code"] == "to_none" for r in rp))}

# hit rate of the head noun for the OOV-head objects of the unconstrained run, aligned by object position/id with the other runs
def objs(text):
    r = validate(text or "")
    return [] if r.parsed is None or r.parsed["none"] else r.parsed["objs"]


hits = collections.Counter(); examples = []
for k, i in enumerate(idx):
    gold = validate(dev[i]["output"]).parsed
    gheads = {lemma(head_noun(o["words"])) for o in gold["objs"]} if gold and not gold["none"] else set()
    uo, co = objs(rows["unconstrained"][k]), objs(rows["constrained"][k])
    ro = objs(rows["unconstrained+repair"][k])
    for j, o in enumerate(uo):
        if head_noun(o["words"]) in vocab:
            continue
        hits["n"] += 1
        # constrained counterpart: same position with the same id, else same position
        c = next((x for x in co if x["id"] == o["id"]), co[j] if j < len(co) else None)
        r_ = next((x for x in ro if x["id"] == o["id"]), None)
        if c is not None:
            hits["con_present"] += 1
            hits["con_head_hit"] += lemma(head_noun(c["words"])) in gheads
        if r_ is not None:
            hits["rep_present"] += 1
            hits["rep_head_hit"] += lemma(head_noun(r_["words"])) in gheads
        examples.append({"item": i, "input": dev[i]["input"], "unconstrained": o["caption"], "repaired": r_["caption"] if r_ else None,
                         "constrained": c["caption"] if c else None, "gold": [g["caption"] for g in gold["objs"]] if gold and not gold["none"] else [],
                         "hit": bool(c and lemma(head_noun(c["words"])) in gheads)})

# latency
secs_u = [unc[i]["secs"] for i in idx]; secs_c = [con[i]["secs"] for i in idx]
ntok_u = [unc[i]["ntok"] for i in idx]; ntok_c = [con[i]["ntok"] for i in idx]
lat = {"unc_ms_per_item": 1000 * statistics.mean(secs_u), "con_ms_per_item": 1000 * statistics.mean(secs_c),
       "overhead_ms_per_item": 1000 * (statistics.mean(secs_c) - statistics.mean(secs_u)),
       "overhead_pct": 100 * (statistics.mean(secs_c) / statistics.mean(secs_u) - 1),
       "unc_ms_per_token": 1000 * sum(secs_u) / sum(ntok_u), "con_ms_per_token": 1000 * sum(secs_c) / sum(ntok_c),
       "median_overhead_ms": 1000 * statistics.median([c - u for u, c in zip(secs_u, secs_c)]),
       "first_100_overhead_ms": 1000 * (statistics.mean(secs_c[:100]) - statistics.mean(secs_u[:100])),
       "last_100_overhead_ms": 1000 * (statistics.mean(secs_c[-100:]) - statistics.mean(secs_u[-100:])),
       "repair_ms_per_item": rep_ms, "dead_ends": sum(con[i]["dead_ends"] for i in idx),
       "tokens_unc": sum(ntok_u), "tokens_con": sum(ntok_c)}

# remaining invalid reasons
inv = {}
for name in ("unconstrained", "constrained", "unconstrained+repair", "constrained+repair"):
    c = collections.Counter()
    for p in rows[name]:
        r = validate(p)
        for code in {e["code"] for e in r.errors}:
            c[code] += 1
    inv[name] = dict(c)

# how often does constraint change the output at all
changed = sum(1 for k in range(len(idx)) if rows["unconstrained"][k] != rows["constrained"][k])
out = {"n": len(idx), "metrics": res, "oov_head": stats, "head_hit": dict(hits), "latency": lat, "invalid_codes": inv, "changed_items": changed,
       "repair_codes": {n: dict(collections.Counter(r["code"] for rp in repairs[n] for r in rp)) for n in repairs}}
json.dump(out, open(f"{a.gen_dir}/metrics.json", "w"), indent=1)
json.dump(examples, open(f"{a.gen_dir}/oov_head_examples.json", "w"), indent=1)
print(json.dumps(out, indent=1))
print("| variant | " + " | ".join(METRICS) + " |")
for name, m in res.items():
    print(f"| {name} | " + " | ".join(f"{m[k]:.3f}" for k in METRICS) + " |")
