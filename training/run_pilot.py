"""Pilot: label 200 mixed-source items from the TRAIN split, write labels.jsonl and pilot_report.md.

usage: run_pilot.py [--n 200] [--smoke 10]   (--smoke runs only the first N items, no report)
"""
import argparse, collections, json, os, random, statistics, sys

import label
from label import label_items, cost_of
from validate import validate, RELATIONS

DATA = label.DATA
PILOT_MIX = {"pickapic": 60, "pickapic_raw": 35, "coco": 35, "localized_narratives": 30, "partiprompts": 15,
             "vg_relationships": 10, "t2i_compbench_spatial": 7, "t2i_compbench": 8}   # sums to 200
SEED = 7
FULL_N = 9000   # planned full-scale labelling (train 8000 + dev 400 + test 600)


def select(n_total):
    train = [json.loads(l) for l in open(f"{DATA}splits/train_inputs.jsonl")]
    by = collections.defaultdict(list)
    for r in train:
        by[r["source"]].append(r)
    items = []
    scale = n_total / sum(PILOT_MIX.values())
    for s, n in PILOT_MIX.items():
        items += by[s][: max(1, round(n * scale))]    # train file is already seeded-shuffled
    random.Random(SEED).shuffle(items)
    return items[:n_total]


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def report(recs, items_path):
    N = len(recs)
    fv = sum(r["first_valid"] for r in recs)
    fv_final = sum(r["valid"] for r in recs)
    rep = [r for r in recs if r["repaired"]]
    fixed = sum(r["valid"] for r in rep)
    dropped = [r for r in recs if not r["valid"]]
    L = []
    w = L.append
    w("# Scene-graph labelling pilot (gpt-6-luna, reasoning effort `%s`)\n" % label.EFFORT)
    w(f"Items: {N} from the TRAIN split (mix: {json.dumps(PILOT_MIX)}). Prompt version `{label.PROMPT_VERSION}`, batch size {label.BATCH}, "
      "one repair round. Validator: `validate.py` (SPEC v1).\n")
    w("## Validity\n")
    w(f"- Valid before repair: **{fv}/{N} ({pct(fv, N)})**")
    w(f"- Valid after repair: **{fv_final}/{N} ({pct(fv_final, N)})**; dropped (still invalid): {len(dropped)} ({pct(len(dropped), N)})")
    w(f"- Repair round sent for {len(rep)} items; {fixed} became valid ({pct(fixed, len(rep))})\n")
    w("| source | n | valid first | valid final | `none` rate (valid) | objs/item | rels/item | layers/item |")
    w("|---|---|---|---|---|---|---|---|")
    by = collections.defaultdict(list)
    for r in recs:
        by[r["source"]].append(r)
    rel_c = collections.Counter(); err_c = collections.Counter(); oov_c = collections.Counter()
    nobj_all, nrel_all = [], []
    for s, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        ok = [r for r in rs if r["valid"]]
        P = [validate(r["output"]).parsed for r in ok]
        nn = sum(p["none"] for p in P)
        nonnone = [p for p in P if not p["none"]]
        mo = statistics.mean(len(p["objs"]) for p in nonnone) if nonnone else 0
        mr = statistics.mean(len(p["rels"]) for p in nonnone) if nonnone else 0
        ml = statistics.mean(len(p["layers"]) for p in nonnone) if nonnone else 0
        w(f"| {s} | {len(rs)} | {pct(sum(r['first_valid'] for r in rs), len(rs))} | {pct(len(ok), len(rs))} | {pct(nn, len(ok))} | {mo:.2f} | {mr:.2f} | {ml:.2f} |")
    P_all = [validate(r["output"]).parsed for r in recs if r["valid"]]
    nonnone = [p for p in P_all if not p["none"]]
    for p in nonnone:
        nobj_all.append(len(p["objs"])); nrel_all.append(len(p["rels"]))
        for x in p["rels"]:
            rel_c[x["rel"]] += 1
    w(f"\nOverall (valid, non-none, n={len(nonnone)}): objs/item mean {statistics.mean(nobj_all):.2f} (max {max(nobj_all)}), "
      f"rels/item mean {statistics.mean(nrel_all):.2f}; items with 0 rels: {pct(sum(1 for x in nrel_all if x == 0), len(nrel_all))}; "
      f"with count xN: {pct(sum(1 for p in nonnone if any(o['count'] > 1 for o in p['objs'])), len(nonnone))}; "
      f"with >=1 layer: {pct(sum(1 for p in nonnone if p['layers']), len(nonnone))}; "
      f"non-day: {pct(sum(1 for p in nonnone if p['time'] != 'day'), len(nonnone))}; non-clear weather: {pct(sum(1 for p in nonnone if p['weather'] != 'clear'), len(nonnone))}\n")
    w("## Relation distribution (valid items)\n")
    tot = sum(rel_c.values())
    w("| relation | count | share |\n|---|---|---|")
    for rname in RELATIONS:
        w(f"| {rname} | {rel_c[rname]} | {pct(rel_c[rname], tot)} |")
    w("\n## OOV / repair statistics\n")
    for r in recs:
        for e in r["first_errors"]:
            err_c[e["code"]] += 1
            if e["code"] == "oov":
                oov_c[e["word"]] += 1
    n_oov_items = sum(1 for r in recs if r["oov_words"])
    w(f"- Items with >=1 OOV word in first answer: {n_oov_items} ({pct(n_oov_items, N)}); total OOV word occurrences {sum(oov_c.values())}, distinct {len(oov_c)}")
    w(f"- First-pass error codes (occurrences): {dict(err_c.most_common())}")
    oov_items = [r for r in recs if r["oov_words"]]
    fx = sum(r["valid"] for r in oov_items)
    w(f"- Of items with OOV: {fx}/{len(oov_items)} valid after repair")
    w(f"- Most common first-pass OOV words: {', '.join(f'{k} ({v})' for k, v in oov_c.most_common(25))}")
    left = collections.Counter()
    for r in dropped:
        for e in r["errors"]:
            left[e["code"] + (":" + e["word"] if e["code"] == "oov" else "")] += 1
    w(f"- Errors remaining in dropped items: {dict(left.most_common(15))}\n")
    w("## Cost\n")
    tu = collections.Counter()
    for r in recs:
        for k, v in (r["usage"] or {}).items():
            tu[k] += v
    cost = sum(cost_of({k: v for k, v in (r["usage"] or {"input": 0, "cached": 0, "output": 0}).items()}) for r in recs)
    w(f"- Tokens (pilot, first + repair): input {tu['input']:.0f} (cached {tu['cached']:.0f}), output {tu['output']:.0f} (of which reasoning {tu['reasoning']:.0f})")
    w(f"- Per item: input {tu['input']/N:.0f}, output {tu['output']/N:.0f} tokens")
    w(f"- **ASSUMED prices** (no price available via API; set PRICE_IN_PER_M / PRICE_CACHED_IN_PER_M / PRICE_OUT_PER_M): "
      f"${label.PRICE_IN}/M input, ${label.PRICE_CACHED_IN}/M cached input, ${label.PRICE_OUT}/M output")
    w(f"- Estimated pilot cost ${cost:.3f}; **per item ${cost/N:.5f}**; projected for {FULL_N} items **${cost/N*FULL_N:.2f}** "
      f"(approx {tu['input']/N*FULL_N/1e6:.1f}M input + {tu['output']/N*FULL_N/1e6:.1f}M output tokens)")
    w("- Note: per-item usage = batch usage split equally; cached-token counts depend on prompt-cache hits and may differ on a full run.\n")
    w("## 40 random input -> output pairs (valid items, seed 11, NSFW keyword filter applied)\n")
    from common import is_nsfw as _nsfw
    EXTRA = {"sperm", "fetus", "corpse", "corpselike", "suicide", "murder", "kill", "killing", "blood", "bloody", "dead", "rape", "weed", "cocaine", "drugs"}
    is_nsfw = lambda t: _nsfw(t) or bool(EXTRA & set(__import__("re").findall(r"[a-z]+", t.lower())))
    ok = [r for r in recs if r["valid"] and not is_nsfw(r["text"])]
    for r in random.Random(11).sample(ok, min(40, len(ok))):
        tag = " (repaired)" if r["repaired"] else ""
        w(f"**[{r['source']}]{tag}** `{r['text'][:300]}`\n```\n{r['output']}\n```")
    w("\n## Dropped items (still invalid after repair)\n")
    for r in dropped[:15]:
        if is_nsfw(r["text"]):
            continue
        w(f"- [{r['source']}] `{r['text'][:160]}` -> errors: {[e['msg'] for e in r['errors']][:4]}")
    open(f"{DATA}pilot/pilot_report.md", "w").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    label.check_examples()
    items = select(a.n)
    if a.smoke:
        items = items[: a.smoke]
    recs = label_items(items, run="pilot-smoke" if a.smoke else "pilot")
    if a.smoke:
        for r in recs:
            print(r["source"], "|", r["text"][:100], "->", r["valid"], r["first_valid"], r["oov_words"])
            print(r["output"]); print()
        print("usage", {k: sum(r["usage"][k] for r in recs if r["usage"]) for k in ("input", "cached", "output", "reasoning")})
        return
    os.makedirs(f"{DATA}pilot", exist_ok=True)
    with open(f"{DATA}pilot/labels.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps({"id": r["id"], "source": r["source"], "input": r["text"], "output": r["output"],
                                "valid": r["valid"], "errors": [e["msg"] for e in r["errors"]],
                                "first_output": r["first_output"], "first_valid": r["first_valid"],
                                "first_errors": [e["msg"] for e in r["first_errors"]], "repaired": r["repaired"],
                                "oov_words": r["oov_words"], "usage": r["usage"]}, ensure_ascii=False) + "\n")
    report(recs, None)
    print("wrote pilot/labels.jsonl and pilot_report.md")


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(label.ROOT, "experiments", "caption_analysis"))
    main()
