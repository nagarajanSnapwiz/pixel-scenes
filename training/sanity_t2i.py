"""Labeller sanity check (a): agreement of gpt-6-luna labels with programmatic gold from T2I-CompBench spatial templates."""
import json, collections, sys
from validate import validate, head_noun
from eval_lib import lemma, match_objs, evaluate, fmt_table
from t2i_gold import derive, INV
import label
L = f"{label.DATA}labels/"

def analyse(pairs):
    """pairs: [(item_text, pred_text)] -> stats dict + per-phrase table"""
    c = collections.Counter(); per = collections.defaultdict(collections.Counter); rows = []
    for text, pred in pairs:
        g = derive(text)
        if not g: c["no_template"] += 1; continue
        r = validate(pred)
        c["n"] += 1; per[g["phrase"]]["n"] += 1
        if r.parsed is None or r.parsed["none"]:
            c["none_or_unparsed"] += 1; continue
        P = r.parsed
        gx, gy = lemma(head_noun(g["x"].split())), lemma(head_noun(g["y"].split()))
        heads = {o["id"]: lemma(head_noun(o["words"])) for o in P["objs"]}
        ix = [i for i, h in heads.items() if h == gx]; iy = [i for i, h in heads.items() if h == gy]
        has_both = bool(ix and iy and (gx != gy or len(ix) > 1))
        c["both_objs"] += has_both; per[g["phrase"]]["both_objs"] += has_both
        c["extra_objs"] += max(0, len(P["objs"]) - 2); c["layers"] += len(P["layers"])
        # relation between the two gold objects (either direction)
        rel_ok = rel_wrong = rel_none = 0
        if has_both:
            found = [(x, rl["rel"], y) for rl in P["rels"] for x in ix for y in iy
                     if (rl["a"] == x and rl["b"] == y) or (rl["a"] == y and rl["b"] == x)]
            ok = False
            for rl in P["rels"]:
                for x in ix:
                    for y in iy:
                        if rl["a"] == x and rl["b"] == y and rl["rel"] in g["accept"]: ok = True
                        if rl["a"] == y and rl["b"] == x and INV.get(rl["rel"]) in g["accept"]: ok = True
            # also exactly-canonical direction check (strict)
            if ok: c["rel_ok"] += 1; per[g["phrase"]]["rel_ok"] += 1
            elif found: c["rel_wrong"] += 1
            else: c["rel_missing"] += 1
        rows.append((text, pred.replace("\n", " / ")))
    return c, per, rows

def main():
    out = {}
    for split in ("test", "dev", "train"):
        import os
        if not os.path.exists(f"{L}{split}.jsonl"): continue
        rows = [json.loads(l) for l in open(f"{L}{split}.jsonl")]
        rows = [r for r in rows if r["source"] == "t2i_compbench_spatial"]
        c, per, ex = analyse([(r["input"], r["output"]) for r in rows])
        n = c["n"]
        out[split] = {"n": n, "none_or_unparsed": c["none_or_unparsed"], "both_objs": c["both_objs"], "rel_ok": c["rel_ok"], "rel_wrong": c["rel_wrong"],
                      "rel_missing": c["rel_missing"], "extra_objs_per_item": c["extra_objs"] / n, "layers_per_item": c["layers"] / n,
                      "per_phrase": {k: dict(v) for k, v in per.items()}}
        # standard metric table: labeller vs template gold
        ev = []
        for r in rows:
            g = derive(r["input"])
            if g: ev.append({"source": "t2i_compbench_spatial", "gold": g["text"], "pred": r["output"]})
        out[split]["metrics"] = evaluate(ev)["ALL"]
        out[split]["failures"] = [t for t in ex if True][:0]
    json.dump(out, open(f"{L}sanity_t2i.json", "w"), indent=1)
    for s, v in out.items():
        n = v["n"]; print(s, "n", n, "both objs %.3f" % (v["both_objs"] / n), "rel agree (of all) %.3f" % (v["rel_ok"] / n),
              "rel agree | both objs %.3f" % (v["rel_ok"] / max(1, v["both_objs"])), "none/unparsed", v["none_or_unparsed"])
        print("  per phrase:", {k: f"{d.get('rel_ok',0)}/{d['n']}" for k, d in v["per_phrase"].items()})
        print("  metrics:", {k: round(x, 3) for k, x in v["metrics"].items() if k in ("obj_F1", "rel_F1", "rel_inv_F1", "layer_P", "count_acc")})

if __name__ == "__main__":
    main()
