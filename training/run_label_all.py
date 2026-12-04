"""Label all frozen splits (test, dev, train) with the SPEC v2 labeller; write data/scene_graph/labels/<split>.jsonl
(valid items only; dropped ones go to <split>_dropped.jsonl) and labels/label_summary.json (counts, tokens, cost)."""
import json, os, sys, collections, time
import label
from label import label_items, cost_of
DATA = label.DATA
OUT = f"{DATA}labels/"
os.makedirs(OUT, exist_ok=True)
CHUNK = 500

def main():
    summary = {}
    for split in ("test", "dev", "train"):
        items = [json.loads(l) for l in open(f"{DATA}splits/{split}_inputs.jsonl")]
        recs = []
        t0 = time.time()
        for i in range(0, len(items), CHUNK):
            recs += label_items(items[i:i + CHUNK], run=f"full-{split}")
            print(split, i + CHUNK, "/", len(items), f"{time.time()-t0:.0f}s", flush=True)
        keep = {"id", "source", "text", "output", "valid", "errors", "first_output", "first_valid", "first_errors", "repaired", "oov_words", "usage"}
        meta = {it["id"]: it for it in items}
        good, bad = [], []
        for r in recs:
            row = {k: r[k] for k in keep}
            row["input"] = row.pop("text")
            row["errors"] = [e["msg"] for e in row["errors"]]; row["first_errors"] = [e["msg"] for e in row["first_errors"]]
            for k in ("group", "category", "rich"):
                if k in meta[r["id"]]: row[k] = meta[r["id"]][k]
            (good if r["valid"] else bad).append(row)
        with open(f"{OUT}{split}.jsonl", "w") as f:
            for r in good: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(f"{OUT}{split}_dropped.jsonl", "w") as f:
            for r in bad: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        by = collections.defaultdict(lambda: collections.Counter())
        for r in recs:
            by[r["source"]]["n"] += 1; by[r["source"]]["valid"] += r["valid"]; by[r["source"]]["first_valid"] += r["first_valid"]
            by[r["source"]]["none"] += bool(r["valid"] and r["output"].strip() == "none")
        u = collections.Counter()
        for r in recs:
            for k, v in (r["usage"] or {}).items(): u[k] += v
        summary[split] = {"n": len(recs), "valid": len(good), "dropped": len(bad), "by_source": {k: dict(v) for k, v in by.items()},
                          "usage": dict(u), "cost_usd_assumed_prices": sum(cost_of(r["usage"]) for r in recs if r["usage"])}
        json.dump(summary, open(f"{OUT}label_summary.json", "w"), indent=1)
        print(split, summary[split]["valid"], "valid of", len(recs), flush=True)

if __name__ == "__main__":
    main()
