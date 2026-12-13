"""Apply the hand corrections to the luna test drafts -> gold.

    python apply_test_corrections_v5.py stories   # data/story_v5/test_draft.jsonl + test_corrections.jsonl -> test_gold.jsonl
    python apply_test_corrections_v5.py prompts   # surround_test30_draft.jsonl + surround_test30_corrections.jsonl -> surround_test30_gold.jsonl

Correction rows: {"sid"|"id", "ops": [[op, scene, a, b], ...], "cats": [...], "note": "..."}
    ["sub", k, old_line, new_line]   replace an exact line in scene k (0-based)
    ["del", k, old_line, null]       delete an exact line in scene k
    ["add", k, anchor_line, new]     insert new after the exact anchor line in scene k ("^" = before the first beat line, "$" = end)
    ["full", null, null, text]       replace the whole output
Every op must match exactly once, and the result must pass validate_v5 strictly, or the script stops.
A story with no correction row was checked and accepted as is.
"""
import json, sys
from v5_common import STORY, read_jsonl, write_jsonl, load_vocab
from validate_v5 import validate


def apply(text, ops):
    if any(o[0] == "full" for o in ops):
        return [o for o in ops if o[0] == "full"][0][3].strip()
    scenes = [s.split("\n") for s in text.split("\nscene\n")]
    for op, k, a, b in ops:
        L = scenes[k]
        if op == "add" and a in ("^", "$"):
            i = next((j for j, l in enumerate(L) if l.startswith("beat ")), len(L)) if a == "^" else len(L)
            L.insert(i, b); continue
        hits = [j for j, l in enumerate(L) if l == a]
        assert len(hits) == 1, f"op {op} scene {k}: '{a}' matched {len(hits)} times"
        j = hits[0]
        if op == "sub":
            L[j] = b
        elif op == "del":
            del L[j]
        elif op == "add":
            L.insert(j + 1, b)
        else:
            raise ValueError(op)
    return "\n".join("\n".join(s) for s in [scenes[0]] + [["scene"] + s for s in scenes[1:]])


def main(kind):
    vocab = load_vocab()
    if kind == "stories":
        draft = {r["sid"]: r for r in read_jsonl(f"{STORY}test_draft.jsonl")}
        corr = {c["sid"]: c for c in read_jsonl(f"{STORY}test_corrections.jsonl")}
        ids = sorted(draft)[:100]
        out_p, key = f"{STORY}test_gold.jsonl", "sid"
    else:
        draft = {r["id"]: r for r in read_jsonl(f"{STORY}surround_test30_draft.jsonl")}
        corr = {c["id"]: c for c in read_jsonl(f"{STORY}surround_test30_corrections.jsonl")}
        ids = sorted(draft)
        out_p, key = f"{STORY}surround_test30_gold.jsonl", "id"
    gold, n_corr, cats, n_lines_changed, bad = [], 0, {}, 0, []
    for i in ids:
        d = draft[i]
        text = d["output"] or ""
        c = corr.get(i)
        try:
            g = apply(text, c["ops"]) if c else text
        except AssertionError as e:
            bad.append((i, [str(e)])); continue
        r = validate(g, vocab, kind="story" if kind == "stories" else "prompt", n_sent=len(d["sentences"]) if kind == "stories" else None)
        if not r.ok:
            bad.append((i, [e["msg"] if isinstance(e, dict) else str(e) for e in r.errors]))
            continue
        if c:
            n_corr += 1
            n_lines_changed += len(c["ops"])
            for x in c["cats"]:
                cats[x] = cats.get(x, 0) + 1
        row = {key: i, "input": d["input"], "output": g, "draft": text, "draft_valid": d.get("valid", True), "corrected": bool(c)}
        if kind == "stories":
            row["sentences"] = d["sentences"]; row["brief"] = d.get("brief")
        gold.append(row)
    if bad:
        for b in bad:
            print("INVALID", b)
        sys.exit(1)
    write_jsonl(out_p, gold)
    print(json.dumps({"n": len(gold), "corrected": n_corr, "ops": n_lines_changed, "categories": dict(sorted(cats.items(), key=lambda x: -x[1]))}))


if __name__ == "__main__":
    main(sys.argv[1])
