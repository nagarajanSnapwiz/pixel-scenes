"""Build data/scene_graph/sft_v5 (chat format, same system line as sft_v4 / planner.json).

train = sft_v4/train with the surround add-on lines (labels_v5/surround_train.jsonl, row-aligned with sft_v4 by id)
        + every valid training story label (data/story_v5/train_chunks/labels_*.jsonl), minus a held-out story slice for valid
        and minus any story that is a near-duplicate of a held-out test story; shuffled (seed 20261213).
valid = sft_v4/valid with surround lines + the held-out story slice (VALID_STORIES, picked by a hash of the sid).
test  = sft_v4/test.jsonl copied byte for byte (the v4 test split is untouched; it has no surround lines, so score surround
        separately).  Extra test files: test_story.jsonl (100 hand-checked stories, data/story_v5/test_gold.jsonl) and
        test_surround30.jsonl (30 unusual prompts, data/story_v5/surround_test30_gold.jsonl).
The pilot labels (seeds 0-119, older prompt versions) are not used.  Reports token lengths with the SmolLM2 tokenizer.
"""
import collections, glob, hashlib, json, os, random, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v5_common import V4_DATA, SG, STORY, read_jsonl, load_vocab  # noqa: E402
from validate_v5 import validate  # noqa: E402
from dedupe_v5 import Deduper, grams, norm, sents  # noqa: E402

SYSTEM = "Convert the scene description into a scene graph."
O = f"{SG}sft_v5/"
VALID_STORIES = 300


def chat(inp, out):
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": inp}, {"role": "assistant", "content": out}]}


def prompt_rows(split):
    sft = read_jsonl(f"{V4_DATA}sft_v4/{split}.jsonl")
    lab = read_jsonl(f"{SG}labels_v5/surround_{split}.jsonl")
    assert len(sft) == len(lab)
    rows = []
    for r in lab:
        m = sft[int(r["id"].split("-")[1])]["messages"]
        assert m[1]["content"] == r["input"] and m[2]["content"] == r["output_v4"]
        rows.append(("prompt" if r["surround"] else "prompt_nosur", chat(r["input"], r["output"])))
    return rows


def main():
    os.makedirs(O, exist_ok=True)
    vocab = load_vocab()
    test = read_jsonl(f"{STORY}test_gold.jsonl")
    t_sent = {norm(s) for r in test for s in sents(r["input"]) if len(norm(s).split()) >= 5}
    t_grams = {}
    for r in test:
        for g in grams(r["input"]):
            t_grams.setdefault(g, set()).add(r["sid"])

    stories, n_drop_test, n_invalid, seen = [], 0, 0, set()
    dd, n_dup = Deduper(), collections.Counter()   # chunks were deduped within a run only: repeat the check across all chunks
    for p in sorted(glob.glob(f"{STORY}train_chunks/labels_*.jsonl")):
        if p.endswith(("_dropped.jsonl",)):
            continue
        for r in read_jsonl(p):
            if r["sid"] in seen or not r.get("valid"):
                continue
            seen.add(r["sid"])
            g = grams(r["input"])
            hits = collections.Counter(s for x in g for s in t_grams.get(x, ()))
            if any(norm(s) in t_sent for s in sents(r["input"]) if len(norm(s).split()) >= 5) or (hits and max(hits.values()) / len(g) >= 0.4):
                n_drop_test += 1
                continue
            why = dd.check(r["input"])
            if why:
                n_dup[why] += 1
                continue
            dd.add(r["input"], r["sid"])
            if not validate(r["output"], vocab, kind="story", n_sent=r["n_sent"]).ok:  # labels were validated at write time; re-check
                n_invalid += 1
                continue
            stories.append(r)
    stories.sort(key=lambda r: hashlib.sha256(r["sid"].encode()).hexdigest())
    v_st, t_st = stories[:VALID_STORIES], stories[VALID_STORIES:]
    sets = {
        "train": prompt_rows("train") + [("story", chat(r["input"], r["output"])) for r in t_st],
        "valid": prompt_rows("valid") + [("story", chat(r["input"], r["output"])) for r in v_st],
        "test_story": [("story", chat(r["input"], r["output"])) for r in test],
        "test_surround30": [("prompt", chat(r["input"], r["output"])) for r in read_jsonl(f"{STORY}surround_test30_gold.jsonl")],
    }
    random.Random(20261213).shuffle(sets["train"])
    shutil.copyfile(f"{V4_DATA}sft_v4/test.jsonl", f"{O}test.jsonl")
    sets_for_stats = dict(sets, test=[("prompt_v4", json.loads(l)) for l in open(f"{O}test.jsonl")])

    from transformers import AutoTokenizer
    import numpy as np
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
    stats = {"stories_used": len(stories), "stories_dropped_near_test": n_drop_test, "stories_dropped_invalid": n_invalid, "stories_dropped_dedupe": dict(n_dup)}
    for name, rows in sets_for_stats.items():
        if name != "test":
            with open(f"{O}{name}.jsonl", "w") as f:
                for _, m in rows:
                    f.write(json.dumps(m, ensure_ascii=False) + "\n")
        by = collections.defaultdict(lambda: ([], []))
        for src, m in rows:
            msgs = m["messages"]
            full = len(tok.encode(tok.apply_chat_template(msgs, tokenize=False), add_special_tokens=False))
            out = len(tok.encode(msgs[2]["content"], add_special_tokens=False))
            for k in (src.split("_")[0], "all"):
                by[k][0].append(full); by[k][1].append(out)
        stats[name] = {k: {"n": len(f), "full_mean": round(float(np.mean(f))), "full_p95": int(np.percentile(f, 95)), "full_p99": int(np.percentile(f, 99)),
                           "full_max": int(max(f)), "full_gt640": int(sum(x > 640 for x in f)),
                           "out_mean": round(float(np.mean(o))), "out_p95": int(np.percentile(o, 95)), "out_p99": int(np.percentile(o, 99)),
                           "out_max": int(max(o)), "out_gt300": int(sum(x > 300 for x in o))} for k, (f, o) in sorted(by.items())}
    json.dump(stats, open(f"{O}stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
