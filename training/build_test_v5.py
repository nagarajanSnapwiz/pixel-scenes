"""Held-out SPEC v5 test sets (never used in training).

(a) stories: gen_stories_v5 with seeds 900000+ (training uses 0..99999), labelled by label_story_v5 (effort low, own cache stage)
    -> data/story_v5/test_draft.jsonl.  The draft is then hand-checked line by line; corrected gold goes to data/story_v5/test_gold.jsonl
    and every correction to data/story_v5/test_corrections.jsonl (apply_test_corrections_v5.py).
(b) 30 unusual scene prompts for surroundings: v4 graph from the label_v4 system prompt (gpt-6-luna, low, validated + canonical
    direction), then the surround add-on labeller -> data/story_v5/surround_test30_draft.jsonl, hand-checked the same way.
(c) the v4 test split (594) stays untouched: sft_v5/test.jsonl is a byte-identical copy of sft_v4/test.jsonl (build_sft_v5.py).

    python build_test_v5.py stories [--n 120]
    python build_test_v5.py prompts
"""
import json, os, sys
from v5_common import STORY, write_jsonl, call, cache_file, sha, ITEMS_SCHEMA, spent, load_vocab, MODEL
import gen_stories_v5, label_story_v5

TEST_SEED0 = 900000

UNUSUAL = [
    "a candy factory with chocolate rivers", "a volcano lair with a villain at a control panel", "an underwater train station",
    "a library inside a giant tree", "a robot repair shop on the moon", "a haunted ballroom at midnight", "a dragon's treasure cave",
    "a bakery run by mice", "an ice hotel lobby", "a mushroom village in the rain", "a pirate ship's hold full of barrels",
    "a greenhouse on a space station", "a wizard's potion classroom", "a submarine control room", "a desert oasis market at dusk",
    "a toy workshop at the north pole", "a cloud castle above the sea", "a dinosaur museum after closing time", "a beehive interior",
    "a jungle temple with vines and statues", "a subway platform at night", "a frozen waterfall with penguins", "a circus tent backstage",
    "an abandoned amusement park in fog", "a goblin market in a tunnel", "a lighthouse keeper's kitchen", "a crystal mine with glowing gems",
    "a coral reef school for fish", "a cozy treehouse bedroom", "a medieval blacksmith forge",
]


def stories(n=120):
    keep, drop = gen_stories_v5.generate(TEST_SEED0, n, effort="none")
    os.makedirs(STORY, exist_ok=True)
    write_jsonl(f"{STORY}test_stories_raw.jsonl", keep)
    recs = label_story_v5.label(keep, effort="low", stage="test_label")
    src = {s["sid"]: s for s in keep}
    for r in recs:
        r["brief"] = src[r["sid"]]["brief"]; r["sentences"] = src[r["sid"]]["sentences"]
    write_jsonl(f"{STORY}test_draft.jsonl", recs)
    print(json.dumps({"stories": len(keep), "dedupe_dropped": len(drop), "draft_valid": sum(r["valid"] for r in recs), "spent": round(spent(), 4)}))


def prompts():
    import label_v4
    from validate import validate as v4v, canonical_direction
    from label_surround_v5 import label as sur_label
    vocab = load_vocab()
    jobs = [(sha(MODEL, "low", label_v4.PROMPT_VERSION, "test30", t), t) for t in UNUSUAL]
    from v5_common import run_item_batches
    res = run_item_batches("test30_v4", jobs, label_v4.SYSTEM, lambda i, t: f"### Input {i}\n{t}", 10, workers=3, effort="low")
    items = []
    for i, (k, t) in enumerate(jobs):
        g = res[k]["output"].strip()
        r = v4v(g, vocab, version=4, allow_legacy_dir=True)
        g = canonical_direction(g)
        items.append({"id": f"sur30-{i:02d}", "input": t, "graph": g, "v4_valid": r.ok, "v4_errors": [e["msg"] for e in r.errors]})
    recs = sur_label(items, "none", workers=3, stage_sfx="_test30")
    for it, r in zip(items, recs):
        r["v4_valid"], r["v4_errors"] = it["v4_valid"], it["v4_errors"]
    write_jsonl(f"{STORY}surround_test30_draft.jsonl", recs)
    print(json.dumps({"n": len(recs), "v4_invalid": sum(not r["v4_valid"] for r in recs), "spent": round(spent(), 4)}))


if __name__ == "__main__":
    {"stories": lambda: stories(int(sys.argv[3]) if len(sys.argv) > 3 else 120), "prompts": prompts}[sys.argv[1]]()
