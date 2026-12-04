"""Build the source pool and FROZEN train/dev/test input splits for scene-graph labelling.

Leakage control: every item gets a *group key* (Pick-a-Pic: normalized 8-word prefix;
COCO / Localized Narratives: the COCO image id; everything else: normalized text).
The split of a group is a pure hash of (SEED, key), so near-duplicates / same-image items can never
land in different splits, even for raw Pick-a-Pic prompts drawn later.  Within a split at most one item
per group is selected.  Splits are written once; re-running refuses to overwrite unless --force.

Output: data/scene_graph/splits/{train,dev,test}_inputs.jsonl  (+ manifest.json with counts and sha256)
"""
import argparse, hashlib, json, os, random, re, sys, zipfile, collections

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "caption_analysis"))
from common import norm_key, prefix_key, is_nsfw  # stdlib-only helpers from the corpus analysis

FILT = f"{ROOT}/data/caption_corpora/filtered/"
RAW = f"{ROOT}/data/caption_corpora/raw/"
OUT = f"{ROOT}/data/scene_graph/splits/"
SEED = 20260611

# bucket thresholds on hash % 100
TRAIN_PCT, DEV_PCT = 76, 12          # remaining 12 -> test

# planned quotas (items) per split / source
QUOTAS = {
    "train": {"pickapic": 3200, "pickapic_raw": 1200, "coco": 1600, "localized_narratives": 1200,
              "partiprompts": 350, "vg_relationships": 250, "t2i_compbench_spatial": 100, "t2i_compbench": 100},
    "dev":   {"pickapic": 120, "pickapic_raw": 40, "coco": 90, "localized_narratives": 60,
              "partiprompts": 20, "vg_relationships": 20, "t2i_compbench_spatial": 50},
    "test":  {"pickapic": 200, "pickapic_raw": 60, "coco": 140, "localized_narratives": 70,
              "partiprompts": 40, "t2i_compbench_spatial": 90},
}
PAP_SCENE_RICH_FRAC_TRAIN = 0.6   # train filtered Pick-a-Pic: 60% scene-rich (>=1 spatial and >=2 objects)
RAW_POOL_SAMPLE = 60000           # random raw Pick-a-Pic prompts examined


def bucket(key: str) -> str:
    h = int(hashlib.sha1(f"{SEED}|{key}".encode()).hexdigest(), 16) % 100
    return "train" if h < TRAIN_PCT else "dev" if h < TRAIN_PCT + DEV_PCT else "test"


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def clean(t):
    return re.sub(r"\s+", " ", t).strip()


def nwords(t):
    return len(t.split())


def load_pool():
    pool = []  # dicts: source, text, group, meta
    # Pick-a-Pic filtered (100k scan + 10k sample, union)
    seen = set()
    for fn in ("pickapic_100k.jsonl", "pickapic.jsonl"):
        for r in read_jsonl(FILT + fn):
            t = clean(r["text"]); k = norm_key(t)
            if k in seen or not prefix_key(t) or is_nsfw(t):
                continue
            seen.add(k)
            pool.append(dict(source="pickapic", text=t, group="pp:" + prefix_key(t),
                             rich=bool(r.get("spatial")) and len(r.get("objects", [])) >= 2))
    pap_filtered_keys = set(seen)
    # Pick-a-Pic raw, unfiltered (random sample of the 2.8M mirror)
    import pyarrow.parquet as pq
    col = pq.read_table(RAW + "pickapic/data/train-00000-of-00001.parquet", columns=["prompt"]).column("prompt").to_pylist()
    rng = random.Random(SEED)
    idx = rng.sample(range(len(col)), RAW_POOL_SAMPLE)
    for i in idx:
        t = clean(col[i] or "")
        k = norm_key(t)
        if not t or k in seen or is_nsfw(t) or not prefix_key(t) or nwords(t) > 100 or len(t) > 800:
            continue
        seen.add(k)
        pool.append(dict(source="pickapic_raw", text=t, group="pp:" + prefix_key(t)))
    # COCO: val2017 image ids from the official annotation file
    z = zipfile.ZipFile(RAW + "coco/annotations_trainval2017.zip")
    val = json.load(z.open("annotations/captions_val2017.json"))["annotations"]
    val_ids = {int(a["image_id"]) for a in val}
    # train side: filtered COCO captions from train2017 images only
    for r in read_jsonl(FILT + "coco.jsonl"):
        iid = int(r["image_id"])
        if iid in val_ids:
            continue
        t = clean(r["text"])
        pool.append(dict(source="coco", text=t, group=f"img:{iid}", coco_split="train"))
    # dev/test side: raw val2017 captions, light cleaning only (COCO captions are ~96% plain)
    for a in val:
        t = clean(a["caption"])
        if 4 <= nwords(t) <= 30 and not is_nsfw(t):
            pool.append(dict(source="coco", text=t, group=f"img:{int(a['image_id'])}", coco_split="val"))
    # Localized Narratives (COCO val images, same group key family as COCO -> same split per image)
    for r in read_jsonl(FILT + "localized_narratives.jsonl"):
        t = clean(r["text"])
        if is_nsfw(t):
            continue
        pool.append(dict(source="localized_narratives", text=t, group=f"img:{int(r['image_id'])}"))
    # T2I-CompBench spatial / 3d_spatial (the test stratum) and other categories (train only)
    spatial_texts = set()
    for r in read_jsonl(FILT + "t2i_compbench_spatial.jsonl"):
        t = clean(r["text"]); spatial_texts.add(norm_key(t))
        pool.append(dict(source="t2i_compbench_spatial", text=t, group="txt:" + norm_key(t), category=r.get("category")))
    for r in read_jsonl(FILT + "t2i_compbench.jsonl"):
        t = clean(r["text"])
        if r.get("category") in ("spatial", "3d_spatial") or norm_key(t) in spatial_texts:
            continue
        pool.append(dict(source="t2i_compbench", text=t, group="txt:" + norm_key(t), category=r.get("category")))
    for src in ("partiprompts", "vg_relationships"):
        for r in read_jsonl(FILT + f"{src}.jsonl"):
            t = clean(r["text"])
            if not is_nsfw(t):
                pool.append(dict(source=src, text=t, group=f"txt:{norm_key(t)}"))
    return pool


def build():
    pool = load_pool()
    by = collections.defaultdict(list)       # (split, source) -> candidates
    for p in pool:
        sp = bucket(p["group"])
        if p["source"] == "coco":            # COCO: train images -> train, official val images -> dev/test only
            if (p["coco_split"] == "train") != (sp == "train"):
                continue
        by[(sp, p["source"])].append(p)

    chosen = {s: [] for s in QUOTAS}
    used_text = set()
    for split in ("test", "dev", "train"):   # test first so it gets first pick; later splits avoid its texts
        for source, n in QUOTAS[split].items():
            cands = by[(split, source)]
            rng = random.Random(f"{SEED}|{split}|{source}")
            cands = sorted(cands, key=lambda p: p["text"])
            rng.shuffle(cands)
            if split == "train" and source == "pickapic":      # scene-rich first (60%), then plain
                rich = [p for p in cands if p["rich"]]; rest = [p for p in cands if not p["rich"]]
                want_rich = int(n * PAP_SCENE_RICH_FRAC_TRAIN)
                order = rich[:want_rich * 3] + rest  # extra rich for group collisions
            else:
                order = cands
            groups, picked, nrich = set(), [], 0
            for p in order:
                k = norm_key(p["text"])
                if p["group"] in groups or k in used_text:
                    continue
                if split == "train" and source == "pickapic" and p["rich"] and nrich >= int(n * PAP_SCENE_RICH_FRAC_TRAIN):
                    continue
                groups.add(p["group"]); used_text.add(k); picked.append(p)
                nrich += bool(p.get("rich"))
                if len(picked) == n:
                    break
            if len(picked) < n:
                print(f"WARNING: {split}/{source}: only {len(picked)} of {n}", file=sys.stderr)
            chosen[split].extend(picked)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite frozen splits (do not use after labelling started)")
    a = ap.parse_args()
    if os.path.exists(OUT + "manifest.json") and not a.force:
        sys.exit("splits already frozen at " + OUT + " (use --force to rebuild)")
    chosen = build()
    os.makedirs(OUT, exist_ok=True)
    man = {"seed": SEED, "bucket_pct": {"train": TRAIN_PCT, "dev": DEV_PCT, "test": 100 - TRAIN_PCT - DEV_PCT},
           "quotas": QUOTAS, "files": {}}
    for split, items in chosen.items():
        rng = random.Random(f"{SEED}|shuffle|{split}")
        rng.shuffle(items)
        cnt = collections.Counter()
        path = OUT + f"{split}_inputs.jsonl"
        with open(path, "w") as f:
            for p in items:
                cnt[p["source"]] += 1
                rec = {"id": f"{split}-{p['source']}-{cnt[p['source']]:05d}", "split": split, "source": p["source"],
                       "text": p["text"], "group": p["group"]}
                for k in ("category", "rich"):
                    if k in p:
                        rec[k] = p[k]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        man["files"][split] = {"n": len(items), "by_source": dict(cnt),
                               "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()}
        print(split, len(items), dict(cnt))
    # leakage assertions
    groups = {s: {p["group"] for p in v} for s, v in chosen.items()}
    texts = {s: {norm_key(p["text"]) for p in v} for s, v in chosen.items()}
    for a_, b_ in (("train", "dev"), ("train", "test"), ("dev", "test")):
        assert not groups[a_] & groups[b_], f"group leak {a_}/{b_}"
        assert not texts[a_] & texts[b_], f"text leak {a_}/{b_}"
    json.dump(man, open(OUT + "manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
