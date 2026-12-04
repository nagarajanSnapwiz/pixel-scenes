"""Mine targeted extra TRAIN prompts for the v4 relabel (gaps: distant backdrops, motion/light verbs, multi-relation scenes, undrawable requests).

Selection is by GENERIC regex/keyword buckets over real human prompts (selection only; the labeller decides the labels).
Pools: filtered Pick-a-Pic (100k + 10k), DiffusionDB (filtered), COCO train-image captions, Localized Narratives, PartiPrompts, T2I-CompBench
(non-spatial), plus the FULL raw Pick-a-Pic (2.8M) and raw DiffusionDB (2M) prompt columns.

Leakage control (same scheme as splits.py): a candidate is only eligible if hash-bucket(group) == "train", its normalised text is not in
train/dev/test/horizon_probe, and its group is not a group already used by train/dev/test/probe.  One item per group.

Output: data/scene_graph/splits_v4/train_extra.jsonl  (+ train_extra_manifest.json).   Run:  nice -n 15 python mine_extra.py
"""
import collections, json, os, random, re, sys, zipfile

import splits as S
from splits import bucket, clean, nwords, read_jsonl, FILT, RAW, ROOT
from common import norm_key, prefix_key, is_nsfw      # splits.py put experiments/caption_analysis on sys.path

OUTDIR = f"{ROOT}/data/scene_graph/splits_v4/"
SEED = 20261126
TARGET = {"d_undrawable": 250, "e_faces": 150, "a_backdrop": 400, "b_motion_light": 400, "c_multirel": 400}
# share of each bucket by source family (re-normalised if a family runs short)
SHARE = {
    "a_backdrop":     {"pickapic": .40, "coco": .12, "localized_narratives": .25, "partiprompts": .03, "t2i_compbench": .02, "diffusiondb": .18},
    "b_motion_light": {"pickapic": .40, "coco": .20, "localized_narratives": .15, "partiprompts": .05, "t2i_compbench": .05, "diffusiondb": .15},
    "c_multirel":     {"pickapic": .40, "coco": .15, "localized_narratives": .15, "partiprompts": .05, "t2i_compbench": .10, "diffusiondb": .15},
    "d_undrawable":   {"pickapic": .55, "diffusiondb": .45},
    "e_faces":        {"pickapic": .30, "coco": .20, "localized_narratives": .15, "partiprompts": .05, "t2i_compbench": .10, "diffusiondb": .20},
}

# ---------------------------------------------------------------------------------------------------- buckets (generic keyword classes)
BACKDROP = re.compile(
    r"\b(dunes?|skylines?|cityscapes?|hills?|hillsides?|mountains?|mountain ranges?|peaks?|treelines?|horizon|"
    r"in the distance|distant|far away|faraway|far off|on the horizon|desert|canyon|savann?ah|prairie|archipelago)\b", re.I)
# "in the background" only counts as a distant backdrop when natural / urban terrain is named right before it
BG_TERRAIN = re.compile(r"\b(mountains?|hills?|city|skyline|forest|woods|trees|buildings|town|village|castle|ocean|sea|shore|coast|cliffs?|volcano|lake|desert|dunes?|skyscrapers)\b[^.;]{0,40}\b(in|at|on) the (background|distance|horizon)\b", re.I)
MOTION_LIGHT = re.compile(
    r"\b(walk\w*|run|runs|running|ran|fly|flies|flying|swim\w*|flicker\w*|glow\w*|sway\w*|burn\w*|gallop\w*|march\w*|scuttl\w*|"
    r"pacing|patrol\w*|wander\w*|hover\w*|float\w*|sailing|drifting|campfires?|torch(es)?|candles?|lanterns?|bonfires?|fires?|flames?)\b", re.I)
SPATIAL_STRONG = re.compile(
    r"\b(next to|beside|behind|in front of|under|underneath|beneath|above|below|near|left of|right of|to the (left|right) of|"
    r"on the (left|right)|between|on top of|inside|holding|riding|hanging|facing|looking at|leaning|sitting on|standing on|"
    r"across from|opposite|alongside|around|over a|over the)\b", re.I)
SPATIAL_WEAK = re.compile(r"\b(on|in|at|by|from|with|under|over|near)\s+(a|an|the|his|her|its|their|top)\b", re.I)
UNDRAWABLE = re.compile(
    r"\b(logos?|icons?|typograph\w*|lettering|calligraphy|fonts?|wordmarks?|monograms?|emblems?|app (screen|design|icon)|ui design|ux|user interface|"
    r"dashboards?|landing pages?|web ?sites?|wireframes?|mock-?ups?|infographics?|flyers?|brochures?|business cards?|letterheads?|"
    r"text that says|the text|the words?|quote|slogan|"
    r"abstract|concept of|the concept|emotions?|feelings?|seamless pattern|patterns?|textures?|gradients?|wallpaper|"
    r"minimalist design|branding|stickers? sheet|sticker pack|banner design|album cover|book cover|poster design|resume|template|diagram|chart|graph)\b", re.I)
FACES = re.compile(r"\b(facing|faces each other|face to face|looking at|looks at|staring at|stares at|gazing at|talking to|talks to|speaking to|"
                   r"fighting|fights|confronting|confronts|chasing|chases|watching|arguing with|squaring off)\b", re.I)
STYLE = re.compile(r"\b(artstation|4k|8k|octane|unreal engine|highly detailed|trending|concept art|digital painting|cinematic|hyperrealistic|"
                   r"photorealistic|intricate|sharp focus|volumetric|render|by greg|ultra detailed|smooth|illustration)\b", re.I)
# a bucket prompt should read like a scene description, not a style stack: tolerate a little style text
MAX_STYLE = 2
FUNC = re.compile(r"\b(the|a|an|of|in|on|with|and|at|is|are)\b", re.I)


def ok_text(t, bucket_name):
    n = nwords(t)
    if n < 4 and bucket_name != "d_undrawable" or n > 60 or len(t) > 450 or is_nsfw(t):
        return False
    if sum(c.isascii() for c in t) / max(1, len(t)) < 0.98:
        return False
    if bucket_name != "d_undrawable" and (len(STYLE.findall(t)) > MAX_STYLE or t.count(",") > 6):
        return False
    return True


def classify(t):
    """-> list of bucket names this prompt qualifies for."""
    out = []
    if UNDRAWABLE.search(t) and nwords(t) <= 18:
        out.append("d_undrawable")
    if FACES.search(t) and nwords(t) >= 5:
        out.append("e_faces")
    if BACKDROP.search(t) or BG_TERRAIN.search(t):
        out.append("a_backdrop")
    if MOTION_LIGHT.search(t):
        out.append("b_motion_light")
    strong = SPATIAL_STRONG.findall(t)
    weak = SPATIAL_WEAK.findall(t)
    if strong and len(strong) + len(weak) >= 2 and nwords(t) >= 8:
        out.append("c_multirel")
    return out


# ---------------------------------------------------------------------------------------------------- pools
def load_candidates():
    """yield dicts(source family, text, group, src_detail)"""
    z = zipfile.ZipFile(RAW + "coco/annotations_trainval2017.zip")
    val_ids = {int(a["image_id"]) for a in json.load(z.open("annotations/captions_val2017.json"))["annotations"]}
    for fn in ("pickapic_100k.jsonl", "pickapic.jsonl"):
        for r in read_jsonl(FILT + fn):
            t = clean(r["text"]); yield dict(src="pickapic", text=t, group="pp:" + prefix_key(t), detail="pickapic_filtered")
    for r in read_jsonl(FILT + "diffusiondb.jsonl"):
        t = clean(r["text"]); yield dict(src="diffusiondb", text=t, group="pp:" + prefix_key(t), detail="diffusiondb_filtered")
    for r in read_jsonl(FILT + "coco.jsonl"):
        if int(r["image_id"]) in val_ids:
            continue
        yield dict(src="coco", text=clean(r["text"]), group=f"img:{int(r['image_id'])}", detail="coco")
    for r in read_jsonl(FILT + "localized_narratives.jsonl"):
        yield dict(src="localized_narratives", text=clean(r["text"]), group=f"img:{int(r['image_id'])}", detail="localized_narratives")
    for r in read_jsonl(FILT + "partiprompts.jsonl"):
        t = clean(r["text"]); yield dict(src="partiprompts", text=t, group="txt:" + norm_key(t), detail="partiprompts")
    spatial = {norm_key(clean(r["text"])) for r in read_jsonl(FILT + "t2i_compbench_spatial.jsonl")}
    for r in read_jsonl(FILT + "t2i_compbench.jsonl"):
        t = clean(r["text"])
        if r.get("category") in ("spatial", "3d_spatial") or norm_key(t) in spatial:
            continue
        yield dict(src="t2i_compbench", text=t, group="txt:" + norm_key(t), detail="t2i_compbench")
    import pyarrow.parquet as pq
    col = pq.read_table(RAW + "pickapic/data/train-00000-of-00001.parquet", columns=["prompt"]).column("prompt").to_pylist()
    for t in col:
        if t:
            t = clean(t)
            yield dict(src="pickapic", text=t, group="pp:" + prefix_key(t), detail="pickapic_raw")
    del col
    tb = pq.read_table(RAW + "diffusiondb/metadata.parquet", columns=["prompt", "prompt_nsfw", "image_nsfw"])
    pr, pn, im = tb.column("prompt").to_pylist(), tb.column("prompt_nsfw").to_pylist(), tb.column("image_nsfw").to_pylist()
    for t, a, b in zip(pr, pn, im):
        if t and not (a and a > 0.2) and not (b and b > 0.2):
            t = clean(t)
            yield dict(src="diffusiondb", text=t, group="pp:" + prefix_key(t), detail="diffusiondb_raw")


def main():
    rd = lambda p: read_jsonl(p)
    train = rd(f"{ROOT}/data/scene_graph/splits/train_inputs.jsonl")
    dev = rd(f"{ROOT}/data/scene_graph/splits/dev_inputs.jsonl")
    test = rd(f"{ROOT}/data/scene_graph/splits/test_inputs.jsonl")
    probe = rd(f"{OUTDIR}horizon_probe.jsonl")
    blocked_text = {norm_key(r["text"]) for r in train + dev + test + probe}
    blocked_group = {r["group"] for r in train + dev + test if "group" in r}
    train_text = {norm_key(r["text"]) for r in train}
    print("blocked texts", len(blocked_text), "groups", len(blocked_group), flush=True)

    pools = {b: collections.defaultdict(list) for b in TARGET}     # bucket -> family -> [cand]
    seen, n_in, n_elig = set(), 0, 0
    for c in load_candidates():
        n_in += 1
        t = c["text"]
        if not t or len(t) > 600:
            continue
        cls = classify(t)
        if not cls:
            continue
        k = norm_key(t)
        if k in seen or k in blocked_text:
            continue
        g = c["group"]
        if g in blocked_group or not prefix_key(t) and c["src"] in ("pickapic", "diffusiondb") or bucket(g) != "train":
            continue
        seen.add(k)
        c["key"] = k
        for b in cls:
            if ok_text(t, b):
                pools[b][c["src"]].append(c)
                n_elig += 1
    print("scanned", n_in, "eligible (bucket, item) pairs", n_elig, flush=True)
    for b in TARGET:
        print(b, {f: len(v) for f, v in pools[b].items()}, flush=True)

    chosen, used_key, used_group = [], set(), set()
    for b in ("d_undrawable", "e_faces", "a_backdrop", "b_motion_light", "c_multirel"):   # rarest class first; an item is used once
        rng = random.Random(f"{SEED}|{b}")
        fam = {f: sorted(v, key=lambda c: c["key"]) for f, v in pools[b].items()}
        for v in fam.values():
            rng.shuffle(v)
        share = {f: s for f, s in SHARE[b].items() if f in fam}
        quota = {f: int(round(TARGET[b] * s / sum(share.values()))) for f, s in share.items()}
        got = collections.Counter()
        picked = []
        idx = {f: 0 for f in fam}

        def take(f, n):
            n_got = 0
            while n_got < n and idx[f] < len(fam[f]):
                c = fam[f][idx[f]]; idx[f] += 1
                if c["key"] in used_key or c["group"] in used_group:
                    continue
                used_key.add(c["key"]); used_group.add(c["group"])
                picked.append({**c, "bucket": b}); got[f] += 1; n_got += 1
            return n_got
        for f, q in quota.items():
            take(f, q)
        short = TARGET[b] - len(picked)
        order = sorted(fam, key=lambda f: -(len(fam[f]) - idx[f]))
        while short > 0 and any(idx[f] < len(fam[f]) for f in fam):          # redistribute the shortfall
            for f in order:
                if short <= 0:
                    break
                short -= take(f, 1)
        print(b, "picked", len(picked), dict(got), "quota", quota, flush=True)
        chosen += picked

    random.Random(SEED).shuffle(chosen)
    os.makedirs(OUTDIR, exist_ok=True)
    cnt = collections.Counter()
    with open(OUTDIR + "train_extra.jsonl", "w") as f:
        for c in chosen:
            cnt[c["src"]] += 1
            f.write(json.dumps({"id": f"train-extra-{c['src']}-{cnt[c['src']]:05d}", "split": "train", "source": c["src"], "text": c["text"],
                                "group": c["group"], "bucket": c["bucket"], "origin": c["detail"]}, ensure_ascii=False) + "\n")
    man = {"seed": SEED, "n": len(chosen), "target": TARGET, "by_bucket": dict(collections.Counter(c["bucket"] for c in chosen)),
           "by_source": dict(cnt), "by_origin": dict(collections.Counter(c["detail"] for c in chosen)),
           "train_source_mix": dict(collections.Counter(r["source"] for r in train))}
    json.dump(man, open(OUTDIR + "train_extra_manifest.json", "w"), indent=1)
    print(json.dumps(man, indent=1))
    # leakage assertions
    ex_groups = {c["group"] for c in chosen}
    ex_keys = {norm_key(c["text"]) for c in chosen}
    assert not ex_keys & blocked_text and not ex_groups & blocked_group and all(bucket(g) == "train" for g in ex_groups)
    assert len(ex_keys) == len(chosen)
    print("leakage assertions passed (no overlap with train/dev/test/probe texts or groups)")


if __name__ == "__main__":
    main()
