"""Pilot report for the v4 labeller: distributions, agreement with v3 labels (dev items), probe check.  Usage: python pilot_report_v4.py [tag]"""
import collections, json, re, sys
from validate import validate, canonical_direction

import os; ROOT = os.environ.get("SCENE_PROJECT", "..").rstrip("/") + "/"
L4 = f"{ROOT}data/scene_graph/labels_v4/"
tag = sys.argv[1] if len(sys.argv) > 1 else "pilot"
dev4 = [json.loads(l) for l in open(f"{L4}{tag}_dev150.jsonl")]
dev4d = [json.loads(l) for l in open(f"{L4}{tag}_dev150_dropped.jsonl")]
pr4 = [json.loads(l) for l in open(f"{L4}{tag}_probe.jsonl")]
pr4d = [json.loads(l) for l in open(f"{L4}{tag}_probe_dropped.jsonl")]
v3 = {}
for l in open(f"{ROOT}data/scene_graph/labels_v3/dev.jsonl"):
    r = json.loads(l); v3[r["id"]] = r


def parsed4(t):
    return validate(t, version=4).parsed


def parsed3(t):
    return validate(t).parsed


def stats(rows, name):
    n = len(rows)
    anim, shape = collections.Counter(), collections.Counter()
    far = faces = onfar = none = nrel = nobj = 0
    for r in rows:
        p = parsed4(r["output"])
        if p["none"]:
            none += 1
            continue
        far += any(l["role"] == "far" for l in p["layers"])
        for l in p["layers"]:
            if l["role"] == "far":
                shape[l["shape"]] += 1
        for o in p["objs"]:
            anim[o["anim"]] += 1
        nobj += len(p["objs"])
        nrel += len(p["rels"])
        faces += sum(r_["rel"] == "faces" for r_ in p["rels"])
        onfar += sum(r_["b"] == "far" for r_ in p["rels"])
    d = n - none
    print(f"[{name}] n={n} none={none} ({none/n:.1%}) far-rate={far}/{n} ({far/n:.1%}) faces={faces} on-far-rels={onfar} objs/item={nobj/max(1,d):.2f} rels/item={nrel/max(1,d):.2f}")
    print("   anim", dict(anim.most_common()), "| shape", dict(shape.most_common()))


stats(dev4, "v4 dev150")
stats(pr4, "v4 probes")
# ---------------------------------------------------------------- v3 comparison on dev
rows = [(r, v3[r["id"]]) for r in dev4 if r["id"] in v3]
print(f"\nv3 comparison on {len(rows)} dev items (v4 valid {len(dev4)}/{len(dev4)+len(dev4d)})")
n3r = n4r = n3o = n4o = 0
for r, g in rows:
    p3, p4 = parsed3(g["output"]), parsed4(r["output"])
    n3r += 0 if p3["none"] else len(p3["rels"]); n4r += 0 if p4["none"] else len(p4["rels"])
    n3o += 0 if p3["none"] else len(p3["objs"]); n4o += 0 if p4["none"] else len(p4["objs"])
print(f"  rels total v3 {n3r} vs v4 {n4r};  objs total v3 {n3o} vs v4 {n4o};  none v3 {sum(parsed3(g['output'])['none'] for _,g in rows)} v4 {sum(parsed4(r['output'])['none'] for r,_ in rows)}")

try:
    sys.path.insert(0, ".")
    from eval_lib import lemma  # noqa
except Exception:
    lemma = None
import nltk
nltk.data.path.insert(0, f"{ROOT}experiments/caption_analysis/nltk_data")
from nltk.corpus import wordnet as wn


def lem(w):
    return wn.morphy(w) or w


def head(words):
    ws = [w for w in words if w not in ("front-view", "side-view", "top-down", "three-quarter-view")]
    for i, w in enumerate(ws):
        if i > 0 and w in ("with", "in", "on", "of", "and", "wearing", "holding", "at", "by", "from", "for"):
            return lem(ws[i - 1])
    return lem(ws[-1]) if ws else ""


def f1(tp, fp, fn):
    return 2 * tp / max(1, 2 * tp + fp + fn)


def norm_rel(a, r, b):
    """direction-normalised relation tuple (v3 right_of / in_front_of rewritten)"""
    if r == "right_of":
        return (b, "left_of", a)
    if r == "in_front_of":
        return (b, "behind", a)
    return (a, r, b)


O = [0, 0, 0]; R = [0, 0, 0]; Ly = [0, 0, 0]; S = [0, 0, 0]
for r, g in rows:
    p3, p4 = parsed3(g["output"]), parsed4(r["output"])
    if p3["none"] and p4["none"]:
        continue
    o3 = collections.Counter(head(o["words"]) for o in p3["objs"]); o4 = collections.Counter(head(o["words"]) for o in p4["objs"])
    tp = sum((o3 & o4).values()); O[0] += tp; O[1] += sum(o4.values()) - tp; O[2] += sum(o3.values()) - tp
    id3 = {o["id"]: head(o["words"]) for o in p3["objs"]}; id4 = {o["id"]: head(o["words"]) for o in p4["objs"]}
    layers = {"sky", "far", "water", "ground", "wall", "floor"}

    def tup(rels, ids):
        s = set()
        for x in rels:
            a, rr, b = norm_rel(x["a"], x["rel"], x["b"])
            s.add((ids.get(a, a), rr, ids.get(b, b)))
        return s
    # compare on heads; layer targets compared as roles; 'faces' and 'on far' excluded (new in v4)
    t3 = tup(p3["rels"], id3); t4 = {t for t in tup(p4["rels"], id4) if t[1] != "faces" and t[2] != "far"}
    tp = len(t3 & t4); R[0] += tp; R[1] += len(t4) - tp; R[2] += len(t3) - tp
    l3 = {(l["role"], tuple(lem(w) for w in l["words"])) for l in p3["layers"] if l["role"] != "far"}
    l4 = {(l["role"], tuple(lem(w) for w in l["words"])) for l in p4["layers"] if l["role"] != "far"}
    r3 = {l["role"] for l in p3["layers"] if l["role"] != "far"}; r4 = {l["role"] for l in p4["layers"] if l["role"] != "far"}
    tp = len(r3 & r4); Ly[0] += tp; Ly[1] += len(r4) - tp; Ly[2] += len(r3) - tp
    tp = len(l3 & l4); S[0] += tp; S[1] += len(l4) - tp; S[2] += len(l3) - tp
sz = [0, 0]
for r, g in rows:
    p3, p4 = parsed3(g["output"]), parsed4(r["output"])
    if p3["none"] or p4["none"]:
        continue
    m3 = {head(o["words"]): o["size"] for o in p3["objs"]}
    for o in p4["objs"]:
        h = head(o["words"])
        if h in m3:
            sz[1] += 1; sz[0] += m3[h] == o["size"]
print(f"  obj F1 (head-noun multiset) {f1(*O):.3f}  rel F1 (direction-normalised, excl. faces/on-far) {f1(*R):.3f}  layer-role F1 (excl. far) {f1(*Ly):.3f}  layer role+words F1 {f1(*S):.3f}  size agreement {sz[0]}/{sz[1]}")
print(f"  v3-far in {sum(any(l['role']=='far' for l in parsed3(g['output'])['layers']) for _,g in rows)}/{len(rows)} items, v4-far in {sum(any(l['role']=='far' for l in parsed4(r['output'])['layers']) for r,_ in rows)}/{len(rows)}")

# ---------------------------------------------------------------- probe check
print("\nprobe check (far layer present / expected shape)")
EXP = {"dune": "rolling", "hill": "rolling", "mountain": "jagged", "skyline": "blocky", "treeline": "spiky", "forest": "spiky"}
agg = collections.defaultdict(lambda: [0, 0, 0])
bad = []
allp = pr4 + pr4d
for r in pr4:
    for b in r.get("backdrop", []):
        if b not in EXP:
            continue
        p = parsed4(r["output"])
        far = [l for l in p["layers"] if l["role"] == "far"]
        agg[b][0] += 1
        agg[b][1] += bool(far)
        agg[b][2] += bool(far) and far[0]["shape"] == EXP[b]
        if not far or far[0]["shape"] != EXP[b]:
            bad.append((b, r["input"][:90], far and f"{' '.join(far[0]['words'])} ~{far[0]['shape']}"))
for b, (n, f, s) in sorted(agg.items()):
    print(f"  {b:9s} n={n} far={f} expected-shape({EXP[b]})={s}")
print(" non-matches:")
for x in bad: print("  ", x)
print(f" probe dropped: {len(pr4d)}; dev dropped: {len(dev4d)}")
