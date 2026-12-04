"""Labeller sanity check (b): how often do labeller relations match HUMAN Visual Genome predicates?
 (1) vg_relationships phrase items ('<subj> <predicate> <obj>' taken from VG): labeller relation between the two nouns vs the human predicate class.
 (2) COCO / Localized-Narratives items whose image is also in Visual Genome (image_data.json coco_id): labeller relations between
     noun pairs that VG annotates for that image vs the human predicates for the same noun pair.
Predicate -> class mapping is keyword-based on the free-text VG predicate (approximate; unmappable predicates such as has/wearing/of are excluded)."""
import collections, json, os, re
import ijson
from validate import validate, head_noun
from eval_lib import lemma
import label
L = f"{label.DATA}labels/"
VGDIR = f"{label.DATA}vg/"
FAMILY = {"on": "contact", "above": "contact", "hang": "contact", "hold": "contact", "ride": "contact", "in": "in", "under": "under",
          "near": "prox", "next_to": "prox", "left_of": "prox", "right_of": "prox", "behind": "prox", "in_front_of": "prox"}
MAP = [(r"\bin front of\b", "in_front_of"), (r"\bbehind\b", "behind"), (r"\bleft of\b|\bto the left\b", "left_of"), (r"\bright of\b|\bto the right\b", "right_of"),
       (r"\bnext to\b|\bbeside\b|\badjacent\b|\bby\b", "next_to"), (r"\bnear\b|\bclose to\b|\baround\b|\bsurrounding\b", "near"),
       (r"\babove\b|\bover\b", "above"), (r"\bunder\b|\bbelow\b|\bbeneath\b|\bunderneath\b", "under"),
       (r"\bhanging\b|\bhang\b|\bhung\b", "hang"), (r"\briding\b|\brides\b|\bride\b", "ride"),
       (r"\bholding\b|\bholds\b|\bhold\b|\bcarrying\b|\bcarries\b", "hold"),
       (r"\bon\b|\bon top of\b|\bsitting on\b|\bstanding on\b|\blying on\b|\bparked on\b|\bresting on\b|\bcovering\b", "on"),
       (r"\bin\b|\binside\b|\bwithin\b|\binto\b", "in")]


def pred_class(p):
    p = p.lower().strip()
    for rx, c in MAP:
        if re.search(rx, p):
            return c
    return None


def same(a, b, level):
    if level == "exact":
        return a == b or {a, b} == {"near", "next_to"}
    return FAMILY[a] == FAMILY[b]


INV = {"left_of": "right_of", "right_of": "left_of", "behind": "in_front_of", "in_front_of": "behind", "above": "under", "under": "above"}


def head(name):
    ws = re.findall(r"[a-z\-]+", name.lower())
    return lemma(head_noun(ws)) if ws else ""


def load_rows():
    rows = []
    for sp in ("test", "dev", "train"):
        p = f"{L}{sp}.jsonl"
        if os.path.exists(p):
            rows += [dict(json.loads(l), split=sp) for l in open(p)]
    return rows


def labeller_rels(out):
    r = validate(out)
    if r.parsed is None or r.parsed["none"]:
        return []
    h = {o["id"]: lemma(head_noun(o["words"])) for o in r.parsed["objs"]}
    h.update({l["role"]: lemma(l["words"][-1]) for l in r.parsed["layers"] if l["role"] not in h})   # layer-role targets -> layer head word
    return [(h[x["a"]], x["rel"], h[x["b"]]) for x in r.parsed["rels"] if x["a"] in h and x["b"] in h]


def layer_heads(out):
    r = validate(out)
    return set() if r.parsed is None or r.parsed["none"] else {lemma(l["words"][-1]) for l in r.parsed["layers"]}


def part1(rows):
    pred_of = {}
    for l in open(f"{label.ROOT}/data/caption_corpora/filtered/vg_relationships.jsonl"):
        d = json.loads(l); pred_of[d["text"]] = d["pred"]
    res = collections.Counter(); per_pred = collections.defaultdict(collections.Counter); examples = []
    for r in rows:
        if r["source"] != "vg_relationships": continue
        pr = pred_of.get(r["input"])
        if pr is None or pr not in r["input"]: res["no_pred"] += 1; continue
        res["n"] += 1
        cls = pred_class(pr)
        if cls is None: res["unmapped_pred"] += 1; continue
        res["mapped"] += 1
        s, _, o = r["input"].partition(f" {pr} ")
        hs, ho = head(s), head(o)
        rels = [x for x in labeller_rels(r["output"])]
        pair = [x for x in rels if (x[0], x[2]) == (hs, ho) or (x[0], x[2]) == (ho, hs)]
        if not pair:
            lh = layer_heads(r["output"]); objs_ = {lemma(head_noun(o["words"])) for o in (validate(r["output"]).parsed or {"objs": []})["objs"]}
            kind = "no_rel_other"
            if (hs in lh or ho in lh) and not ({hs, ho} <= objs_ | lh and (hs in objs_ and ho in objs_)): kind = "no_rel_one_side_is_layer_only"
            elif not (hs in objs_ | lh and ho in objs_ | lh): kind = "no_rel_noun_not_in_output"
            res[kind] += 1
            res["no_rel_between_pair"] += 1; per_pred[cls]["missing"] += 1; per_pred[cls]["n"] += 1; continue
        ok_e = ok_c = False
        for a, rl, b in pair:
            rel = rl if (a, b) == (hs, ho) else INV.get(rl, rl)  # inverse direction: map to subject-first view (only meaningful for invertible rels)
            if (a, b) == (ho, hs) and rl not in INV and rl not in ("near", "next_to"):
                continue   # e.g. 'on' stated the other way round is a direction disagreement
            ok_e |= same(rel, cls, "exact"); ok_c |= same(rel, cls, "family")
        res["match_exact"] += ok_e; res["match_family"] += ok_c
        per_pred[cls]["n"] += 1; per_pred[cls]["exact"] += ok_e
        if not ok_c and len(examples) < 12: examples.append((r["input"], pr, cls, pair))
    return res, per_pred, examples


def part2(rows):
    img = json.load(open(f"{VGDIR}image_data.json"))
    c2v = {d["coco_id"]: d["image_id"] for d in img if d["coco_id"]}
    tgt = {}
    for r in rows:
        if r["source"] in ("coco", "localized_narratives"):
            v = c2v.get(int(r["group"].split(":")[1]))
            if v: tgt.setdefault(v, []).append(r)
    trip = collections.defaultdict(list)
    cache = f"{VGDIR}triples_cache.json"
    need = set(tgt)
    if os.path.exists(cache):
        c = json.load(open(cache))
        if need <= set(map(int, c)):
            trip = {int(k): v for k, v in c.items()}
    if not trip:
        with open(f"{VGDIR}relationships.json", "wb") as _:
            pass
        import zipfile
        z = zipfile.ZipFile(f"{label.ROOT}/data/caption_corpora/raw/visual_genome/relationships.json.zip")
        with z.open("relationships.json") as f:
            for im in ijson.items(f, "item", use_float=True):
                if im["image_id"] in need:
                    trip[im["image_id"]] = [(x["subject"].get("name") or (x["subject"].get("names") or [""])[0], x["predicate"],
                                             x["object"].get("name") or (x["object"].get("names") or [""])[0]) for x in im["relationships"]]
        json.dump({str(k): v for k, v in trip.items()}, open(cache, "w"))
    res = collections.Counter(); per_split = collections.defaultdict(collections.Counter)
    for v, rs in tgt.items():
        vt = collections.defaultdict(set)   # (subj head, obj head) -> classes
        for s, p, o in trip.get(v, []):
            c = pred_class(p)
            if c: vt[(head(s), head(o))].add(c)
        for r in rs:
            sp = per_split[r["split"]]; sp["items"] += 1
            for a, rl, b in labeller_rels(r["output"]):
                res["labeller_rels"] += 1; sp["labeller_rels"] += 1
                cands = [(c, False) for c in vt.get((a, b), ())] + [(INV.get(c, c) if c in INV else None, True) for c in vt.get((b, a), ())]
                cands = [(c, inv) for c, inv in cands if c]
                # for an inverse-direction VG triple, only invertible relations are comparable
                cands = [(c, inv) for c, inv in cands if not inv or True]
                if not cands: continue
                res["covered"] += 1; sp["covered"] += 1
                e = any(same(rl, c, "exact") for c, _ in cands); f = any(same(rl, c, "family") for c, _ in cands)
                res["match_exact"] += e; res["match_family"] += f; sp["match_exact"] += e; sp["match_family"] += f
            # VG-side recall: VG classed triples between noun pairs both present among labeller objs
            p_ = validate(r["output"]).parsed
            if p_ and not p_["none"]:
                heads = {lemma(head_noun(o["words"])) for o in p_["objs"]}
                lr = {(a, b): rl for a, rl, b in labeller_rels(r["output"])}
                for (hs, ho), cs in vt.items():
                    if hs in heads and ho in heads and hs != ho:
                        res["vg_pairs_in_objs"] += 1
                        if (hs, ho) in lr or (ho, hs) in lr: res["vg_pairs_with_labeller_rel"] += 1
    return res, per_split, len(tgt), sum(len(v) for v in tgt.values())


if __name__ == "__main__":
    rows = load_rows()
    r1, per_pred, ex = part1(rows)
    print("PART 1 vg_relationships phrases:", dict(r1))
    print({k: dict(v) for k, v in per_pred.items()})
    for e in ex: print("  mismatch:", e)
    r2, ps, nimg, nitems = part2(rows)
    print("PART 2 COCO/LN items in VG:", nimg, "images", nitems, "items", dict(r2))
    print({k: dict(v) for k, v in ps.items()})
    json.dump({"part1": dict(r1), "part1_per_class": {k: dict(v) for k, v in per_pred.items()}, "part1_mismatch_examples": ex,
               "part2": dict(r2), "part2_per_split": {k: dict(v) for k, v in ps.items()}, "part2_images": nimg, "part2_items": nitems},
              open(f"{L}sanity_vg.json", "w"), indent=1)
