"""Metrics for SPEC v4 scene-graph predictions vs gold.  New file; eval_lib.py (v3) is untouched and its matching / PRF helpers are reused.

Same protocol as eval_lib.evaluate (Hungarian head-noun-lemma matching, structural parse failures = empty prediction, vocab / lint / legacy-relation
errors scored leniently but not `valid`), with the v4 validator, legacy relations (right_of / in_front_of) canonicalised by swapping before scoring,
and these extra keys (all over items whose gold is not `none`):
    anim_acc                accuracy of ~anim over matched objs
    anim_none_P / _R        precision / recall of predicted `~none` over matched objs (the dominant, default class)
    anim_cls                {anim: {"P","R","n_gold"}} per class over matched objs
    far_P / far_R / far_F1  presence of a `layer far` (per item; gold has far vs prediction has far)
    far_shape_acc           ~shape accuracy when both gold and prediction have `layer far` (n in far_shape_n)
    faces_P / faces_R       `faces` relations (obj->obj), counted over ALL gold / predicted faces rels (unmatched endpoints are misses)
    onfar_P / onfar_R       `obj on far` relations, same counting
    n_faces_gold, n_onfar_gold
Landscape-only scenes (0 objs, >= 1 layer; SPEC v4) are scored like any other: obj / cap P/R/F1 are 1 when gold and prediction both have no objs
(micro-averaged counts; a set made only of such items gives 1.0); `landscape_n` / `landscape_ok` = gold landscape-only items / those predicted landscape-only too.
plus every v3 key (valid, obj_F1, cap_F1, rel_F1, rel_inv_F1, size_acc, layer_F1, count_acc, none_P/none_R (whole-output `none`), ...).
Also: horizon_report(rows) for the horizon-probe set.
"""
import collections
import numpy as np
from eval_lib import match_objs, prf as _prf, score_item, fmt_table as _fmt
from validate import SIZES, LINT_CODES, load_vocab
from validate_v4 import validate, canon_rel, SOFT, ANIMS, SHAPES, FAR_ROLE, LAYER_RELATIONS


def prf(tp, fp, fn, empty_is_perfect=False):
    """eval_lib.prf; with empty_is_perfect a metric with nothing to find and nothing predicted (tp = fp = fn = 0) is (1, 1, 1)"""
    if empty_is_perfect and tp + fp + fn == 0:
        return 1.0, 1.0, 1.0
    return _prf(tp, fp, fn)


def canonical(parsed):
    """legacy relations -> swapped v4 relations (rels that cannot be swapped, e.g. with a layer target, are dropped)"""
    if parsed is None:
        return None
    ids = {o["id"] for o in parsed["objs"]}
    rels = []
    for r in parsed["rels"]:
        a, rel, b = canon_rel(r["a"], r["rel"], r["b"])
        if a not in ids:
            continue
        rels.append({"a": a, "rel": rel, "b": b})
    return {**parsed, "rels": rels}


def lenient(text):
    """-> (canonical parsed or None, valid_strict, structural_ok, Result)"""
    r = validate(text or "")
    structural = r.parsed is not None and not any(e["code"] not in SOFT for e in r.errors)
    return (canonical(r.parsed) if structural else None), r.ok, structural, r


def _far(p):
    return next((l for l in p["layers"] if l["role"] == FAR_ROLE), None)


def _special_rels(gold, pred, m, acc):
    """faces / `on far` counted over ALL gold and predicted relations of that kind; endpoints are compared in gold-index space (unmatched = never a hit)"""
    p2g = {pj: gi for gi, pj in m}
    gid = {o["id"]: i for i, o in enumerate(gold["objs"])}; pid = {o["id"]: i for i, o in enumerate(pred["objs"])}

    def keys(rels, ids, to_gold, kind, tag):
        out = set()
        for n, r in enumerate(rels):
            if kind == "faces":
                if r["rel"] != "faces": continue
                ends = (ids.get(r["a"]), ids.get(r["b"]))
            else:
                if not (r["rel"] == "on" and r["b"] == FAR_ROLE and r["b"] not in ids): continue
                ends = (ids.get(r["a"]),)
            mapped = tuple(to_gold(e) for e in ends)
            out.add(mapped if None not in mapped else (tag, n))
        return out
    for kind in ("faces", "onfar"):
        G = keys(gold["rels"], gid, lambda e: e, kind, "ug")
        P = keys(pred["rels"], pid, lambda e: p2g.get(e), kind, "up")
        hit = len(G & P)
        acc[f"{kind}_tp"] += hit; acc[f"{kind}_fn"] += len(G) - hit; acc[f"{kind}_fp"] += len(P) - hit
        acc[f"n_{kind}_gold"] += len(G)


def score_item_v4(gold, pred, acc):
    if pred is None or pred["none"]:
        pred = {"objs": [], "layers": [], "rels": [], "none": True, "setting": None, "time": "day", "weather": "clear"}
    score_item(gold, pred, acc)                     # all v3 metrics
    g, p = gold["objs"], pred["objs"]
    m = match_objs(g, p)
    for i, j in m:
        ga, pa = g[i].get("anim"), p[j].get("anim")
        acc["anim_n"] += 1; acc["anim_ok"] += ga == pa
        acc[f"anim_g_{ga}"] += 1; acc[f"anim_p_{pa}"] += 1; acc[f"anim_tp_{ga}"] += ga == pa
    gf, pf = _far(gold), _far(pred)
    acc["far_tp"] += gf is not None and pf is not None; acc["far_fn"] += gf is not None and pf is None; acc["far_fp"] += gf is None and pf is not None
    if gf is not None and pf is not None:
        acc["fshape_n"] += 1; acc["fshape_ok"] += gf.get("shape") == pf.get("shape")
    _special_rels(gold, pred, m, acc)


def evaluate(rows):
    """rows: [{source, gold, pred}] texts (v4 format). Returns {source|'ALL': metrics}."""
    vocab = load_vocab()
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["source"]].append(r); groups["ALL"].append(r)
    out = {}
    for src, rs in groups.items():
        acc = collections.Counter()
        for r in rs:
            gp = validate(r["gold"]).parsed
            pp, strict_ok, struct_ok, res = lenient(r["pred"])
            acc["n"] += 1; acc["valid"] += strict_ok; acc["parse_ok"] += struct_ok
            acc["oov_fail"] += (struct_ok and not strict_ok and any(e["code"] == "oov" for e in res.errors))
            acc["lint_fail"] += (struct_ok and not strict_ok and any(e["code"] in LINT_CODES for e in res.errors))
            acc["v4_fail"] += (struct_ok and not strict_ok and any(e["code"] == "rel_legacy" for e in res.errors))
            gnone = gp["none"]; pnone = struct_ok and pp["none"]
            acc["gold_none"] += gnone; acc["pred_none"] += pnone; acc["none_tp"] += gnone and pnone
            if pp is not None and not pp["none"]:
                ws = [w for o in pp["objs"] for w in o["words"]] + [w for l in pp["layers"] for w in l["words"]]
                acc["words"] += len(ws); acc["words_in"] += sum(w in vocab for w in ws)
            if not gnone:
                if not gp["objs"]:
                    acc["land_n"] += 1; acc["land_ok"] += pp is not None and not pp["none"] and not pp["objs"]
                acc["n_scored"] += 1
                score_item_v4(gp, pp, acc)
        n = acc["n"]
        m = {"n": n, "valid": acc["valid"] / n, "parse_ok": acc["parse_ok"] / n, "oov_fail": acc["oov_fail"] / n, "lint_fail": acc["lint_fail"] / n,
             "legacy_rel_rate": acc["v4_fail"] / n}
        m["none_P"], m["none_R"], _ = prf(acc["none_tp"], acc["pred_none"] - acc["none_tp"], acc["gold_none"] - acc["none_tp"])
        m["n_gold_none"] = acc["gold_none"]; m["n_pred_none"] = acc["pred_none"]
        m["landscape_n"] = acc["land_n"]; m["landscape_ok"] = acc["land_ok"] / acc["land_n"] if acc["land_n"] else float("nan")
        for k, pre in (("obj", "obj"), ("cap", "cap"), ("rel", "rel"), ("reln", "rel_inv"), ("relall", "rel_all"), ("lay", "layer"), ("layw", "layer_words"),
                       ("far", "far"), ("faces", "faces"), ("onfar", "onfar")):
            p, r, f = prf(acc[f"{k}_tp"], acc[f"{k}_fp"], acc[f"{k}_fn"], empty_is_perfect=k in ("obj", "cap"))
            if k in ("far", "faces", "onfar") and acc[f"{k}_tp"] + acc[f"{k}_fp"] + acc[f"{k}_fn"] == 0:
                p = r = f = float("nan")                  # nothing to find and nothing predicted: undefined, not 0
            m[f"{pre}_P"], m[f"{pre}_R"], m[f"{pre}_F1"] = p, r, f
        m["n_rel_gold_matched"] = acc["rel_tp"] + acc["rel_fn"]
        m["n_faces_gold"] = acc["n_faces_gold"]; m["n_onfar_gold"] = acc["n_onfar_gold"]
        nan = float("nan")
        m["count_acc"] = acc["cnt_ok"] / acc["cnt_n"] if acc["cnt_n"] else nan
        m["size_acc"] = acc["size_exact"] / acc["size_n"] if acc["size_n"] else nan
        m["size_within1"] = acc["size_w1"] / acc["size_n"] if acc["size_n"] else nan
        m["anim_acc"] = acc["anim_ok"] / acc["anim_n"] if acc["anim_n"] else nan
        m["anim_n"] = acc["anim_n"]
        m["anim_none_P"] = acc["anim_tp_none"] / acc["anim_p_none"] if acc["anim_p_none"] else nan
        m["anim_none_R"] = acc["anim_tp_none"] / acc["anim_g_none"] if acc["anim_g_none"] else nan
        m["anim_cls"] = {a: {"P": (acc[f"anim_tp_{a}"] / acc[f"anim_p_{a}"]) if acc[f"anim_p_{a}"] else nan,
                             "R": (acc[f"anim_tp_{a}"] / acc[f"anim_g_{a}"]) if acc[f"anim_g_{a}"] else nan, "n_gold": acc[f"anim_g_{a}"]} for a in ANIMS}
        m["far_shape_acc"] = acc["fshape_ok"] / acc["fshape_n"] if acc["fshape_n"] else nan
        m["far_shape_n"] = acc["fshape_n"]
        m["vocab_pct"] = acc["words_in"] / acc["words"] if acc["words"] else nan
        m["setting_acc"] = acc["setting_ok"] / acc["setting_n"] if acc["setting_n"] else nan
        m["time_acc"] = acc["time_ok"] / acc["setting_n"] if acc["setting_n"] else nan
        m["weather_acc"] = acc["weather_ok"] / acc["setting_n"] if acc["setting_n"] else nan
        out[src] = m
    return out


DEFAULT_KEYS = ("n", "valid", "none_P", "none_R", "obj_F1", "cap_F1", "count_acc", "size_acc", "anim_acc", "anim_none_P", "anim_none_R", "far_P", "far_R", "far_F1",
                "far_shape_acc", "rel_F1", "faces_R", "onfar_R", "layer_F1", "vocab_pct")


def fmt_table(res, keys=DEFAULT_KEYS, sources=None):
    return _fmt(res, keys, sources)


# ------------------------------------------------------------------------------------------------ horizon probe
def horizon_report(rows):
    """rows: [{input, pred, gold (optional)}] for the horizon probe set. Reports, per prediction (structurally parsed, canonicalised):
    far presence rate, far shape distribution, rate of `obj on far`, far word list sample; and when gold is given: far P/R/F1, shape accuracy,
    on-far recall (via evaluate()). `pred` strings may be raw or repaired."""
    n = len(rows); has_far = 0; shapes = collections.Counter(); onfar = 0; parsed_n = 0; far_words = collections.Counter(); valid = 0
    for r in rows:
        pp, ok, struct, _ = lenient(r["pred"])
        valid += ok
        if not struct or pp is None or pp["none"]:
            continue
        parsed_n += 1
        f = _far(pp)
        if f:
            has_far += 1; shapes[f.get("shape")] += 1; far_words[" ".join(f["words"])] += 1
            onfar += any(x["rel"] == "on" and x["b"] == FAR_ROLE for x in pp["rels"])
    rep = {"n": n, "valid": valid / n if n else 0.0, "parsed": parsed_n, "far_rate": has_far / n if n else 0.0, "far_with_on_far_rel": onfar / has_far if has_far else float("nan"),
           "shape_dist": dict(shapes), "top_far_words": far_words.most_common(8)}
    gold_rows = [{"source": r.get("source", "probe"), "gold": r["gold"], "pred": r["pred"]} for r in rows if r.get("gold")]
    if gold_rows:
        ev = evaluate(gold_rows)["ALL"]
        rep["vs_gold"] = {k: ev[k] for k in ("n", "far_P", "far_R", "far_F1", "far_shape_acc", "far_shape_n", "onfar_P", "onfar_R", "n_onfar_gold", "obj_F1", "anim_acc", "valid")}
    return rep
