"""Metrics for scene-graph predictions vs gold (both in the SPEC v2 text format).

Matching: objects are matched per item with the Hungarian algorithm; a pair counts as matched when the head-noun lemmas
(WordNet morphy of the caption head noun, view word skipped) agree; ties prefer identical captions, then word overlap.
Predictions that fail structural parsing (grammar-level errors) are treated as empty predictions; predictions whose only
errors are vocab / v2-lint errors are parsed leniently and scored (but counted as not `valid`)."""
import collections, json
import numpy as np
from scipy.optimize import linear_sum_assignment
from validate import validate, head_noun, _wordnet, load_vocab, LINT_CODES, SIZES

SOFT = {"oov", *LINT_CODES}
INVERSE = {"left_of": "right_of", "right_of": "left_of", "behind": "in_front_of", "in_front_of": "behind", "above": "under", "under": "above"}
_lem = {}


def lemma(w):
    if w not in _lem:
        wn = _wordnet()
        _lem[w] = wn.morphy(w, wn.NOUN) or w
    return _lem[w]


def lenient(text):
    """-> (parsed or None, valid_strict, structural_ok)"""
    r = validate(text or "")
    structural = r.parsed is not None and not any(e["code"] not in SOFT for e in r.errors)
    return (r.parsed if structural else None), r.ok, structural, r


def match_objs(g, p):
    """returns list of (gi, pi) matched by head-noun lemma."""
    if not g or not p:
        return []
    S = np.zeros((len(g), len(p)))
    for i, a in enumerate(g):
        ha = lemma(head_noun(a["words"]))
        for j, b in enumerate(p):
            if ha == lemma(head_noun(b["words"])):
                ov = len(set(a["words"]) & set(b["words"])) / len(set(a["words"]) | set(b["words"]))
                S[i, j] = 1 + (1 if a["caption"] == b["caption"] else 0) + 0.5 * ov
    ri, ci = linear_sum_assignment(-S)
    return [(i, j) for i, j in zip(ri, ci) if S[i, j] >= 1]


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def score_item(gold, pred, acc):
    """gold: parsed dict (non-none). pred: parsed dict or None. Accumulates counts into acc (Counter)."""
    if pred is None or pred["none"]:
        pred = {"objs": [], "layers": [], "rels": [], "none": True}
    g, p = gold["objs"], pred["objs"]
    m = match_objs(g, p)
    acc["obj_tp"] += len(m); acc["obj_fn"] += len(g) - len(m); acc["obj_fp"] += len(p) - len(m)
    # exact captions (multiset)
    gc, pc = collections.Counter(o["caption"] for o in g), collections.Counter(o["caption"] for o in p)
    inter = sum((gc & pc).values())
    acc["cap_tp"] += inter; acc["cap_fn"] += len(g) - inter; acc["cap_fp"] += len(p) - inter
    for i, j in m:
        acc["cnt_n"] += 1; acc["cnt_ok"] += g[i]["count"] == p[j]["count"]
        gs, ps = g[i].get("size"), p[j].get("size")
        if gs in SIZES:   # SPEC v3 size class over matched objects (a missing / invalid predicted size counts as wrong)
            acc["size_n"] += 1
            d = abs(SIZES.index(gs) - SIZES.index(ps)) if ps in SIZES else 99
            acc["size_exact"] += d == 0; acc["size_w1"] += d <= 1
    # relations among matched objects / layer targets
    gi2p = {gi: pj for gi, pj in m}
    p2g = {pj: gi for gi, pj in m}
    gid = {o["id"]: i for i, o in enumerate(g)}; pid = {o["id"]: i for i, o in enumerate(p)}
    g_layers = {l["role"] for l in gold["layers"]}; p_layers = {l["role"] for l in pred["layers"]}

    def canon_g(r):   # gold rel -> (pred-side a index, rel, b key) or None if an endpoint is unmatched
        a = gi2p.get(gid.get(r["a"]))
        if a is None: return None
        if r["b"] in gid:
            b = gi2p.get(gid[r["b"]])
            return None if b is None else (a, r["rel"], ("o", b))
        return (a, r["rel"], ("l", r["b"]))

    def canon_p(r):
        if pid.get(r["a"]) not in p2g: return None
        a = pid[r["a"]]
        if r["b"] in pid:
            return (a, r["rel"], ("o", pid[r["b"]])) if pid[r["b"]] in p2g else None
        return (a, r["rel"], ("l", r["b"]))
    G = {x for x in map(canon_g, gold["rels"]) if x}
    P = {x for x in map(canon_p, pred["rels"]) if x}
    # layer targets only count when the layer exists in gold (or pred) side respectively: keep as is
    acc["rel_tp"] += len(G & P); acc["rel_fn"] += len(G - P); acc["rel_fp"] += len(P - G)
    # direction-normalised variant: treat (a inv b) == (b rel a)
    def norm(x):
        a, r, (k, b) = x
        if k == "o" and r in INVERSE and (a, b) > (b, a):
            return (b, INVERSE[r], ("o", a))
        return x
    Gn, Pn = {norm(x) for x in G}, {norm(x) for x in P}
    acc["reln_tp"] += len(Gn & Pn); acc["reln_fn"] += len(Gn - Pn); acc["reln_fp"] += len(Pn - Gn)
    # all gold / pred relations (unmatched endpoints count as errors): "strict" relation F1
    acc["relall_tp"] += len(G & P); acc["relall_fn"] += len(gold["rels"]) - len(G & P); acc["relall_fp"] += len(pred["rels"]) - len(G & P)
    # layer roles + role/words
    acc["lay_tp"] += len(g_layers & p_layers); acc["lay_fn"] += len(g_layers - p_layers); acc["lay_fp"] += len(p_layers - g_layers)
    gl = {(l["role"], " ".join(l["words"])) for l in gold["layers"]}; pl = {(l["role"], " ".join(l["words"])) for l in pred["layers"]}
    acc["layw_tp"] += len(gl & pl); acc["layw_fn"] += len(gl - pl); acc["layw_fp"] += len(pl - gl)
    acc["setting_n"] += 1; acc["setting_ok"] += (gold["setting"] or "") == (pred.get("setting") or "")
    acc["time_ok"] += gold["time"] == pred.get("time", "day"); acc["weather_ok"] += gold["weather"] == pred.get("weather", "clear")


def evaluate(rows):
    """rows: [{source, gold, pred}] texts. Returns {source|'ALL': metrics}."""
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
            gnone = gp["none"]; pnone = struct_ok and pp["none"]
            acc["gold_none"] += gnone; acc["pred_none"] += pnone; acc["none_tp"] += gnone and pnone
            if pp is not None and not pp["none"]:
                ws = [w for o in pp["objs"] for w in o["words"]] + [w for l in pp["layers"] for w in l["words"]]
                acc["words"] += len(ws); acc["words_in"] += sum(w in vocab for w in ws)
            if not gnone:
                acc["n_scored"] += 1
                score_item(gp, pp, acc)
                if pp is not None and not pp["none"]:
                    acc["n_exact_graph"] += 0
        m = {"n": acc["n"], "valid": acc["valid"] / acc["n"], "parse_ok": acc["parse_ok"] / acc["n"],
             "oov_fail": acc["oov_fail"] / acc["n"], "lint_fail": acc["lint_fail"] / acc["n"]}
        m["none_P"], m["none_R"], _ = prf(acc["none_tp"], acc["pred_none"] - acc["none_tp"], acc["gold_none"] - acc["none_tp"])
        m["n_gold_none"] = acc["gold_none"]; m["n_pred_none"] = acc["pred_none"]
        for k, pre in (("obj", "obj"), ("cap", "cap"), ("rel", "rel"), ("reln", "rel_inv"), ("relall", "rel_all"), ("lay", "layer"), ("layw", "layer_words")):
            p, r, f = prf(acc[f"{k}_tp"], acc[f"{k}_fp"], acc[f"{k}_fn"])
            m[f"{pre}_P"], m[f"{pre}_R"], m[f"{pre}_F1"] = p, r, f
        m["n_rel_gold_matched"] = acc["rel_tp"] + acc["rel_fn"]
        m["count_acc"] = acc["cnt_ok"] / acc["cnt_n"] if acc["cnt_n"] else float("nan")
        m["size_acc"] = acc["size_exact"] / acc["size_n"] if acc["size_n"] else float("nan")
        m["size_within1"] = acc["size_w1"] / acc["size_n"] if acc["size_n"] else float("nan")
        m["vocab_pct"] = acc["words_in"] / acc["words"] if acc["words"] else float("nan")
        m["setting_acc"] = acc["setting_ok"] / acc["setting_n"] if acc["setting_n"] else float("nan")
        m["time_acc"] = acc["time_ok"] / acc["setting_n"] if acc["setting_n"] else float("nan")
        m["weather_acc"] = acc["weather_ok"] / acc["setting_n"] if acc["setting_n"] else float("nan")
        out[src] = m
    return out


def fmt_table(res, keys=("n", "valid", "none_P", "none_R", "obj_F1", "cap_F1", "count_acc", "rel_F1", "layer_F1", "vocab_pct"), sources=None):
    srcs = sources or [s for s in res if s != "ALL"] + ["ALL"]
    lines = ["| source | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for s in srcs:
        m = res[s]
        lines.append(f"| {s} | " + " | ".join((str(int(m[k])) if k in ("n", "n_gold_none") else f"{m[k]:.3f}") for k in keys) + " |")
    return "\n".join(lines)
