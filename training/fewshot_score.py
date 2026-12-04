"""Score runs/fewshot/<cond>.jsonl -> runs/fewshot/summary.json (+ prints tables)."""
import json, re, sys, statistics as st
from eval_lib import evaluate, lemma
from validate import _wordnet, validate
from repair import repair

wn = _wordnet()
def lem(w): return wn.morphy(w, wn.NOUN) or w
def syn(noun):
    out = {lem(noun), lem(noun.replace(" ", ""))}
    for ss in wn.synsets(noun.replace(" ", "_"), wn.NOUN)[:2]:
        out |= {lem(l.lower().replace("_", " ")) for l in ss.lemma_names()}
    return {x for x in out if " " not in x} | {w for x in out for w in x.split()} if False else {x for x in out if " " not in x}
def splits(w):
    return {x for i in range(3, len(w) - 2) for x in (w[:i], w[i:]) if wn.synsets(w[:i], wn.NOUN) and wn.synsets(w[i:], wn.NOUN)}
STOP = {"the", "a", "an", "of", "in", "at", "on", "with", "and", "far", "distant", "tall", "big", "large", "small", "green", "snowy", "rolling"}
def strict_set(terms):
    s = set()
    for _, n, _ in terms: s |= syn(n)
    return s
def related_set(terms):
    s = strict_set(terms)
    for _, n, pre in terms:
        s |= {lem(w) for w in pre if w not in STOP and len(w) > 2}
        for w in n.split() + [n.replace(" ", "")]: s |= {lem(x) for x in splits(lem(w))}
    return s
def far_words(pred):
    for l in pred.split("\n"):
        m = re.match(r"\s*layer far\s*:\s*(.*)", l)
        if m: return [lem(w) for w in re.findall(r"[a-z]+", m.group(1).lower())]
    return None

probe = json.load(open("runs/fewshot/probe.json")); reg = json.load(open("runs/fewshot/regression.json"))
def pct(x): return f"{100 * x:.0f}%"
summ = {}
for cond in "abcd":
    try: rows = [json.loads(l) for l in open(f"runs/fewshot/{cond}.jsonl")]
    except FileNotFoundError: continue
    P = {r["i"]: r for r in rows if r["set"] == "probe"}; R = {r["i"]: r for r in rows if r["set"] == "reg"}
    res = {"cond": cond, "n_probe": len(P), "n_reg": len(R)}
    for name, sel in (("all", lambda p: True), ("heldout", lambda p: p["source"] != "own"), ("own", lambda p: p["source"] == "own")):
        idx = [i for i in P if sel(probe[i])]
        if not idx: continue
        fw = {i: far_words(P[i]["pred"]) for i in idx}
        has = [i for i in idx if fw[i] is not None]
        ms = [i for i in has if set(fw[i]) & strict_set(probe[i]["terms"])]
        mr = [i for i in has if set(fw[i]) & related_set(probe[i]["terms"])]
        res[f"far_rate_{name}"] = len(has) / len(idx); res[f"match_strict_{name}"] = len(ms) / len(idx); res[f"match_related_{name}"] = len(mr) / len(idx); res[f"n_{name}"] = len(idx)
    if len(R) == len(reg):
        rr = [{"source": reg[i]["source"], "gold": reg[i]["output"], "pred": R[i]["pred"]} for i in range(len(reg))]
        rp = [{**x, "pred": repair(x["pred"])[0]} for x in rr]
        for tag, rws in (("plain", rr), ("repair", rp)):
            m = evaluate(rws)["ALL"]
            res[tag] = {k: m[k] for k in ("valid", "obj_F1", "rel_F1", "layer_F1", "size_acc", "setting_acc")}
        # far-layer behaviour on normal prompts
        g_far = {i for i in range(len(reg)) if "layer far:" in reg[i]["output"]}; p_far = {i for i in range(len(reg)) if far_words(R[i]["pred"]) is not None}
        res["reg_far"] = {"gold_far": len(g_far), "pred_far": len(p_far), "tp": len(g_far & p_far), "fp": len(p_far - g_far), "fn": len(g_far - p_far)}
    allr = list(P.values()) + list(R.values())
    res["prompt_tokens"] = st.mean(r["prompt_tokens"] for r in allr); res["new_tokens"] = st.mean(r["new_tokens"] for r in allr)
    res["latency_s"] = st.mean(r["secs"] for r in allr); res["latency_median_s"] = st.median(r["secs"] for r in allr)
    res["s_per_new_token"] = sum(r["secs"] for r in allr) / sum(r["new_tokens"] for r in allr)
    summ[cond] = res
json.dump(summ, open("runs/fewshot/summary.json", "w"), indent=1)
for c, r in summ.items(): print(json.dumps(r, indent=None, default=lambda x: round(x, 3)))
