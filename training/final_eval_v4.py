"""Frozen-split evaluation for the v4 planner.  New file; final_eval.py (v3) is untouched.

usage:
  final_eval_v4.py NAME MODEL_DIR [--split test|dev] [--labels-dir DIR] [--decode free|token|lookahead] [--device cpu] [--threads 2] [--limit N]
  final_eval_v4.py NAME --preds preds.jsonl [--split ...]           # score existing predictions (rows: input, gold|output, pred, optional source/id)
  final_eval_v4.py NAME MODEL_DIR --probe [PATH]                    # horizon-probe report (default data/scene_graph/splits_v4/horizon_probe.jsonl)
  final_eval_v4.py NAME --probe PATH --preds preds.jsonl            # probe report on existing predictions
Writes runs/<NAME>_<split>/{preds.jsonl,metrics.json,failures.json} (or runs/<NAME>_probe/{preds.jsonl,report.json}).
--decode: free = plain greedy HF generate (batched); token = vocab/grammar token masking (constrained_v4 logits processor);
lookahead = token masking + whole-word lookahead beam (prefix-trap fix).  Every output is also scored after repair_v4 (primary numbers stay raw).
labels dir default data/scene_graph/labels_v4 (rows: id, source, input, output = v4 gold text)."""
import argparse, collections, json, os, sys, time
from gen_lib import HERE, DATA, read_jsonl
from eval_lib import match_objs
from eval_lib_v4 import evaluate, lenient, fmt_table, horizon_report, DEFAULT_KEYS
from validate_v4 import validate
from repair_v4 import repair

PROBE_DEFAULT = f"{DATA}splits_v4/horizon_probe.jsonl"


def generate_preds(model_dir, texts, decode="free", device="cpu", threads=2, log=None):
    import torch
    torch.set_num_threads(threads)
    from gen_lib import hf_generate, prompt_ids, MAX_NEW, clean_out
    if decode == "free":
        return hf_generate(model_dir, texts, device=device, batch=8)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from constrained_v4 import build_tables, generate, make_logits_processor
    from transformers import LogitsProcessorList
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32).to(device).eval()
    tables = build_tables(model_dir, fmt="v4")
    preds = []
    for i, t in enumerate(texts):
        ids = torch.tensor([prompt_ids(tok, t)], device=device)
        if decode == "lookahead":
            new, info = generate(model, ids, tables, width=4, max_new=MAX_NEW)
            preds.append(clean_out(tok.decode(new, skip_special_tokens=True)))
        else:
            with torch.no_grad():
                out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW, do_sample=False, eos_token_id=tables.eos,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id, logits_processor=LogitsProcessorList([make_logits_processor(tables, ids.shape[1])]))
            preds.append(clean_out(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)))
        if log and (i + 1) % 10 == 0:
            print(f"  generated {i + 1}/{len(texts)}", file=log, flush=True)
    return preds


def categorize(gold, pred):
    """failure categories of one item (empty list = perfect)"""
    g = validate(gold).parsed
    pp, ok, struct, rr = lenient(pred)
    if not struct:
        return ["unparseable (grammar)"]
    cats = []
    if not ok:
        codes = {e["code"] for e in rr.errors}
        if "oov" in codes: cats.append("out-of-vocab word")
        if codes & {"surface_obj", "worn_obj"}: cats.append("v2 lint (surface-as-obj / worn item as obj)")
        if "rel_legacy" in codes: cats.append("legacy relation right_of/in_front_of")
    if g["none"] != pp["none"]:
        return cats + ["none mismatch: pred none, gold drawable" if pp["none"] else "none mismatch: gold none, pred drawable"]
    if g["none"]:
        return cats
    m = match_objs(g["objs"], pp["objs"])
    if len(m) < len(g["objs"]): cats.append("missing object")
    if len(m) < len(pp["objs"]): cats.append("extra/hallucinated object")
    if any(g["objs"][i]["count"] != pp["objs"][j]["count"] for i, j in m): cats.append("wrong count")
    if any(g["objs"][i].get("size") != pp["objs"][j].get("size") for i, j in m): cats.append("wrong size class")
    if any(g["objs"][i].get("anim") != pp["objs"][j].get("anim") for i, j in m): cats.append("wrong anim")
    if any(g["objs"][i]["caption"] != pp["objs"][j]["caption"] for i, j in m): cats.append("caption differs (same head noun)")
    gi = {i: j for i, j in m}; gid = {o["id"]: i for i, o in enumerate(g["objs"])}; pid = {o["id"]: i for i, o in enumerate(pp["objs"])}
    p2g = {j: i for i, j in m}

    def cg(r):
        a_ = gi.get(gid.get(r["a"]))
        if a_ is None: return None
        if r["b"] in gid:
            b_ = gi.get(gid[r["b"]])
            return None if b_ is None else (a_, r["rel"], b_)
        return (a_, r["rel"], r["b"])

    def cp(r):
        if pid.get(r["a"]) not in p2g: return None
        a_ = pid[r["a"]]
        if r["b"] in pid: return (a_, r["rel"], pid[r["b"]]) if pid[r["b"]] in p2g else None
        return (a_, r["rel"], r["b"])
    G = {x for x in map(cg, g["rels"]) if x}; P = {x for x in map(cp, pp["rels"]) if x}
    pairs_g = {(x[0], x[2]) for x in G}; pairs_p = {(x[0], x[2]) for x in P}
    if G - P:
        if any(((x[0], x[2]) in pairs_p or (x[2], x[0]) in pairs_p) for x in G - P): cats.append("wrong relation / direction")
        else: cats.append("missing relation")
    if P - G and not any(((x[0], x[2]) in pairs_g or (x[2], x[0]) in pairs_g) for x in P - G): cats.append("extra relation")
    gl = {l["role"] for l in g["layers"]}; pl = {l["role"] for l in pp["layers"]}
    if gl - pl: cats.append("missing layer" + (" (far)" if "far" in gl - pl else ""))
    if pl - gl: cats.append("extra layer" + (" (far)" if "far" in pl - gl else ""))
    gf = next((l for l in g["layers"] if l["role"] == "far"), None); pf = next((l for l in pp["layers"] if l["role"] == "far"), None)
    if gf and pf and gf.get("shape") != pf.get("shape"): cats.append("wrong far shape")
    if g["time"] != pp["time"] or g["weather"] != pp["weather"]: cats.append("time/weather differs")
    return cats


def evaluate_split(rows, preds, out_dir=None):
    """rows: [{id, source, input, output(gold)}], preds: raw strings. -> dict with raw / repaired metrics + failure categories"""
    preds_r = [repair(p)[0] for p in preds]
    res = evaluate([{"source": r["source"], "gold": r["output"], "pred": p} for r, p in zip(rows, preds)])
    res_rep = evaluate([{"source": r["source"], "gold": r["output"], "pred": p} for r, p in zip(rows, preds_r)])
    fc = collections.Counter(); ex = collections.defaultdict(list); perfect = 0
    for r, p in zip(rows, preds):
        c = categorize(r["output"], p)
        perfect += not c
        for x in c:
            fc[x] += 1; ex[x].append({"input": r["input"], "gold": r["output"], "pred": p})
    out = {"metrics": res, "metrics_repair": res_rep, "failures": {"counts": fc, "perfect_items": perfect, "n": len(rows), "examples": {k: v[:3] for k, v in ex.items()}}, "preds_repaired": preds_r}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("model", nargs="?")
    ap.add_argument("--split", default="test"); ap.add_argument("--labels-dir", default=f"{DATA}labels_v4/")
    ap.add_argument("--decode", default="free", choices=["free", "token", "lookahead"]); ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--preds"); ap.add_argument("--probe", nargs="?", const=PROBE_DEFAULT)
    a = ap.parse_args()
    if a.probe:
        if not os.path.exists(a.probe):
            sys.exit(f"horizon probe file not found: {a.probe}")
        rows = read_jsonl(a.probe)
        if a.limit: rows = rows[:a.limit]
        if a.preds:
            preds = [r["pred"] for r in read_jsonl(a.preds)]
        else:
            preds = generate_preds(a.model, [r["input"] for r in rows], a.decode, a.device, a.threads, log=sys.stderr)
        for r, p in zip(rows, preds):
            r["pred"] = p
            r["gold"] = r.get("gold") or r.get("output")
        rep = {"raw": horizon_report(rows), "repaired": horizon_report([{**r, "pred": repair(r["pred"])[0]} for r in rows])}
        d = f"{HERE}/runs/{a.name}_probe"; os.makedirs(d, exist_ok=True)
        json.dump(rep, open(f"{d}/report.json", "w"), indent=1)
        with open(f"{d}/preds.jsonl", "w") as f:
            for r in rows: f.write(json.dumps({"input": r["input"], "gold": r.get("gold"), "pred": r["pred"]}, ensure_ascii=False) + "\n")
        print(json.dumps(rep, indent=1))
        return
    out_dir = f"{HERE}/runs/{a.name}_{a.split}"; os.makedirs(out_dir, exist_ok=True)
    if a.preds:
        pr = read_jsonl(a.preds)
        rows = [{"id": r.get("id"), "source": r.get("source", "all"), "input": r.get("input", ""), "output": r.get("gold") or r["output"]} for r in pr]
        preds = [r["pred"] for r in pr]
        gen_secs = 0.0
    else:
        rows = read_jsonl(f"{a.labels_dir}{a.split}.jsonl")
        if a.limit: rows = rows[:a.limit]
        t0 = time.time()
        preds = generate_preds(a.model, [r["input"] for r in rows], a.decode, a.device, a.threads, log=sys.stderr)
        gen_secs = time.time() - t0
    ev = evaluate_split(rows, preds)
    with open(f"{out_dir}/preds.jsonl", "w") as f:
        for r, p, pr_ in zip(rows, preds, ev["preds_repaired"]):
            f.write(json.dumps({"id": r.get("id"), "source": r["source"], "input": r["input"], "gold": r["output"], "pred": p, "pred_repaired": pr_}, ensure_ascii=False) + "\n")
    json.dump(ev["failures"], open(f"{out_dir}/failures.json", "w"), indent=1)
    json.dump({"metrics": ev["metrics"], "metrics_repair": ev["metrics_repair"], "gen_secs": gen_secs, "decode": a.decode, "device": a.device}, open(f"{out_dir}/metrics.json", "w"), indent=1)
    print(fmt_table(ev["metrics"])); print("WITH REPAIR"); print(fmt_table(ev["metrics_repair"]))
    print("failure categories (items):", ev["failures"]["counts"].most_common(), "perfect:", ev["failures"]["perfect_items"], "/", len(rows))


if __name__ == "__main__":
    main()
