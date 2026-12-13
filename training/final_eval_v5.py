"""Generation + scoring for the v5 planner (test sets only for final numbers).

usage:
  final_eval_v5.py gen  MODEL_DIR OUT_DIR [--sets test,test_story,surround30,nine,stress] [--threads 4] [--batch 8] [--limit N]
  final_eval_v5.py score OUT_DIR                       -> OUT_DIR/{v4_test.json, surround.json} (stories: run_story_eval_v5.py)
Generation: HF fp32 on CPU, plain greedy (batched, left padding) = the "free" mode of RESULTS_v4; max new tokens 400 for scene prompts and
768 for stories (DATA_v5: p95 of story outputs 406, max 730).  preds files: OUT_DIR/<set>.jsonl rows {id|sid, input, gold?, pred, n_tok}.

v4 regression: surround lines stripped from each prediction, then scored with eval_lib_v4 exactly as final_eval_v4 (raw, and after repair_v4 with
web/pixel-scene/vocab_priors.json, the priors the v4 run used).
Surround (test_surround30 gold, 30 hand-checked prompts; plus the scenes of the test_story gold): caption-in-vocab rate, ceiling decision
accuracy, role-presence P/R, caption (role, exact caption) and (role, head noun) P/R/F1 -- for the model and for the renderer's keyword rules
(web/pixel-scene/scene_surround.js deriveSurround, run in node on the GOLD graph's setting / layers / objs, i.e. the rules get the correct graph).
"""
import argparse, collections, json, os, re, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); PIX = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import v5_common, validate
validate._vocab_cache = v5_common.load_vocab()
from v5_common import read_jsonl, write_jsonl, split_sentences, VOCAB_PATH
from validate_v5 import split_scenes, SURROUND_RE, SURROUND_ROLES

SFT = f"{PIX}/data/scene_graph/sft_v5/"
NINE = ["an astronaut walking in crystal mines", "a robot in a mushroom cave", "a knight walking through a dark forest", "a fox in a snowy pine forest",
        "a camel in the desert at dusk", "a cat in a cozy library room", "a diver swimming in a coral reef", "a candy factory", "a volcano lair"]
STRESS = os.environ.get("V5_STRESS", f"{PIX}/data/story_v5/stress.json")   # the parser-audit stress set (not in the repo)
V4_LABELS = os.path.expanduser("~/experiments/scene-project/data/scene_graph/labels_v4/test.jsonl")
PRIORS = f"{PIX}/web/pixel-scene/vocab_priors.json"


def load_set(name):
    if name == "test":
        return [{"id": r["id"], "source": r["source"], "input": r["input"], "gold": r["output"]} for r in read_jsonl(V4_LABELS)]
    if name == "test_story":
        return [{"sid": r["sid"], "input": r["input"], "gold": r["output"]} for r in read_jsonl(f"{v5_common.STORY}test_gold.jsonl")]
    if name == "surround30":
        return [{"id": r["id"], "input": r["input"], "gold": r["output"]} for r in read_jsonl(f"{v5_common.STORY}surround_test30_gold.jsonl")]
    if name == "nine":
        return [{"id": f"nine{i}", "input": t} for i, t in enumerate(NINE)]
    if name == "stress":
        return [{"id": s["id"], "input": s["text"], "probe": s["probe"], "gold_parser": s["gold"]} for s in json.load(open(STRESS))]
    raise SystemExit(name)


def hf_gen(model_dir, texts, max_new, batch, threads):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(model_dir); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    sysm = "Convert the scene description into a scene graph."
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    res = [None] * len(texts); ntok = [0] * len(texts); ids_out = [None] * len(texts)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        prompts = [tok.apply_chat_template([{"role": "system", "content": sysm}, {"role": "user", "content": texts[i]}], add_generation_prompt=True, tokenize=False) for i in idx]
        enc = tok(prompts, return_tensors="pt", padding=True)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for k, i in enumerate(idx):
            new = out[k, enc["input_ids"].shape[1]:].tolist()
            ids = []
            for t in new:
                if t in (tok.eos_token_id, 2, 0):
                    break
                ids.append(t)
            ids_out[i] = ids; ntok[i] = len(ids)
            res[i] = tok.decode(ids, skip_special_tokens=True).replace("<|im_end|>", "").strip()
        print(f"  {min(s + batch, len(order))}/{len(order)}", file=sys.stderr, flush=True)
    return res, ntok, ids_out


def cmd_gen(a):
    os.makedirs(a.out, exist_ok=True)
    for name in a.sets.split(","):
        rows = load_set(name)
        if a.limit:
            rows = rows[:a.limit]
        max_new = 768 if name in ("test_story", "stress") else 400
        t0 = time.time()
        preds, ntok, ids = hf_gen(a.model, [r["input"] for r in rows], max_new, a.batch, a.threads)
        dt = time.time() - t0
        for r, p, n, i in zip(rows, preds, ntok, ids):
            r["pred"] = p; r["n_tok"] = n; r["ids"] = i
        write_jsonl(f"{a.out}/{name}.jsonl", rows)
        print(name, len(rows), f"{dt:.0f}s", f"{sum(ntok) / dt:.1f} tok/s (batched {a.batch}, {a.threads} threads)", file=sys.stderr)


# ------------------------------------------------------------------------------------------------ scoring
def strip_surround(t):
    return "\n".join(l for l in (t or "").splitlines() if not l.strip().startswith("surround "))


def surround_of(text):
    """-> list per scene of {role: [captions]}"""
    out = []
    for _, lines in split_scenes(text or ""):
        d = {}
        for _, l in lines:
            m = SURROUND_RE.fullmatch(l)
            if m and m.group(1) in SURROUND_ROLES and m.group(1) not in d:
                d[m.group(1)] = [c.strip() for c in m.group(2).split(",") if c.strip()]
        out.append(d)
    return out


def v4_graph(text):
    """the rules' input from a (single-scene) v4 part: setting, weather, layers [{role, words}], objs [{caption}]"""
    from validate_v4 import validate as v4v
    p = v4v(strip_surround(text)).parsed
    if not p or p.get("none"):
        return {"setting": "", "weather": "clear", "layers": [], "objs": []}
    return {"setting": p.get("setting") or "", "weather": p.get("weather") or "clear",
            "layers": [{"role": l["role"], "words": " ".join(l["words"])} for l in p["layers"]], "objs": [{"caption": o["caption"]} for o in p["objs"]]}


def run_rules(graphs, tag):
    tmp = os.path.join(tempfile.gettempdir(), f"surround_rules_{tag}")
    json.dump(graphs, open(tmp + "_in.json", "w"))
    subprocess.run(["node", f"{HERE}/surround_rules_v5.mjs", tmp + "_in.json", tmp + "_out.json", VOCAB_PATH], check=True, capture_output=True)
    return json.load(open(tmp + "_out.json"))


def head(c):
    return c.split()[-1] if c else ""


def surround_metrics(pairs):
    """pairs: [(gold {role: caps}, pred {role: caps})]"""
    vocab = validate._vocab_cache
    A = collections.Counter()
    for g, p in pairs:
        A["n"] += 1
        A["ceil_ok"] += ("ceiling" in g) == ("ceiling" in p); A["ceil_g"] += "ceiling" in g; A["ceil_p"] += "ceiling" in p
        A["ceil_tp"] += "ceiling" in g and "ceiling" in p
        A["any_p"] += bool(p)
        for role, caps in p.items():
            for c in caps:
                A["caps"] += 1; A["caps_in"] += all(w in vocab for w in c.split())
        A["role_tp"] += len(set(g) & set(p)); A["role_g"] += len(g); A["role_p"] += len(p)
        G = collections.Counter((r, c) for r, cs in g.items() for c in cs); P = collections.Counter((r, c) for r, cs in p.items() for c in cs)
        A["cap_tp"] += sum((G & P).values()); A["cap_g"] += sum(G.values()); A["cap_p"] += sum(P.values())
        Gh = collections.Counter((r, head(c)) for r, cs in g.items() for c in cs); Ph = collections.Counter((r, head(c)) for r, cs in p.items() for c in cs)
        A["hd_tp"] += sum((Gh & Ph).values())
    f = lambda tp, gp, pp: (tp / pp if pp else float("nan"), tp / gp if gp else float("nan"), 2 * tp / (gp + pp) if gp + pp else float("nan"))
    m = {"n": A["n"], "caption_in_vocab": A["caps_in"] / A["caps"] if A["caps"] else float("nan"), "n_captions": A["caps"],
         "ceiling_acc": A["ceil_ok"] / A["n"], "ceiling_P": A["ceil_tp"] / A["ceil_p"] if A["ceil_p"] else float("nan"),
         "ceiling_R": A["ceil_tp"] / A["ceil_g"] if A["ceil_g"] else float("nan"), "n_gold_ceiling": A["ceil_g"], "any_surround": A["any_p"] / A["n"]}
    m["role_P"], m["role_R"], m["role_F1"] = f(A["role_tp"], A["role_g"], A["role_p"])
    m["cap_P"], m["cap_R"], m["cap_F1"] = f(A["cap_tp"], A["cap_g"], A["cap_p"])
    m["head_P"], m["head_R"], m["head_F1"] = f(A["hd_tp"], A["cap_g"], A["cap_p"])
    return m


def cmd_score(a):
    from eval_lib_v4 import evaluate
    from repair_v4 import repair, load_priors
    priors = load_priors(PRIORS)
    out = {}
    # 1. v4 regression
    if os.path.exists(f"{a.out}/test.jsonl"):
        rows = read_jsonl(f"{a.out}/test.jsonl")
        raw = [strip_surround(r["pred"]) for r in rows]
        rep = [repair(p, priors=priors)[0] for p in raw]
        keys = ("n", "valid", "none_P", "none_R", "obj_F1", "cap_F1", "count_acc", "size_acc", "rel_F1", "layer_F1", "anim_acc", "far_F1", "vocab_pct")
        out["v4_test"] = {}
        for tag, ps in (("free", raw), ("free+repair", rep)):
            m = evaluate([{"source": r["source"], "gold": r["gold"], "pred": p} for r, p in zip(rows, ps)])["ALL"]
            out["v4_test"][tag] = {k: m[k] for k in keys}
        out["v4_test"]["had_surround"] = sum("surround " in r["pred"] for r in rows) / len(rows)
        out["v4_test"]["had_beats"] = sum("\nbeat " in "\n" + r["pred"] for r in rows) / len(rows)
        write_jsonl(f"{a.out}/test_scored.jsonl", [{**r, "pred_stripped": p, "pred_repaired": q} for r, p, q in zip(rows, raw, rep)])
    # 3. surround
    if os.path.exists(f"{a.out}/surround30.jsonl"):
        rows = read_jsonl(f"{a.out}/surround30.jsonl")
        rules = run_rules([{"key": r["id"], **v4_graph(r["gold"])} for r in rows], "s30")
        rules_own = run_rules([{"key": r["id"], **v4_graph(r["pred"])} for r in rows], "s30own")
        gold = [surround_of(r["gold"])[0] for r in rows]
        out["surround30"] = {"model": surround_metrics([(g, surround_of(r["pred"])[0]) for g, r in zip(gold, rows)]),
                             "rules_on_gold_graph_raw": surround_metrics([(g, rules[r["id"]]["raw"]["roles"]) for g, r in zip(gold, rows)]),
                             "rules_on_gold_graph_vocab": surround_metrics([(g, rules[r["id"]]["vocab"]["roles"]) for g, r in zip(gold, rows)]),
                             "rules_on_model_graph_vocab": surround_metrics([(g, rules_own[r["id"]]["vocab"]["roles"]) for g, r in zip(gold, rows)])}
        from eval_lib_v4 import evaluate as ev4
        m = ev4([{"source": "s30", "gold": strip_surround(r["gold"]), "pred": strip_surround(r["pred"])} for r in rows])["ALL"]
        out["surround30"]["v4_part"] = {k: m[k] for k in ("valid", "obj_F1", "rel_F1", "layer_F1", "anim_acc")}
        out["surround30_rows"] = [{"id": r["id"], "input": r["input"], "gold": gold[i], "model": surround_of(r["pred"])[0], "rules": rules[r["id"]]["vocab"]["roles"],
                                   "rules_biome": rules[r["id"]]["vocab"]["biome"]} for i, r in enumerate(rows)]
    # story scenes (gold surround per scene) -- scenes compared by index when the scene counts agree
    if os.path.exists(f"{a.out}/test_story.jsonl"):
        rows = read_jsonl(f"{a.out}/test_story.jsonl")
        pairs, rpairs, graphs, keys = [], [], [], []
        for r in rows:
            gs, ps = surround_of(r["gold"]), surround_of(r["pred"])
            gsc = [ "\n".join(l for _, l in ls) for _, ls in split_scenes(r["gold"])]
            if len(gs) == len(ps):
                pairs += list(zip(gs, ps))
            for i, (g, t) in enumerate(zip(gs, gsc)):
                graphs.append({"key": f"{r['sid']}_{i}", **v4_graph("\n".join(l for l in t.splitlines() if not l.startswith("beat ")))}); keys.append(g)
        rules = run_rules(graphs, "story")
        out["story_scenes"] = {"model_scene_count_match": surround_metrics(pairs), "rules_on_gold_graph_vocab": surround_metrics([(g, rules[x["key"]]["vocab"]["roles"]) for g, x in zip(keys, graphs)])}
    # 9 setting prompts (no gold): model vs rules on the model's own graph
    if os.path.exists(f"{a.out}/nine.jsonl"):
        rows = read_jsonl(f"{a.out}/nine.jsonl")
        rules = run_rules([{"key": r["id"], **v4_graph(r["pred"])} for r in rows], "nine")
        vocab = validate._vocab_cache
        out["nine"] = [{"input": r["input"], "setting": v4_graph(r["pred"])["setting"], "model": surround_of(r["pred"])[0], "rules": rules[r["id"]]["vocab"]["roles"],
                        "rules_raw": rules[r["id"]]["raw"]["roles"], "rules_biome": rules[r["id"]]["vocab"]["biome"], "pred": r["pred"]} for r in rows]
        allc = [c for x in out["nine"] for cs in x["model"].values() for c in cs]
        rawc = [c for x in out["nine"] for cs in x["rules_raw"].values() for c in cs]
        out["nine_vocab"] = {"model_caption_in_vocab": sum(all(w in vocab for w in c.split()) for c in allc) / max(1, len(allc)), "n_model": len(allc),
                             "rules_raw_caption_in_vocab": sum(all(w in vocab for w in c.split()) for c in rawc) / max(1, len(rawc)), "n_rules": len(rawc)}
    json.dump(out, open(f"{a.out}/scores.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k not in ("surround30_rows", "nine")}, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("model_or_out"); ap.add_argument("out", nargs="?")
    ap.add_argument("--sets", default="test,test_story,surround30,nine,stress"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "gen":
        a.model = a.model_or_out; cmd_gen(a)
    else:
        a.out = a.model_or_out; cmd_score(a)
