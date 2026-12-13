"""Checkpoint selection for the v5 run: quick dev generation metric per epoch (MLX greedy, batched) on a fixed slice of sft_v5/valid
(the first 150 scene prompts + the first 60 stories in file order; gold = luna labels).
usage: dev_select_v5.py RUN_DIR [--prompts 150] [--stories 60]  -> RUN_DIR/dev_select.json
Score per epoch: prompts -> surround stripped, repair_v4, eval_lib_v4 obj F1 + rel F1 + layer F1 (the v4 selection score);
stories -> who_motion F1 and who_motion_rel_target F1 (story_eval_v5), v5 validity; surround -> ceiling accuracy vs gold on the prompts."""
import argparse, collections, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); PIX = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import v5_common, validate
validate._vocab_cache = v5_common.load_vocab()
from v5_common import split_sentences
from validate_v5 import validate as v5v
import story_eval_v5 as SE
from final_eval_v5 import strip_surround, surround_of, surround_metrics, PRIORS


def mlx_gen(base, adapter, texts, max_tokens, batch=16):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    model, tok = load(base)
    model.load_weights(list(mx.load(adapter).items()), strict=False); mx.eval(model.parameters())
    sysm = "Convert the scene description into a scene graph."
    order = sorted(range(len(texts)), key=lambda i: len(texts[i])); res = [None] * len(texts)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        prompts = [tok.encode(tok.apply_chat_template([{"role": "system", "content": sysm}, {"role": "user", "content": texts[i]}], add_generation_prompt=True, tokenize=False),
                              add_special_tokens=False) for i in idx]
        r = batch_generate(model, tok, prompts, max_tokens=max_tokens)
        for i, t in zip(idx, r.texts):
            res[i] = t.replace("<|im_end|>", "").strip()
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--prompts", type=int, default=150); ap.add_argument("--stories", type=int, default=60)
    a = ap.parse_args()
    from eval_lib_v4 import evaluate
    from repair_v4 import repair, load_priors
    priors = load_priors(PRIORS)
    cfg = __import__("yaml").safe_load(open(f"{a.run}/config.yaml"))
    rows = [json.loads(l)["messages"] for l in open(f"{PIX}/data/scene_graph/sft_v5/valid.jsonl")]
    is_story = lambda m: any(l.startswith("beat ") for l in m[2]["content"].splitlines())
    P = [m for m in rows if not is_story(m)][:a.prompts]; S = [m for m in rows if is_story(m)][:a.stories]
    out = {}
    for ck in sorted(glob.glob(f"{a.run}/adapters/0*_adapters.safetensors")):
        ep = os.path.basename(ck).split("_")[0]
        pp = mlx_gen(cfg["model"], ck, [m[1]["content"] for m in P], 400)
        sp = mlx_gen(cfg["model"], ck, [m[1]["content"] for m in S], 768)
        rep = [repair(strip_surround(p), priors=priors)[0] for p in pp]
        m = evaluate([{"source": "dev", "gold": strip_surround(g[2]["content"]), "pred": p} for g, p in zip(P, rep)])["ALL"]
        sur = surround_metrics([(surround_of(g[2]["content"])[0], surround_of(p)[0]) for g, p in zip(P, pp)])
        acc = collections.Counter(); valid = 0
        for g, p in zip(S, sp):
            n = len(split_sentences(g[1]["content"]))
            G, Pr = SE.from_v5_text(g[2]["content"]), SE.from_v5_text(p)
            SE.score_story(G, Pr, SE.map_ids(G, Pr), n, acc); valid += v5v(p, kind="story", n_sent=n).ok
        st = SE.summarise(acc)
        out[ep] = {"prompt_obj_F1": m["obj_F1"], "prompt_rel_F1": m["rel_F1"], "prompt_layer_F1": m["layer_F1"], "prompt_sum": m["obj_F1"] + m["rel_F1"] + m["layer_F1"],
                   "prompt_valid_raw": sum(v5v(p, kind="prompt").ok for p in pp) / len(pp), "surround_ceiling_acc": sur["ceiling_acc"], "surround_cap_in_vocab": sur["caption_in_vocab"],
                   "story_valid": valid / len(S), "story_who_motion_F1": st["who_motion_F1"], "story_k2_F1": st["who_motion_rel_target_F1"], "story_sync_acc": st["sync_acc"]}
        out[ep]["total"] = out[ep]["prompt_sum"] + out[ep]["story_who_motion_F1"] + out[ep]["story_k2_F1"]
        print(ep, json.dumps({k: round(v, 3) for k, v in out[ep].items()}), flush=True)
        json.dump(out, open(f"{a.run}/dev_select.json", "w"), indent=1)


if __name__ == "__main__":
    main()
