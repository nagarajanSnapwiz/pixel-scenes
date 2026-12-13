"""Score test_story (100 hand-checked gold stories) for: v5 model predictions, luna's raw drafts (teacher reference), the animal-rigs parser.
usage: run_story_eval_v5.py OUT.json [--pred NAME=preds.jsonl ...] [--parser parser_ir.json]
preds.jsonl rows: {"sid" | "input", "pred"} (pred = raw v5 text).  Also reports validate_v5 validity for v5-text systems."""
import argparse, collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v5_common, validate
validate._vocab_cache = v5_common.load_vocab()
from v5_common import split_sentences, read_jsonl
from validate_v5 import validate as v5_validate
import story_eval_v5 as SE

GOLD = f"{v5_common.STORY}test_gold.jsonl"
MOTION = os.path.expanduser("~/experiments/animal-rigs/motion")


def run_v5(rows, preds):
    alias, species, _ = SE.parser_lexicon(MOTION)
    acc = collections.Counter(); valid = 0; per = []
    for r in rows:
        g = SE.from_v5_text(r["output"]); p = SE.from_v5_text(preds[r["sid"]])
        n = len(split_sentences(r["input"]))
        valid += v5_validate(preds[r["sid"]], kind="story", n_sent=n).ok
        a1 = collections.Counter()
        SE.score_story(g, p, SE.map_ids(g, p), n, acc, alias, species); SE.score_story(g, p, SE.map_ids(g, p), n, a1, alias, species)
        per.append({"sid": r["sid"], **{k: v for k, v in SE.summarise(a1).items() if k in ("who_motion_F1", "who_motion_rel_target_F1")}})
    s = SE.summarise(acc); s["valid"] = valid / len(rows)
    return s, per


def run_parser(rows, irs):
    alias, species, props = SE.parser_lexicon(MOTION)
    acc = collections.Counter(); per = []
    for r in rows:
        g = SE.from_v5_text(r["output"]); sents = split_sentences(r["input"])
        ir = irs[r["sid"]]["ir"]
        p = SE.from_parser_ir(ir, SE.parser_sentence_map(ir, sents))
        idm = SE.map_parser_ids(g, p, alias, species, props)
        a1 = collections.Counter()
        SE.score_story(g, p, idm, len(sents), acc, alias, species); SE.score_story(g, p, idm, len(sents), a1, alias, species)
        per.append({"sid": r["sid"], **{k: v for k, v in SE.summarise(a1).items() if k in ("who_motion_F1", "who_motion_rel_target_F1")}})
    return SE.summarise(acc), per


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--pred", action="append", default=[]); ap.add_argument("--parser")
    a = ap.parse_args()
    rows = read_jsonl(GOLD)
    res = {}
    res["gold_vs_gold"], _ = run_v5(rows, {r["sid"]: r["output"] for r in rows})
    res["luna_draft"], per_d = run_v5(rows, {r["sid"]: r["draft"] for r in rows})
    per_all = {"luna_draft": per_d}
    for spec in a.pred:
        name, path = spec.split("=", 1)
        pr = read_jsonl(path)
        by_in = {x.get("input"): x["pred"] for x in pr}; by_sid = {x.get("sid"): x["pred"] for x in pr if x.get("sid")}
        preds = {r["sid"]: by_sid.get(r["sid"], by_in.get(r["input"], "")) for r in rows}
        res[name], per_all[name] = run_v5(rows, preds)
    if a.parser:
        res["parser"], per_all["parser"] = run_parser(rows, json.load(open(a.parser)))
    json.dump({"summary": res, "per_story": per_all}, open(a.out, "w"), indent=1)
    keys = ["valid", "gold_beats", "pred_beats", "who_motion_P", "who_motion_R", "who_motion_F1", "who_motion_rel_target_F1", "who_verb_F1",
            "rel_target_acc", "verb_acc", "sync_acc", "sync_P", "sync_R", "speech_acc", "speech_n", "s_acc", "order_lcs", "per_sentence_F1",
            "per_sentence_exact", "cast_R", "cast_cap_exact", "cast_cap_wordF1", "obj_F1", "scene_count_acc", "gold_beats_unrepresentable", "repr_gold_beats", "repr_who_motion_R", "repr_who_motion_rel_target_R"]
    names = list(res)
    print("| metric | " + " | ".join(names) + " |"); print("|---" * (len(names) + 1) + "|")
    for k in keys:
        cells = []
        for n in names:
            v = res[n].get(k)
            cells.append("-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)))
        print(f"| {k} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
