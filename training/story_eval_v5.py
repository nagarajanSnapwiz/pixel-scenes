"""Beat / story scorer for SPEC v5 story outputs against the hand-checked gold (data/story_v5/test_gold.jsonl).

Every system is first normalised to a *story struct*:
    {"objs": [{"id", "caption", "words"}],             union over scenes (first declaration of an id wins)
     "beats": [{"who": [ids], "motion", "patient": [ids], "rel", "target": [ids], "verb", "s", "sync", "text", "order"}],
     "n_scenes": int, "valid": bool | None}
- v5 text (model output, luna draft, gold): `from_v5_text` (lenient line parser: a bad line is skipped, the rest still counts).
- animal-rigs parser IR: `from_parser_ir` (verb / rel mapping table PARSER_DO / prop rels below).

Scoring is per STORY (not per sentence): predicted obj ids are mapped to gold obj ids first (Hungarian head-noun-lemma match,
eval_lib.match_objs; parser species ids by species / alias match, see map_parser_ids), unmatched predicted ids stay unmatched
(never a hit).  Then, over the whole story, the multiset of beat keys is intersected with the gold multiset:
    K1  (who, motion)                                  who = set of actor ids
    K2  (who, motion, rel, target)                     rel None when absent, target = set
    KV  (who, verb)                                    the open-verb lemma (the story's own verb, e.g. "creep", "run off")
micro P / R / F1 over all stories.  Aligned pairs = K1 matches, paired in narration order within each key; on those pairs:
    rel_target_acc   rel and target agree
    verb_acc         verb string equal
    sync_acc         `&` flag agrees; also sync P / R of `&` over aligned pairs
    speech_acc       text-present agrees, on aligned say / think pairs; speech_text_P/R over aligned pairs
    s_acc            sentence index agrees
order_lcs: LCS of the K1 sequences (narration order) / max(len) per story, averaged.
Per-sentence agreement (secondary): for each story sentence sN, the K1 multiset of gold beats with s=N vs predicted beats with s=N;
micro F1 over (story, sentence) cells, and the share of sentences whose multisets are identical.
Cast caption quality: gold cast = objs that appear as a beat actor; cast_R = share of the cast matched by a predicted obj,
cap_exact = share of the cast whose matched predicted caption is identical, cap_wordF1 = mean word-set F1 of the matched caption
(0 when unmatched).
Parser coverage (when alias / species are given, for every system): share of gold beats with at least one actor whose caption head noun (alias-mapped) is not a parser species;
repr_*_R = recall of K1 / K2 restricted to the gold beats whose actors are all parser species (the parser's home turf).
"""
import collections, json, re
import numpy as np
from scipy.optimize import linear_sum_assignment
import v5_common  # noqa: F401
from eval_lib import match_objs, lemma, prf
from validate import head_noun
from validate_v5 import parse_beat, split_scenes

OBJ_RE = re.compile(r"^obj ([a-z][a-z0-9_]*): (.+?)(?: x\d+)?(?: \[[a-z]+\])?(?: ~[a-z]+)?$")
SPEECH = {"say", "think"}


# --------------------------------------------------------------------------------------------- normalisation
def from_v5_text(text):
    objs, seen, beats, n = [], set(), [], 0
    text = (text or "").strip()
    if not text or text == "none":
        return {"objs": [], "beats": [], "n_scenes": 0}
    for _, lines in split_scenes(text):
        n += 1
        for _, l in lines:
            m = OBJ_RE.match(l)
            if m and m.group(1) not in seen:
                seen.add(m.group(1)); cap = m.group(2).strip()
                objs.append({"id": m.group(1), "caption": cap, "words": cap.split()})
            elif l.startswith("beat "):
                b = parse_beat(l)
                if b:
                    b["order"] = len(beats); beats.append(b)
    return {"objs": objs, "beats": beats, "n_scenes": n}


# animal-rigs parser -> v5.  Parser `do` -> v5 motion (the parser has 14 gaits / poses + say / think).
PARSER_DO = {"stand": "stand", "sit": "sit", "lie": "lie", "crouch": "crouch", "bow": "crouch", "graze": "eat", "rear": "rear",
             "alert": "alert", "walk": "walk", "gallop": "run", "trot": "run", "bound": "hop", "jump": "jump", "turn": "turn",
             "say": "say", "think": "think"}
# parser rel (between animals) -> v5 rel.  `exit` without a target -> v5 motion `exit` (SPEC: leaving the scene is a motion);
# `exit` with a target (running off from a threat) -> rel flee; `meet` -> toward; speech `to` -> at.
PARSER_REL = {"toward": "toward", "chase": "chase", "away": "away", "follow": "follow", "at": "at", "to": "at", "meet": "toward"}
LOCO = {"walk", "run", "hop", "jump", "sneak", "fly", "swim", "climb"}


def _parser_prop_rel(prel, motion):
    # parser prop rels are behind / at / on.  behind (hide behind / in a bush) -> to; on -> on; at -> to when travelling, else at
    if prel == "on":
        return "on"
    if prel == "behind":
        return "to"
    return "to" if motion in LOCO else "at"


def from_parser_ir(ir, sent_map):
    """sent_map: parser sentence index -> v5 sentence index.  Props become objs "prop_<kind>" with caption = kind."""
    objs, seen, beats = [], set(), []
    for sc in ir.get("scenes", []):
        for c in sc.get("cast", []):
            if c["id"] not in seen:
                seen.add(c["id"]); objs.append({"id": c["id"], "caption": c["species"], "words": [c["species"]], "species": c["species"]})
        for b in sc.get("beats", []):
            if b.get("do") in (None, "none"):
                continue
            motion = PARSER_DO.get(b["do"], "other")
            rel, target = None, []
            r = b.get("rel")
            if r == "exit":
                if b.get("target"):
                    rel, target = "flee", list(b["target"])
                else:
                    motion = "exit"
            elif r:
                rel, target = PARSER_REL.get(r, r), list(b.get("target") or [])
            if b.get("prop") and rel is None:
                kind = b["prop"]["kind"]; pid = f"prop_{kind}"
                if pid not in seen:
                    seen.add(pid); objs.append({"id": pid, "caption": kind, "words": [kind], "prop": kind})
                rel, target = _parser_prop_rel(b["prop"]["rel"], motion), [pid]
            beats.append({"who": list(b["who"]), "motion": motion, "patient": [], "rel": rel, "target": target, "verb": None,
                          "s": sent_map.get(b.get("s"), -1), "sync": b.get("sync") == "with", "text": b.get("text"), "order": len(beats),
                          "parser_do": b["do"]})
    return {"objs": objs, "beats": beats, "n_scenes": len(ir.get("scenes", []))}


def parser_sentence_map(ir, v5_sents):
    """parser sentence i -> v5 sentence index by word overlap (the parser uses spaCy sentences; quotes are masked as zqNqz)."""
    W = lambda s: set(re.findall(r"[a-z]+", s.lower())) - {"zq", "qz"}
    vs = [W(s) for s in v5_sents]
    out = {}
    for se in ir.get("sentences", []):
        w = W(re.sub(r"zq\d+qz", " ", se["text"]))
        out[se["i"]] = max(range(len(vs)), key=lambda k: (len(w & vs[k]) / (len(w) or 1), -abs(k - se["i"]))) if vs else se["i"]
    return out


# --------------------------------------------------------------------------------------------- id mapping
def map_ids(gold, pred):
    """pred id -> gold id via head-noun matching (eval_lib.match_objs)"""
    m = match_objs(gold["objs"], pred["objs"])
    return {pred["objs"][j]["id"]: gold["objs"][i]["id"] for i, j in m}


def gold_species(o, alias, species):
    h = lemma(head_noun(o["words"]))
    sp = alias.get(h, h)
    return sp if sp in species else None


def map_parser_ids(gold, pred, alias, species, props):
    """parser cast id -> gold id: same species (gold caption head noun through the parser's alias table).  Several parser ids of one
    species (a group split into individuals) all map to the gold obj when gold has one obj of that species; otherwise paired in order.
    Prop pseudo-objs map to the gold obj whose head noun is that prop kind (parser PROP table)."""
    out = {}
    by_sp = collections.defaultdict(list)
    for o in gold["objs"]:
        sp = gold_species(o, alias, species)
        if sp:
            by_sp[sp].append(o["id"])
    pk = collections.defaultdict(list)
    for o in gold["objs"]:
        h = lemma(head_noun(o["words"]))
        k = props.get(h) or props.get(o["words"][-1])
        if k:
            pk[k].append(o["id"])
    cnt = collections.Counter()
    for o in pred["objs"]:
        if "prop" in o:
            if pk.get(o["prop"]):
                out[o["id"]] = pk[o["prop"]][0]
            continue
        g = by_sp.get(o["species"], [])
        if not g:
            continue
        k = cnt[o["species"]]; cnt[o["species"]] += 1
        out[o["id"]] = g[0] if len(g) == 1 else (g[k] if k < len(g) else None)
        if out[o["id"]] is None:
            del out[o["id"]]
    return out


def remap(pred, idmap):
    f = lambda ids: sorted({idmap.get(x, "?" + x) for x in ids})
    beats = [{**b, "who": f(b["who"]), "patient": f(b["patient"]), "target": f(b["target"])} for b in pred["beats"]]
    return {**pred, "beats": beats}


# --------------------------------------------------------------------------------------------- keys / matching
K1 = lambda b: (tuple(sorted(b["who"])), b["motion"])
K2 = lambda b: (tuple(sorted(b["who"])), b["motion"], b["rel"], tuple(sorted(b["target"])))
KV = lambda b: (tuple(sorted(b["who"])), b["verb"])


def ms_hits(G, P, key):
    cg, cp = collections.Counter(map(key, G)), collections.Counter(map(key, P))
    return sum((cg & cp).values())


def align(G, P):
    """K1 pairs, in narration order within each key"""
    bg, bp = collections.defaultdict(list), collections.defaultdict(list)
    for b in sorted(G, key=lambda b: (b["s"], b["order"])):
        bg[K1(b)].append(b)
    for b in sorted(P, key=lambda b: (b["s"], b["order"])):
        bp[K1(b)].append(b)
    return [(g, p) for k in bg for g, p in zip(bg[k], bp.get(k, []))]


def lcs_len(a, b):
    D = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) - 1, -1, -1):
        for j in range(len(b) - 1, -1, -1):
            D[i][j] = D[i + 1][j + 1] + 1 if a[i] == b[j] else max(D[i + 1][j], D[i][j + 1])
    return D[0][0]


def word_f1(a, b):
    a, b = set(a), set(b)
    if not a or not b:
        return 0.0
    i = len(a & b)
    return 0.0 if not i else 2 * i / (len(a) + len(b))


def score_story(gold, pred, idmap, n_sent, acc, alias=None, species=None):
    P = remap(pred, idmap)["beats"]; G = gold["beats"]
    acc["n"] += 1; acc["g"] += len(G); acc["p"] += len(P)
    acc["k1"] += ms_hits(G, P, K1); acc["k2"] += ms_hits(G, P, K2)
    if all(b.get("verb") is not None for b in P):
        acc["kv"] += ms_hits(G, P, KV); acc["kv_p"] += len(P)
    pairs = align(G, P)
    acc["pairs"] += len(pairs)
    for g, p in pairs:
        acc["rt_ok"] += (g["rel"], tuple(sorted(g["target"]))) == (p["rel"], tuple(sorted(p["target"])))
        acc["verb_ok"] += g["verb"] == p["verb"]
        acc["sync_ok"] += g["sync"] == p["sync"]
        acc["sync_tp"] += g["sync"] and p["sync"]; acc["sync_g"] += g["sync"]; acc["sync_p"] += p["sync"]
        acc["s_ok"] += g["s"] == p["s"]
        tg, tp_ = bool(g["text"]), bool(p["text"])
        acc["txt_tp"] += tg and tp_; acc["txt_g"] += tg; acc["txt_p"] += tp_
        if g["motion"] in SPEECH:
            acc["sp_n"] += 1; acc["sp_ok"] += tg == tp_
    ga = [K1(b) for b in sorted(G, key=lambda b: b["order"])]; pa = [K1(b) for b in sorted(P, key=lambda b: b["order"])]
    acc["lcs"] += lcs_len(ga, pa) / max(len(ga), len(pa), 1)
    # per sentence
    for s in range(n_sent):
        cg = collections.Counter(K1(b) for b in G if b["s"] == s); cp = collections.Counter(K1(b) for b in P if b["s"] == s)
        acc["ps_cells"] += 1; acc["ps_exact"] += cg == cp
        acc["ps_tp"] += sum((cg & cp).values()); acc["ps_g"] += sum(cg.values()); acc["ps_p"] += sum(cp.values())
    # cast captions
    cast = {x for b in G for x in b["who"]}
    gobj = {o["id"]: o for o in gold["objs"]}
    inv = {}
    for pid, gid in idmap.items():
        inv.setdefault(gid, pid)
    pobj = {o["id"]: o for o in pred["objs"]}
    for gid in cast:
        acc["cast_n"] += 1
        pid = inv.get(gid)
        if pid is None or pid not in pobj:
            continue
        acc["cast_m"] += 1
        acc["cap_exact"] += pobj[pid]["caption"] == gobj[gid]["caption"]
        acc["cap_wf1"] += word_f1(pobj[pid]["words"], gobj[gid]["words"])
    acc["scenes_ok"] += gold["n_scenes"] == pred["n_scenes"]
    # obj F1 over the story's union of objs
    acc["obj_tp"] += len(match_objs(gold["objs"], pred["objs"])); acc["obj_g"] += len(gold["objs"]); acc["obj_p"] += len(pred["objs"])
    if alias is not None:
        Gr = []
        for b in G:
            acc["cov_n"] += 1
            un = any(gold_species(gobj[x], alias, species) is None for x in b["who"] if x in gobj)
            acc["cov_unrep"] += un
            if not un:
                Gr.append(b)
        acc["repr_g"] += len(Gr); acc["repr_k1"] += ms_hits(Gr, P, K1); acc["repr_k2"] += ms_hits(Gr, P, K2)


def summarise(acc):
    r = lambda a, b: a / b if b else float("nan")
    out = {"n_stories": acc["n"], "gold_beats": acc["g"], "pred_beats": acc["p"]}
    for k, name in (("k1", "who_motion"), ("k2", "who_motion_rel_target")):
        p, rr, f = prf(acc[k], acc["p"] - acc[k], acc["g"] - acc[k])
        out[f"{name}_P"], out[f"{name}_R"], out[f"{name}_F1"] = p, rr, f
    if acc["kv_p"]:
        p, rr, f = prf(acc["kv"], acc["kv_p"] - acc["kv"], acc["g"] - acc["kv"])
        out["who_verb_P"], out["who_verb_R"], out["who_verb_F1"] = p, rr, f
    else:
        out["who_verb_P"] = out["who_verb_R"] = out["who_verb_F1"] = float("nan")
    out["aligned_pairs"] = acc["pairs"]
    out["rel_target_acc"] = r(acc["rt_ok"], acc["pairs"]); out["verb_acc"] = r(acc["verb_ok"], acc["pairs"])
    out["sync_acc"] = r(acc["sync_ok"], acc["pairs"]); out["sync_P"] = r(acc["sync_tp"], acc["sync_p"]); out["sync_R"] = r(acc["sync_tp"], acc["sync_g"])
    out["s_acc"] = r(acc["s_ok"], acc["pairs"])
    out["speech_acc"] = r(acc["sp_ok"], acc["sp_n"]); out["speech_n"] = acc["sp_n"]
    out["speech_text_P"] = r(acc["txt_tp"], acc["txt_p"]); out["speech_text_R"] = r(acc["txt_tp"], acc["txt_g"])
    out["order_lcs"] = r(acc["lcs"], acc["n"])
    p, rr, f = prf(acc["ps_tp"], acc["ps_p"] - acc["ps_tp"], acc["ps_g"] - acc["ps_tp"])
    out["per_sentence_F1"] = f; out["per_sentence_exact"] = r(acc["ps_exact"], acc["ps_cells"])
    out["cast_R"] = r(acc["cast_m"], acc["cast_n"]); out["cast_cap_exact"] = r(acc["cap_exact"], acc["cast_n"])
    out["cast_cap_wordF1"] = r(acc["cap_wf1"], acc["cast_n"])
    out["scene_count_acc"] = r(acc["scenes_ok"], acc["n"])
    out["obj_F1"] = prf(acc["obj_tp"], acc["obj_p"] - acc["obj_tp"], acc["obj_g"] - acc["obj_tp"])[2]
    if acc["cov_n"]:
        out["gold_beats_unrepresentable"] = r(acc["cov_unrep"], acc["cov_n"])
        out["repr_gold_beats"] = acc["repr_g"]
        out["repr_who_motion_R"] = r(acc["repr_k1"], acc["repr_g"]); out["repr_who_motion_rel_target_R"] = r(acc["repr_k2"], acc["repr_g"])
    return out


def parser_lexicon(motion_dir):
    import subprocess
    js = ("const fs=require('fs'),vm=require('vm');const c=vm.createContext({});vm.runInContext(fs.readFileSync(process.argv[1],'utf8'),c);"
          "const L=c.LEXICON;process.stdout.write(JSON.stringify({alias:L.SPECIES_ALIAS,species:L.SPECIES,prop:L.PROP}))")
    d = json.loads(subprocess.run(["node", "-e", js, f"{motion_dir}/js/lexicon.js"], capture_output=True, text=True, check=True).stdout)
    return d["alias"], set(d["species"]), d["prop"]
