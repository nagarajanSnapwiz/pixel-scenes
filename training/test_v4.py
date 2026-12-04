"""Unit tests for the v4 tooling (validate_v4, repair_v4, constrained_v4 grammar, eval_lib_v4) with hand-written v4 examples.
Run:  .venv/bin/python test_v4.py      (also pytest-compatible)   -- tokenizer only, no model needed; the model smoke test is test_v4_model.py"""
import math, os, sys, traceback
from validate_v4 import validate, parse, to_text, canon_rel
from repair_v4 import repair, anim_prior, shape_prior
from eval_lib_v4 import evaluate, lenient, horizon_report

HERE = os.path.dirname(os.path.abspath(__file__))
PRIORS = {"anim": {"dog": "breathe", "dogs": "breathe", "tree": "sway", "flag": "sway", "boat": "bob", "campfire": "flicker", "fire": "flicker", "cat": "breathe"},
          "shape": {"mountains": "jagged", "mountain": "jagged", "hill": "rolling", "city": "blocky", "forest": "spiky"}}

GOOD = """setting: mountain camp | time: dusk | weather: clear
layer sky: orange sky
layer far: tall mountains ~jagged
layer ground: grass
obj tent: red tent [medium] ~none
obj fire: campfire [small] ~flicker
obj dog: brown dog x2 [tiny] ~breathe
rel tent on ground
rel fire near tent
rel dog faces fire
rel tent on far"""

# ---------------------------------------------------------------------------------------------- validate_v4
def test_validate_good():
    r = validate(GOOD)
    assert r.ok, r.errors
    assert [o["anim"] for o in r.parsed["objs"]] == ["none", "flicker", "breathe"]
    assert r.parsed["layers"][1] == {"role": "far", "words": ["tall", "mountains"], "shape": "jagged"}
    assert r.parsed["layers"][0]["shape"] is None
    assert to_text(r.parsed) == GOOD
    assert validate("none").ok


def codes(text):
    return {e["code"] for e in validate(text).errors}


def test_validate_errors():
    assert "anim_missing" in codes(GOOD.replace(" ~flicker", ""))
    assert "anim_bad" in codes(GOOD.replace("~flicker", "~dance"))
    assert "shape_missing" in codes(GOOD.replace(" ~jagged", ""))
    assert "shape_bad" in codes(GOOD.replace("~jagged", "~wavy"))
    assert "shape_forbidden" in codes(GOOD.replace("layer sky: orange sky", "layer sky: orange sky ~flat"))
    assert "rel_layer" in codes(GOOD.replace("rel dog faces fire", "rel dog faces ground"))      # faces is obj->obj only
    assert "rel_legacy" in codes(GOOD.replace("rel fire near tent", "rel fire right_of tent"))
    assert "rel_name" in codes(GOOD.replace("rel fire near tent", "rel fire beside tent"))
    assert "size_missing" in codes(GOOD.replace(" [small]", ""))
    assert "obj_id" in codes(GOOD.replace("obj fire:", "obj faces:"))


def test_canon_rel():
    assert canon_rel("a", "right_of", "b") == ("b", "left_of", "a")
    assert canon_rel("a", "in_front_of", "b") == ("b", "behind", "a")
    assert canon_rel("a", "on", "b") == ("a", "on", "b")


LAND = "setting: desert | time: dusk | weather: clear\nlayer sky: orange sky\nlayer far: red dune ~rolling\nlayer ground: sand"


def test_landscape_only_valid():
    r = validate(LAND)
    assert r.ok and r.parsed["objs"] == [] and to_text(r.parsed) == LAND, r.errors
    assert not validate("setting: x | time: day | weather: clear").ok                       # no layer, no obj: still invalid
    assert "no_objs" in codes("setting: x | time: day | weather: clear")


# ---------------------------------------------------------------------------------------------- repair_v4
def rep(text):
    return repair(text, priors=PRIORS)


def test_repair_good_unchanged():
    t, rp = rep(GOOD)
    assert t == GOOD and not rp


def test_repair_fills_anim_from_priors():
    t, rp = rep("setting: yard | time: day | weather: clear\nobj dog: brown dog [small]\nobj tree: oak tree [large]\nobj car: red car [medium]\nobj boat: boat [medium]")
    assert [l.split("~")[1] for l in t.split("\n")[1:]] == ["breathe", "sway", "none", "bob"], t
    assert sum(r["code"] == "anim_fill" for r in rp) == 4
    assert validate(t).ok


def test_repair_plural_and_invalid_anim():
    t, _ = rep("setting: none | time: day | weather: clear\nobj dog: two dog [small] ~wiggle")
    assert t.endswith("~breathe"), t
    assert anim_prior(["trees"], PRIORS) == "sway" and anim_prior(["boats"], PRIORS) == "bob"      # plural fallback


def test_repair_far_shape():
    base = "setting: none | time: day | weather: clear\nlayer far: {}\nobj dog: dog [small] ~breathe"
    assert "layer far: tall mountains ~jagged" in rep(base.format("tall mountains"))[0]       # prior of last word
    assert "layer far: green hill ~rolling" in rep(base.format("green hill ~wavy"))[0]       # invalid -> prior
    assert "layer far: red rock ~rolling" in rep(base.format("red rock"))[0]                  # unknown -> default rolling
    assert "layer far: forest ~spiky" in rep(base.format("forest"))[0]
    assert "~flat" in rep(base.format("tall mountains ~flat"))[0] and "~jagged" not in rep(base.format("tall mountains ~flat"))[0]   # valid kept


def test_repair_strip_shape_non_far():
    t, rp = rep("setting: none | time: day | weather: clear\nlayer sky: blue sky ~flat\nobj dog: dog [small] ~breathe")
    assert "layer sky: blue sky\n" in t and any(r["code"] == "shape_strip" for r in rp)


def test_repair_legacy_relations():
    src = "setting: none | time: day | weather: clear\nobj dog: dog [small] ~breathe\nobj cat: cat [tiny] ~breathe\nobj tree: tree [large] ~sway\nrel dog right_of cat\nrel cat in_front_of tree\nrel dog right of tree"
    t, rp = rep(src)
    assert t.split("\n")[-3:] == ["rel cat left_of dog", "rel tree behind cat", "rel tree left_of dog"], t
    assert sum(r["code"] == "rel_canon" for r in rp) == 3
    assert validate(t).ok


def test_repair_faces_layer_target_dropped():
    src = "setting: none | time: day | weather: clear\nlayer ground: grass\nobj dog: dog [small] ~breathe\nobj cat: cat [tiny] ~breathe\nrel dog faces ground\nrel dog faces cat\nrel dog right_of ground"
    t, rp = rep(src)
    assert t.split("\n")[-1] == "rel dog faces cat" and "ground" not in t.split("\n")[-1] and len([l for l in t.split("\n") if l.startswith("rel")]) == 1, t


def test_repair_misc_v3_rules_still_apply():
    t, _ = rep("```\nSETTING: Field | time: noon | weather: windy\nobj Dog: unicornzzz dog x12 [giant] ~breathe\nobj grass: green grass [tiny] ~sway\nrel Dog on grass\n```")
    assert validate(t).ok, (t, validate(t).errors)
    assert "x9" in t and "[small]" in t and "unicornzzz" not in t
    assert "layer ground: green grass" in t and "rel dog on ground" in t


def test_repair_idempotent_and_valid():
    for src in [GOOD, "obj a: dog\nobj b: tree [large]\nrel a right_of b\nlayer far: mountains", "garbage", "none", "setting: x | time: night | weather: fog\nobj sun: yellow sun [huge] ~flicker"]:
        t, _ = rep(src)
        assert validate(t).ok or any(e["code"] == "worn_obj" for e in validate(t).errors), (src, t, validate(t).errors)
        t2, rp2 = rep(t)
        assert t2 == t and not rp2, (src, t, t2)


def test_repair_landscape_only_kept():
    t, rp = rep(LAND)
    assert t == LAND and not rp
    t, rp = rep("setting: sea | time: day | weather: clear\nlayer sky: blue sky\nrel a on sky")
    assert t == "setting: sea | time: day | weather: clear\nlayer sky: blue sky" and validate(t).ok          # dangling rel dropped, scene kept
    t, rp = rep("setting: none | time: day | weather: clear\nobj sea: blue sea [huge] ~none")                # backdrop-only obj -> layer, 0 objs
    assert t == "setting: none | time: day | weather: clear\nlayer water: blue sea", t
    t, _ = rep("setting: none | time: day | weather: clear\nobj qzxv: qzxv [small] ~none")                    # nothing survives
    assert t == "none"
    t, _ = rep("setting: x | time: day | weather: clear\nlayer far: hill\nobj qzxv: qzxv [small] ~none")
    assert t == "setting: x | time: day | weather: clear\nlayer far: hill ~rolling", t


def test_priors_helpers():
    assert anim_prior(["front-view", "brown", "dog", "with", "hat"], PRIORS) == "breathe"      # head noun, not the last word
    assert anim_prior(["rock"], PRIORS) == "none"
    assert shape_prior(["tall", "mountains"], PRIORS) == "jagged" and shape_prior(["x"], PRIORS) == "rolling"


# ---------------------------------------------------------------------------------------------- constrained_v4 grammar (tokenizer only)
_T = {}


def tables(fmt="v4"):
    if fmt not in _T:
        from transformers import AutoTokenizer
        from constrained_v4 import build_tables
        d = os.path.join(HERE, "runs", "smollm2-scene-v3r")
        _T[fmt] = (build_tables(d, fmt=fmt), AutoTokenizer.from_pretrained(d))
    return _T[fmt]


def teacher_force(text, fmt="v4"):
    T, tok = tables(fmt)
    ids = tok.encode(text + "<|im_end|>", add_special_tokens=False)
    st = T.INIT
    for i, t in enumerate(ids):
        if t not in set(T.allowed(st).tolist()):
            return i, tok.decode(ids[:i]), tok.decode([t])
        st = T.advance(st, t)
    return None


def test_grammar_accepts_valid_v4():
    assert teacher_force(GOOD) is None
    assert teacher_force("none") is None
    assert teacher_force("setting: sea | time: night | weather: storm\nlayer water: dark sea\nobj ship: old ship x3 [large] ~bob\nrel ship on water") is None
    assert teacher_force("setting: x | time: day | weather: clear\nobj a: front-view knight [small] ~patrol\nobj b: cat [tiny] ~breathe\nrel a faces b\nrel b near a") is None
    assert teacher_force("setting: x | time: day | weather: clear\nobj a: cat x2 [tiny] ~none") is None       # EOS right after the anim
    # landscape-only: EOS after any complete layer line, but not before one exists
    assert teacher_force(LAND) is None
    assert teacher_force("setting: x | time: day | weather: clear\nlayer sky: blue sky") is None
    assert teacher_force("setting: x | time: day | weather: clear\nlayer far: hill ~rolling\n") is None
    assert teacher_force("setting: x | time: day | weather: clear") is not None
    assert teacher_force("setting: x | time: day | weather: clear\nlayer far: hill") is not None              # far without shape can not end
    assert teacher_force("setting: x | time: day | weather: clear\nlayer sky: blue sky\nrel a on sky") is not None   # no rels without objs
    assert teacher_force("setting: x | time: day | weather: clear\nlayer sky: blue sky\nobj a: cat [tiny] ~none") is None


def test_grammar_rejects_invalid_v4():
    assert teacher_force(GOOD.replace(" ~jagged", "")) is not None                                              # far needs ~shape
    assert teacher_force(GOOD.replace("layer sky: orange sky", "layer sky: orange sky ~flat")) is not None        # ~shape only on far
    assert teacher_force(GOOD.replace("rel dog faces fire", "rel dog faces ground")) is not None               # faces: obj only
    assert teacher_force(GOOD.replace("~jagged", "~wavy")) is not None
    assert teacher_force(GOOD.replace("[small] ~flicker", "[small]")) is not None                               # missing anim: newline/EOS not allowed after ]
    assert teacher_force(GOOD.replace("~flicker", "~dance")) is not None
    assert teacher_force(GOOD.replace("rel fire near tent", "rel fire right_of tent")) is not None            # legacy relation
    assert teacher_force(GOOD.replace("rel fire near tent", "rel fire in_front_of tent")) is not None
    assert teacher_force(GOOD.replace("layer far: tall mountains ~jagged", "layer far: tall mountains\nlayer far: x")) is not None


def allowed_strs(prefix, fmt="v4"):
    T, tok = tables(fmt)
    st = T.INIT
    for t in tok.encode(prefix, add_special_tokens=False):
        st = T.advance(st, t)
        assert st is not None, prefix
    return {tok.decode([t]) for t in T.allowed(st).tolist()}, T.eos_ok(st)


def test_grammar_local_choices():
    s, eos = allowed_strs("setting: x | time: day | weather: clear\nobj a: cat [tiny]")
    assert s <= {" ", " ~"} and " ~" in s and not eos                          # after the size only ` ~` (possibly split as ` ` + `~`)
    s, eos = allowed_strs("setting: x | time: day | weather: clear\nobj a: cat [tiny] ~")
    for a in ("none", "breathe", "sway", "bob", "flicker", "patrol"):          # words may be split over tokens: check by teacher forcing
        assert teacher_force("setting: x | time: day | weather: clear\nobj a: cat [tiny] ~" + a) is None, a
    assert teacher_force("setting: x | time: day | weather: clear\nobj a: cat [tiny] ~nope") is not None
    s, eos = allowed_strs("setting: x | time: day | weather: clear\nobj a: cat [tiny] ~none")
    assert eos and "\n" in s
    s, _ = allowed_strs("setting: x | time: day | weather: clear\nlayer far: mountains")
    assert "\n" not in s and " ~" in s                                          # far must continue with a shape
    s, _ = allowed_strs("setting: x | time: day | weather: clear\nlayer sky: blue sky")
    assert " ~" not in s and "\n" in s
    s, _ = allowed_strs("setting: x | time: day | weather: clear\nlayer far: mountains ~")
    for a in ("jagged", "rolling", "blocky", "spiky", "flat"):
        assert teacher_force("setting: x | time: day | weather: clear\nlayer far: mountains ~" + a + "\nobj a: cat [tiny] ~none") is None, a
    assert "none" not in s
    # relations: the 12 v4 relations are accepted (obj targets), layer targets only for on/in/above/under/near (`far` included), faces obj-only
    pre = "setting: x | time: day | weather: clear\nlayer ground: grass\nlayer far: hill ~rolling\nobj a: cat [tiny] ~breathe\nobj b: dog [small] ~breathe\n"
    for r in ("on", "in", "hang", "under", "above", "next_to", "left_of", "behind", "near", "hold", "ride", "faces"):
        assert teacher_force(pre + f"rel a {r} b") is None, r
    for r in ("on", "in", "above", "under", "near"):
        assert teacher_force(pre + f"rel a {r} far") is None and teacher_force(pre + f"rel a {r} ground") is None, r
    for r in ("hang", "next_to", "left_of", "behind", "hold", "ride", "faces"):
        assert teacher_force(pre + f"rel a {r} far") is not None and teacher_force(pre + f"rel a {r} ground") is not None, r
    for r in ("right_of", "in_front_of"):
        assert teacher_force(pre + f"rel a {r} b") is not None, r


def test_grammar_v3_mode_unchanged():
    # fmt="v3": no ~anim; the old relation names; far without shape
    assert teacher_force("setting: x | time: day | weather: clear\nlayer far: hill\nobj a: cat [tiny]\nrel a in_front_of far".replace("rel a in_front_of far", "rel a on far"), "v3") is None
    assert teacher_force("setting: x | time: day | weather: clear\nobj a: cat [tiny] ~none", "v3") is not None


def test_prefix_helpers():
    T, tok = tables()
    st = T.INIT
    for t in tok.encode("setting: x | time: day | weather: clear\nobj a: fishing", add_special_tokens=False):
        st = T.advance(st, t)
    assert T.is_complete_word(st)
    cont, end = T.split_allowed(st)
    assert len(end)
    for t in end:                                   # an ending token never continues the same word
        ns = T.advance(st, int(t))
        assert ns is None or not (ns[0] == "W" and ns[3] >= 0 and T.words_started(ns) == T.words_started(st))
    for t in cont:                                  # a continuing token stays inside the same word
        ns = T.advance(st, int(t))
        assert ns[0] == "W" and ns[3] >= 0 and T.words_started(ns) == T.words_started(st)
    # a token beginning an incomplete word prefix
    first = tok.encode(" shac", add_special_tokens=False)
    st0 = st
    for t in tok.encode(" ", add_special_tokens=False):
        st0 = T.advance(st0, t)
    ids = [i for i in range(len(T.tokstr)) if T.tokstr[i] == "sh"]
    assert ids and T.begins_word(st0, ids[0]) is not None and T.is_incomplete_prefix(T.begins_word(st0, ids[0]))


# ---------------------------------------------------------------------------------------------- eval_lib_v4
GOLD = GOOD
PRED_PERFECT = GOOD


def ev(rows):
    return evaluate([{"source": "s", "gold": g, "pred": p} for g, p in rows])["ALL"]


def close(a, b):
    return abs(a - b) < 1e-9


def test_eval_perfect():
    m = ev([(GOLD, PRED_PERFECT)])
    for k in ("valid", "obj_F1", "anim_acc", "far_F1", "far_shape_acc", "faces_R", "faces_P", "onfar_R", "onfar_P", "rel_F1", "layer_F1", "size_acc"):
        assert close(m[k], 1.0), (k, m[k])
    assert m["n_faces_gold"] == 1 and m["n_onfar_gold"] == 1


def test_eval_anim_far_shape_faces():
    pred = GOOD.replace("~flicker", "~none").replace("~jagged", "~rolling").replace("rel dog faces fire", "rel dog near fire").replace("rel tent on far", "rel tent on ground")
    m = ev([(GOLD, pred)])
    assert close(m["anim_acc"], 2 / 3)
    assert m["far_P"] == 1.0 and m["far_R"] == 1.0 and m["far_shape_acc"] == 0.0 and m["far_shape_n"] == 1
    assert m["faces_R"] == 0.0 and m["onfar_R"] == 0.0 and m["onfar_P"] == 0.0
    # anim `none`: predicted none for 2 objs (tent, fire); gold none only tent -> P = 1/2, R = 1/1
    assert close(m["anim_none_P"], 0.5) and close(m["anim_none_R"], 1.0)
    assert close(m["anim_cls"]["breathe"]["R"], 1.0) and m["anim_cls"]["flicker"]["R"] == 0.0


def test_eval_far_presence():
    no_far = GOOD.replace("layer far: tall mountains ~jagged\n", "").replace("rel tent on far\n", "").replace("\nrel tent on far", "")
    m = ev([(GOLD, no_far)])
    assert m["far_R"] == 0.0 and m["far_fn"] if False else m["far_R"] == 0.0
    extra = ev([(no_far, GOLD)])
    assert extra["far_P"] == 0.0 and extra["far_R"] == 0.0     # gold has none: no tp, 1 fp, 0 fn -> R defined as 0


def test_eval_legacy_rel_canonicalised_but_not_valid():
    pred = GOOD.replace("rel fire near tent", "rel tent right_of fire")
    m = ev([("setting: x | time: day | weather: clear\nobj tent: red tent [medium] ~none\nobj fire: campfire [small] ~flicker\nrel fire left_of tent", "setting: x | time: day | weather: clear\nobj tent: red tent [medium] ~none\nobj fire: campfire [small] ~flicker\nrel tent right_of fire")])
    assert m["valid"] == 0.0 and close(m["rel_F1"], 1.0) and close(m["legacy_rel_rate"], 1.0)


def test_eval_missing_anim_is_structural_failure_and_none_item():
    bad = GOOD.replace(" ~flicker", "")
    m = ev([(GOLD, bad)])
    assert m["valid"] == 0.0 and m["parse_ok"] == 0.0 and m["obj_F1"] == 0.0
    m = ev([("none", "none"), (GOLD, "none")])
    assert m["none_P"] == 0.5 and m["none_R"] == 1.0 and m["n"] == 2 and m["obj_R"] == 0.0


def test_eval_landscape_only():
    m = ev([(LAND, LAND)])
    assert m["obj_F1"] == 1.0 and m["cap_F1"] == 1.0 and m["layer_F1"] == 1.0 and m["far_F1"] == 1.0 and m["landscape_n"] == 1 and m["landscape_ok"] == 1.0 and m["valid"] == 1.0
    m = ev([(LAND, LAND + "\nobj a: cat [tiny] ~breathe")])                        # predicted a spurious obj
    assert m["obj_F1"] == 0.0 and m["landscape_ok"] == 0.0
    m = ev([(LAND, LAND), (GOLD, GOLD)])
    assert m["obj_F1"] == 1.0 and m["landscape_n"] == 1


def test_horizon_report():
    rows = [{"input": "mountains at sunset", "pred": GOOD, "gold": GOOD},
            {"input": "a dog", "pred": "setting: x | time: day | weather: clear\nobj dog: dog [small] ~breathe", "gold": GOOD}]
    r = horizon_report(rows)
    assert r["n"] == 2 and close(r["far_rate"], 0.5) and r["shape_dist"] == {"jagged": 1} and r["far_with_on_far_rel"] == 1.0
    assert r["vs_gold"]["far_R"] == 0.5 and r["vs_gold"]["far_shape_acc"] == 1.0
    assert horizon_report([{"input": "x", "pred": GOOD}])["far_rate"] == 1.0


if __name__ == "__main__":
    fails = 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        try:
            f(); print("ok  ", n)
        except Exception:
            fails += 1; print("FAIL", n); traceback.print_exc()
    print(f"{len(tests) - fails}/{len(tests)} passed")
    sys.exit(1 if fails else 0)
