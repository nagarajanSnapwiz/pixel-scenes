"""Deterministic validator + parser for the scene-graph format in SPEC.md (v4; SPEC_v3.md is v3).

    validate(text)               # SPEC v3 (default, unchanged)
    validate(text, version=4)    # SPEC v4: ~anim on every obj, ~shape on `layer far`, `faces`, no right_of / in_front_of
    python validate.py --v4 < scene.txt

    from validate import validate, parse, to_text, load_vocab
    res = validate(text)            # Result(ok, parsed, errors, oov)
    parsed = parse(text)            # dict for compiler / eval; raises ValueError if the text is not valid

Parsed dict:
    {"none": bool, "setting": str|None, "time": str, "weather": str,
     "layers": [{"role", "words": [..]}], "objs": [{"id", "caption", "words", "view", "count"}],
     "rels": [{"a", "rel", "b"}]}
    version=4 adds objs[i]["anim"] and layers[i]["shape"].

Error dict: {"code", "msg", "line" (1-based or None), "word" (OOV only), "where" (OOV only)}.
Choices where SPEC.md is silent are marked  # SPEC-AMBIGUITY.
"""
import json, os, re
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
VOCAB_PATH = os.path.abspath(os.path.join(HERE, "..", "..", "data/caption_corpora/raw/mini-pixel-art/vocab.json"))

TIMES = ("day", "night", "dawn", "dusk")
WEATHERS = ("clear", "rain", "snow", "fog", "storm")
ROLES = ("sky", "far", "water", "ground", "wall", "floor")
RELATIONS = ("on", "in", "hang", "under", "above", "next_to", "left_of", "right_of", "behind",
             "in_front_of", "near", "hold", "ride")
RELATIONS_V4 = ("on", "in", "hang", "under", "above", "next_to", "left_of", "behind", "near", "hold", "ride", "faces")
LEGACY_DIR = {"right_of": "left_of", "in_front_of": "behind"}   # v4 canonical direction: rewritten, never present in labels
ANIMS = ("none", "breathe", "sway", "bob", "flicker", "patrol")  # v4
SHAPES = ("jagged", "rolling", "blocky", "spiky", "flat")          # v4, far layer only
SIZES = ("tiny", "small", "medium", "large", "huge")   # SPEC v3: required size class on every obj
VIEWS = ("front-view", "side-view", "top-down", "three-quarter-view")
MAX_OBJS = 8
CAP_MIN_WORDS, CAP_MAX_WORDS = 1, 5   # SPEC-AMBIGUITY: view word counts toward the 5 words; layers use the same bounds
COUNT_MIN, COUNT_MAX = 2, 9
SETTING_MAX_WORDS = 3
ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,11}$")   # SPEC v2: lowercase [a-z][a-z0-9_]{0,11}
LAYER_MAX_WORDS = 3                              # SPEC v2: layer text 1-3 words
LAYER_RELATIONS = ("on", "in", "above", "under", "near")   # SPEC v2: the only relations allowed with a layer-role target
# Large surfaces that must be layers, never also objs (SPEC v3) -> the layer role they belong to
SURFACE_ROLE = {"sky": "sky", "sea": "water", "ocean": "water", "lake": "water", "water": "water", "river": "water",
                "grass": "ground", "field": "ground", "road": "ground", "sand": "ground", "snow": "ground", "ground": "ground",
                "floor": "floor", "wall": "wall"}
_HEAD_STOP = {"with", "in", "on", "of", "and", "wearing", "holding", "at", "by", "from", "for"}
_WORN_ROOTS = {"clothing.n.01", "garment.n.01", "headdress.n.01", "armor.n.01", "footwear.n.01", "eyewear.n.01",
               "eyeglasses.n.01", "jewelry.n.01", "neckwear.n.01", "handwear.n.01"}
SETTING_WORD_RE = re.compile(r"^[a-z][a-z'\-]*$")

_vocab_cache = None


def load_vocab(path=VOCAB_PATH):
    global _vocab_cache
    if _vocab_cache is None or path != VOCAB_PATH:
        v = frozenset(json.load(open(path)).keys())
        if path != VOCAB_PATH:
            return v
        _vocab_cache = v
    return _vocab_cache


@dataclass
class Result:
    ok: bool
    parsed: dict | None
    errors: list = field(default_factory=list)
    oov: list = field(default_factory=list)   # [{"word", "where", "line"}] (also present in errors as code "oov")


def _err(errors, code, msg, line=None, **kw):
    errors.append({"code": code, "msg": msg, "line": line, **kw})


REQUIRE_SIZE = os.environ.get("REQUIRE_SIZE", "1") != "0"   # REQUIRE_SIZE=0 evaluates v2-format models


def validate(text: str, vocab=None, require_size: bool | None = None, version: int = 3, allow_legacy_dir: bool = False) -> Result:
    """version=4: SPEC v4 (see module docstring); allow_legacy_dir=True (v4 only) tolerates right_of / in_front_of so labeller output can be validated before `canonical_direction` rewrites it.
    require_size=False accepts the v2 format (no size) and optional sizes; True is SPEC v3 (default, env REQUIRE_SIZE=0 flips it)."""
    v4 = version == 4
    require_size = (REQUIRE_SIZE if require_size is None else require_size) or v4
    rel_set = (RELATIONS_V4 + (tuple(LEGACY_DIR) if allow_legacy_dir else ())) if v4 else RELATIONS
    vocab = load_vocab() if vocab is None else vocab
    errors, oov = [], []
    raw_lines = [(i + 1, l.strip()) for i, l in enumerate(text.strip().splitlines())]
    lines = [(i, l) for i, l in raw_lines if l]
    if not lines:
        _err(errors, "empty", "empty output")
        return Result(False, None, errors)
    if len(lines) == 1 and lines[0][1] == "none":
        return Result(True, {"none": True, "setting": None, "time": "day", "weather": "clear",
                             "layers": [], "objs": [], "rels": []}, [], [])

    parsed = {"none": False, "setting": None, "time": "day", "weather": "clear", "layers": [], "objs": [], "rels": []}
    stage = 0  # 0 setting, 1 layers, 2 objs, 3 rels
    ids = {}

    def check_vocab(words, where, ln):
        for w in words:
            if w not in vocab:
                oov.append({"word": w, "where": where, "line": ln})
                _err(errors, "oov", f"'{w}' not in vocab ({where})", ln, word=w, where=where)

    for n, (ln, l) in enumerate(lines):
        if n == 0:
            m = re.fullmatch(r"setting:\s*(.*?)\s*\|\s*time:\s*(\S+)\s*\|\s*weather:\s*(\S+)", l)
            if not m:
                _err(errors, "setting_line", "first line must be 'setting: <words> | time: <t> | weather: <w>'", ln)
                continue
            sw, t, w = m.groups()
            if sw == "none":
                parsed["setting"] = None
            else:
                toks = sw.split()
                if not (1 <= len(toks) <= SETTING_MAX_WORDS) or not all(SETTING_WORD_RE.match(x) for x in toks):
                    _err(errors, "setting_words", f"setting must be 1-{SETTING_MAX_WORDS} plain lowercase words or 'none': '{sw}'", ln)
                parsed["setting"] = sw
            if t not in TIMES:
                _err(errors, "time", f"time '{t}' not in {TIMES}", ln)
            if w not in WEATHERS:
                _err(errors, "weather", f"weather '{w}' not in {WEATHERS}", ln)
            parsed["time"], parsed["weather"] = t, w
            stage = 1
            continue

        if l.startswith("layer "):
            m = re.fullmatch(r"layer (\S+?):\s*(.+?)(?:\s+~(\S*))?" if v4 else r"layer (\S+?):\s*(.+)", l)
            if not m:
                _err(errors, "layer_syntax", "layer line must be 'layer <role>: <words>" + (" [~shape]'" if v4 else "'"), ln); continue
            if stage > 1:
                _err(errors, "order", "layer lines must come before obj lines", ln)
            role, words = m.group(1), m.group(2).split()
            shape = m.group(3) if v4 else None
            if v4:
                if role == "far" and shape is None:
                    _err(errors, "shape_missing", f"layer far needs a shape: 'layer far: <words> ~<{'|'.join(SHAPES)}>'", ln)
                elif role != "far" and shape is not None:
                    _err(errors, "shape_forbidden", f"~{shape} is only allowed on 'layer far' (not on layer {role})", ln)
                elif shape is not None and shape not in SHAPES:
                    _err(errors, "shape_bad", f"shape ~{shape} not in {SHAPES}", ln)
            if role not in ROLES:
                _err(errors, "layer_role", f"role '{role}' not in {ROLES}", ln)
            if any(x["role"] == role for x in parsed["layers"]):
                _err(errors, "layer_dup", f"duplicate layer role '{role}'", ln)  # SPEC-AMBIGUITY: duplicates disallowed
            if not (CAP_MIN_WORDS <= len(words) <= LAYER_MAX_WORDS):
                _err(errors, "layer_len", f"layer text must be {CAP_MIN_WORDS}-{LAYER_MAX_WORDS} words", ln)
            check_vocab(words, f"layer {role}", ln)
            parsed["layers"].append({"role": role, "words": words, **({"shape": shape} if v4 else {})})
        elif l.startswith("obj "):
            m = re.fullmatch(r"obj (\S+?):\s*(.+?)(?:\s+x(\d+))?(?:\s+\[([^\]]*)\])?" + (r"(?:\s+~(\S*))?" if v4 else ""), l)
            if not m:
                _err(errors, "obj_syntax", "obj line must be 'obj <id>: <caption>[ x<N>] [<size>]" + (" ~<anim>'" if v4 else "'"), ln); continue
            if stage > 2:
                _err(errors, "order", "obj lines must come before rel lines", ln)
            stage = max(stage, 2)
            oid, cap, cnt, size = m.group(1), m.group(2), m.group(3), m.group(4)
            anim = m.group(5) if v4 else None
            if v4:
                if anim is None:
                    _err(errors, "anim_missing", f"obj {oid} needs an animation at the end of the line: '~<{'|'.join(ANIMS)}>'", ln)
                elif anim not in ANIMS:
                    _err(errors, "anim_bad", f"obj {oid}: animation ~{anim} not in {ANIMS}", ln)
            if size is None and require_size:
                _err(errors, "size_missing", f"obj {oid} needs a size class [{'|'.join(SIZES)}] at the end of the line", ln)
            elif size is not None and size not in SIZES:
                _err(errors, "size_bad", f"size [{size}] not in {SIZES}", ln)
            if not ID_RE.match(oid) or oid in RELATIONS or oid in RELATIONS_V4 or oid == "none":
                _err(errors, "obj_id", f"bad id '{oid}' (lowercase [a-z][a-z0-9_]{{0,11}}, not a relation word)", ln)
            if oid in ids:
                _err(errors, "obj_dup", f"duplicate id '{oid}'", ln)
            words = cap.split()
            if not (CAP_MIN_WORDS <= len(words) <= CAP_MAX_WORDS):
                _err(errors, "caption_len", f"caption '{cap}' has {len(words)} words; must be {CAP_MIN_WORDS}-{CAP_MAX_WORDS}", ln)
            if any(w != w.lower() for w in words):
                _err(errors, "caption_case", "caption must be lowercase", ln)
            view = None
            if words and words[0] in VIEWS:
                view = words[0]
            check_vocab(words, f"obj {oid}", ln)
            c = 1
            if cnt is not None:
                c = int(cnt)
                if not (COUNT_MIN <= c <= COUNT_MAX):
                    _err(errors, "count", f"count x{cnt} outside {COUNT_MIN}..{COUNT_MAX}", ln)
            ids[oid] = True
            parsed["objs"].append({"id": oid, "caption": " ".join(words), "words": words, "view": view, "count": c, "size": size, **({"anim": anim} if v4 else {})})
        elif l.startswith("rel "):
            toks = l.split()
            if len(toks) != 4:
                _err(errors, "rel_syntax", "rel line must be 'rel <id> <relation> <id>'", ln); continue
            stage = 3
            _, a, r, b = toks
            if r not in rel_set:
                if v4 and r in LEGACY_DIR:
                    _err(errors, "rel_name", f"relation '{r}' is not used in v4: write 'rel {b} {LEGACY_DIR[r]} {a}' instead (canonical direction)", ln)
                else:
                    _err(errors, "rel_name", f"relation '{r}' not in closed set {rel_set}", ln)
            if a not in ids:
                _err(errors, "rel_id", f"id '{a}' not defined by a preceding obj line (subject must be an obj id)", ln)
            if b not in ids:
                if b in ROLES:
                    if not any(x["role"] == b for x in parsed["layers"]):
                        _err(errors, "rel_layer", f"layer role '{b}' used as relation target but no 'layer {b}:' line is declared", ln)
                    elif r == "faces":
                        _err(errors, "rel_layer", "faces needs an obj target, not a layer role", ln)
                    elif r not in LAYER_RELATIONS:
                        _err(errors, "rel_layer", f"relation '{r}' not allowed with a layer target (only {', '.join(LAYER_RELATIONS)})", ln)
                else:
                    _err(errors, "rel_id", f"id '{b}' not defined by a preceding obj line or declared layer role", ln)
            if a == b:
                _err(errors, "rel_self", "relation between an object and itself", ln)
            parsed["rels"].append({"a": a, "rel": r, "b": b})
        else:
            _err(errors, "unknown_line", f"unrecognised line: '{l[:60]}'", ln)

    if not parsed["objs"] and not (v4 and parsed["layers"]):   # v4: a landscape-only scene (>=1 layer, 0 objs) is allowed
        _err(errors, "no_objs", "need at least one obj line" + (" or at least one layer line" if v4 else "") + " (or the single line 'none')")
    if len(parsed["objs"]) > MAX_OBJS:
        _err(errors, "too_many_objs", f"{len(parsed['objs'])} objs > {MAX_OBJS}")
    for o in parsed["objs"]:
        if o["id"] in ROLES and any(x["role"] == o["id"] for x in parsed["layers"]):
            _err(errors, "obj_id", f"obj id '{o['id']}' collides with the declared layer role of the same name")
    _lint(parsed, errors)
    return Result(not errors, parsed, errors, oov)


# ------------------------------------------------------------------------------------------------ SPEC v2 lint
_wn = None


def _wordnet():
    global _wn
    if _wn is None:
        import nltk
        nltk.data.path.insert(0, os.path.join(HERE, "..", "caption_analysis", "nltk_data"))
        from nltk.corpus import wordnet
        _wn = wordnet
    return _wn


def head_noun(words):
    """Head noun of a caption: last word before the first preposition-like word (skipping the view word)."""
    ws = [w for w in words if w not in VIEWS]
    for i, w in enumerate(ws):
        if i > 0 and w in _HEAD_STOP:
            return ws[i - 1]
    return ws[-1] if ws else ""


def _hyper_names(word, k):
    wn = _wordnet()
    out = set()
    for ss in wn.synsets(word.replace("-", "_"), wn.NOUN)[:k]:
        out.add(ss.name())
        out |= {p.name() for p in ss.closure(lambda x: x.hypernyms())}
    return out


def is_wearable(word):
    return bool(_hyper_names(word, 2) & _WORN_ROOTS)


def is_person(word):
    wn = _wordnet()
    ss = wn.synsets(word.replace("-", "_"), wn.NOUN)[:1]
    return any("person.n.01" in ({s.name()} | {p.name() for p in s.closure(lambda x: x.hypernyms())}) for s in ss)


def _lint(parsed, errors):
    """SPEC v2 semantic rules that can be checked deterministically (best effort):
    - a large surface (sky, sea, grass, floor, wall, ...) that is a layer must not also be an obj; with >1 obj it must not be an obj at all
    - worn items (clothes, hats, armour) are not separate objs related to a person (`man on shorts`)"""
    objs = {o["id"]: o for o in parsed["objs"]}
    layer_roles = {l["role"] for l in parsed["layers"]}
    for o in parsed["objs"]:
        hd = head_noun(o["words"])
        role = SURFACE_ROLE.get(hd)
        if role and (role in layer_roles or len(parsed["objs"]) > 1):
            _err(errors, "surface_obj", f"obj {o['id']} '{o['caption']}' is a large surface ({hd}); declare it as 'layer {role}:' and not as an obj")
    for r in parsed["rels"]:
        for w, other in ((r["a"], r["b"]), (r["b"], r["a"])):
            o, p = objs.get(w), objs.get(other)
            if o and p and r["rel"] in ("on", "in", "hold") and is_wearable(head_noun(o["words"])) and is_person(head_noun(p["words"])):
                _err(errors, "worn_obj", f"worn item '{o['caption']}' must go into the wearer's caption ('{p['caption']} with/in ...'), not a separate obj with a relation")
                break


# error codes that come from the SPEC v2 semantic lint rather than grammar/vocab
LINT_CODES = ("surface_obj", "worn_obj")


def parse(text: str, vocab=None, version: int = 3) -> dict:
    r = validate(text, vocab, version=version)
    if not r.ok:
        raise ValueError("; ".join(e["msg"] for e in r.errors))
    return r.parsed


def to_text(p: dict) -> str:
    """Canonical serialisation of a parsed scene (inverse of parse)."""
    if p["none"]:
        return "none"
    out = [f"setting: {p['setting'] or 'none'} | time: {p['time']} | weather: {p['weather']}"]
    out += [f"layer {l['role']}: {' '.join(l['words'])}" + (f" ~{l['shape']}" if l.get("shape") else "") for l in p["layers"]]
    out += [f"obj {o['id']}: {o['caption']}" + (f" x{o['count']}" if o["count"] > 1 else "") + (f" [{o['size']}]" if o.get("size") else "") + (f" ~{o['anim']}" if o.get("anim") else "") for o in p["objs"]]
    out += [f"rel {r['a']} {r['rel']} {r['b']}" for r in p["rels"]]
    return "\n".join(out)


def canonical_direction(text: str) -> str:
    """v4 deterministic post-step on scene text: `a right_of b` -> `b left_of a`; `a in_front_of b` -> `b behind a`
    (b an obj; if b is a layer role the rel is dropped). Other lines are returned unchanged."""
    ids = {m.group(1) for l in text.splitlines() if (m := re.match(r"obj (\S+?):", l.strip()))}
    out = []
    for l in text.splitlines():
        toks = l.split()
        if len(toks) == 4 and toks[0] == "rel" and toks[2] in LEGACY_DIR:
            _, a, r, b = toks
            if b not in ids:
                continue
            l = f"rel {b} {LEGACY_DIR[r]} {a}"
        out.append(l)
    return "\n".join(out)


if __name__ == "__main__":
    import sys
    r = validate(sys.stdin.read(), version=4 if ("--v4" in sys.argv or sys.argv[1:3] == ["--version", "4"]) else 3)
    print(json.dumps({"ok": r.ok, "errors": r.errors, "parsed": r.parsed}, indent=1))
