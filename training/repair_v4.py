"""Automatic repair pass for SPEC v4 planner output (v3 repair rules + the v4 additions).  New file; repair.py (v3) is untouched.

PUBLIC API
    from repair_v4 import repair, repair_scene_graph, load_priors
    text, repairs = repair(raw, vocab=None, default_size="small", priors=None)
      priors : dict {"anim": {word: anim}, "shape": {word: shape}} (vocab_priors.json); None -> webapp/pixel-scene/vocab_priors.json (empty if absent)
      returns (repaired_text, repairs); the text always passes validate_v4.validate() (except the WordNet 'worn_obj' lint). Idempotent.

v3 rules (lowercase, fences / unknown lines, header defaults, closed sets, OOV words dropped, count 2..9, default size, id fixes, surface objs ->
layers / dropped, <= 8 objs, invalid / duplicate / undefined rels dropped, spacing slips, reordering, `none`) plus:
  * obj `~anim` missing or invalid -> head-noun lookup in vocab_priors.json "anim" (exact word, then plural stripped), fallback `none`
  * `layer far` `~shape` missing or invalid -> prior of the layer's last word, then of the other layer words (fallback `rolling`)
  * `~shape` on any other layer role is stripped
  * landscape-only scenes (0 objs, >= 1 layer) are kept; surface objs (sea, sky, grass, ...) always become / merge into their layer, never kept as the single obj;
    `none` only when no obj and no layer survives
  * relations right_of / in_front_of (also spelled `right of`, `in-front-of`) are canonicalised by swapping subject and target
    (`a right_of b` -> `b left_of a`, `a in_front_of b` -> `b behind a`); `faces` with a layer target is dropped (layer targets allow on/in/above/under/near only)
"""
import json, os, re
from repair import _clean_word, _head, _head_index, _fit, _make_id, DEFAULT_SIZE, ID_MAX
from validate import (TIMES, WEATHERS, ROLES, SIZES, MAX_OBJS, LAYER_RELATIONS, LAYER_MAX_WORDS, CAP_MAX_WORDS, SURFACE_ROLE, ID_RE,
                      SETTING_MAX_WORDS, COUNT_MIN, COUNT_MAX, load_vocab)
from validate_v4 import ANIMS, SHAPES, RELATIONS, LEGACY_RELATIONS, FAR_ROLE

HERE = os.path.dirname(os.path.abspath(__file__))
PRIORS_PATH = os.path.abspath(os.path.join(HERE, "..", "..", "webapp", "pixel-scene", "vocab_priors.json"))
DEFAULT_SHAPE = "rolling"
DEFAULT_ANIM = "none"
_REL_SET = set(RELATIONS)
_ALL_RELS = sorted(set(RELATIONS) | set(LEGACY_RELATIONS), key=len, reverse=True)
_priors_cache = None


def load_priors(path=PRIORS_PATH):
    global _priors_cache
    if path == PRIORS_PATH and _priors_cache is not None:
        return _priors_cache
    try:
        d = json.load(open(path))
        p = {"anim": d.get("anim", {}), "shape": d.get("shape", {})}
    except (OSError, ValueError):
        p = {"anim": {}, "shape": {}}
    if path == PRIORS_PATH:
        _priors_cache = p
    return p


def _lookup(table, word):
    """exact word, then a general plural strip (s / es / ies); None if unknown"""
    if word in table:
        return table[word]
    for suf, rep in (("ies", "y"), ("es", ""), ("s", "")):
        if word.endswith(suf) and len(word) > len(suf) + 1 and (word[:-len(suf)] + rep) in table:
            return table[word[:-len(suf)] + rep]
    return None


def anim_prior(words, priors):
    """default anim for a caption: prior of the head noun, else `none`"""
    return _lookup(priors["anim"], _head(words)) or DEFAULT_ANIM


def shape_prior(words, priors):
    """horizon shape for a far layer: prior of the last word, then of the other words right-to-left, else `rolling`"""
    for w in reversed(words):
        s = _lookup(priors["shape"], w)
        if s:
            return s
    return DEFAULT_SHAPE


def _canon_rel_name(toks):
    """['next', 'to'] / ['in-front-of'] -> 'next_to' ... (normalised relation name or None)"""
    return "_".join(toks).replace("-", "_")


def repair_scene_graph(text, vocab=None, default_size=DEFAULT_SIZE, priors=None):
    if vocab is None:
        vocab = load_vocab()
    if priors is None:
        priors = load_priors()
    repairs = []

    def note(code, msg):
        repairs.append({"code": code, "msg": msg})

    raw = str(text or "").replace("\r", "")
    lines = []
    for l in raw.split("\n"):
        t = l.strip()
        if not t or t.startswith("```"):
            continue
        if t != t.lower():
            note("lowercase", f"lowercased '{t[:40]}'")
            t = t.lower()
        lines.append(t)

    setting, time_, weather = None, None, None
    header_seen = False
    layers, objs_raw, rels_raw = [], [], []
    saw_none = False
    order_seen = []
    for t in lines:
        if t == "none":
            saw_none = True
            continue
        if re.match(r"^(setting|time|weather)\s*:", t) or ("|" in t and re.search(r"\b(setting|time|weather)\s*:", t)):
            header_seen = True
            for part in t.split("|"):
                m = re.match(r"^\s*(setting|time|weather)\s*:\s*(.*?)\s*$", part)
                if not m:
                    if part.strip():
                        note("drop_line", f"dropped unrecognised header field '{part.strip()}'")
                    continue
                k, v = m.groups()
                v = re.sub(r"\s+", " ", v)
                if k == "setting" and setting is None:
                    setting = v
                elif k == "time" and time_ is None:
                    time_ = v
                elif k == "weather" and weather is None:
                    weather = v
            continue
        m = re.match(r"^layer\s*([a-z_\-]+)\s*:\s*(.*)$", t) or re.match(r"^layer\s+([a-z_\-]+)\s+(.*)$", t)
        if m:
            layers.append((m.group(1), m.group(2)))
            order_seen.append(0)
            continue
        m = re.match(r"^obj\s*([^\s:]*)\s*:\s*(.*)$", t)
        if m:
            objs_raw.append((m.group(1), m.group(2)))
            order_seen.append(1)
            continue
        if re.match(r"^rel\b", t):
            rels_raw.append(t.split()[1:])
            order_seen.append(2)
            continue
        note("drop_line", f"dropped unrecognised line '{t[:40]}'")
    if saw_none and not header_seen and not order_seen:
        return "none", repairs
    if order_seen != sorted(order_seen):
        note("reorder", "re-ordered lines (header, layers, objs, rels)")

    # ---- header
    if not header_seen:
        note("header_default", "added default header line")
    st = setting if setting is not None else "none"
    sw = [x for x in (re.sub(r"[^a-z'\-]", "", w) for w in st.split()) if x]
    if len(sw) > SETTING_MAX_WORDS:
        note("setting_trim", f"trimmed setting to {SETTING_MAX_WORDS} words")
        sw = sw[:SETTING_MAX_WORDS]
    st = " ".join(sw) if sw else "none"
    if time_ not in TIMES:
        if time_ is not None:
            note("time_default", f"time '{time_}' -> day")
        time_ = "day"
    if weather not in WEATHERS:
        if weather is not None:
            note("weather_default", f"weather '{weather}' -> clear")
        weather = "clear"

    # ---- layers
    out_layers = []   # (role, words, shape-or-None)
    for role, rest in layers:
        role = role.replace("-", "_")
        if role not in ROLES:
            note("layer_role", f"dropped layer with unknown role '{role}'")
            continue
        if any(r == role for r, _, _ in out_layers):
            note("layer_dup", f"dropped duplicate layer '{role}'")
            continue
        toks = [x for x in rest.split() if not re.match(r"^(\[.*\]|x\d+)$", x)]
        shape = None
        for i, x in enumerate(toks):
            if x.startswith("~"):                      # `~shape` (the first `~` token and anything after it)
                shape = x[1:].strip()
                toks = toks[:i]
                break
        ws = _fit(toks, vocab, LAYER_MAX_WORDS, note, f"layer {role}")
        if not ws:
            if vocab is None or role in vocab:
                ws = [role]
                note("layer_words", f"layer {role} had no usable words; using '{role}'")
            else:
                note("layer_role", f"dropped layer '{role}' (no usable words)")
                continue
        if role == FAR_ROLE:
            if shape not in SHAPES:
                new = shape_prior(ws, priors)
                note("shape_fill", f"layer far had {'no' if shape is None else 'invalid'} ~shape; using ~{new}")
                shape = new
        else:
            if shape is not None:
                note("shape_strip", f"stripped ~{shape} from layer {role} (only far takes a shape)")
            shape = None
        out_layers.append((role, ws, shape))
    declared = {r for r, _, _ in out_layers}

    # ---- objs
    objs = []   # dict(orig, words, count, size, anim)
    for oid_raw, rest in objs_raw:
        toks = rest.split()
        size, count, anim = None, None, None
        for _ in range(3):
            if toks and toks[-1].startswith("~") and anim is None:
                anim = toks.pop()[1:].strip()
                continue
            if toks and re.match(r"^\[.*\]$", toks[-1]) and size is None:
                size = toks.pop()[1:-1].strip()
                continue
            if toks and re.match(r"^x\d+$", toks[-1]) and count is None:
                count = int(toks.pop()[1:])
                continue
            break
        words = _fit(toks, vocab, CAP_MAX_WORDS, note, f"obj {oid_raw or '?'}")
        if not words:
            note("drop_obj", f"dropped obj '{oid_raw}' (no in-vocab caption words)")
            continue
        if count is not None:
            c2 = min(max(count, 0), COUNT_MAX)
            if c2 != count:
                note("count_fix", f"count x{count} -> {'x%d' % c2 if c2 >= COUNT_MIN else 'none'} on obj {oid_raw}")
            count = c2 if c2 >= COUNT_MIN else None
        if size is None:
            note("size_default", f"obj {oid_raw} had no size; using [{default_size}]")
            size = default_size
        elif size not in SIZES:
            note("size_default", f"obj {oid_raw} had size [{size}]; using [{default_size}]")
            size = default_size
        if anim not in ANIMS:
            new = anim_prior(words, priors)
            note("anim_fill", f"obj {oid_raw} had {'no' if anim is None else 'invalid'} ~anim; using ~{new}")
            anim = new
        objs.append({"orig": oid_raw, "words": words, "count": count, "size": size, "anim": anim})

    # surfaces -> layers / dropped
    def surface_role(o):
        return SURFACE_ROLE.get(_head(o["words"]))
    keep_one = None      # v4: backdrop-only scenes are valid with 0 objs (every surface obj becomes / merges into its layer)
    dropped_surface = {}
    new_objs = []
    for o in objs:
        r = surface_role(o)
        if r and o is not keep_one:
            dropped_surface[o["orig"]] = r
            if r not in declared:
                out_layers.append((r, o["words"][-LAYER_MAX_WORDS:], None))
                declared.add(r)
                note("surface_to_layer", f"obj '{o['orig']}' ({' '.join(o['words'])}) is a surface; turned into layer {r}")
            else:
                note("drop_surface_obj", f"dropped obj '{o['orig']}' ({' '.join(o['words'])}): surface already a layer ({r})")
            continue
        new_objs.append(o)
    objs = new_objs
    if len(objs) > MAX_OBJS:
        for o in objs[MAX_OBJS:]:
            note("max_objs", f"dropped obj '{o['orig']}' (more than {MAX_OBJS})")
        objs = objs[:MAX_OBJS]
    if not objs and not out_layers:
        note("to_none", "no drawable obj or layer left; output 'none'")
        return "none", repairs

    # ids
    taken, bad, idmap = set(), set(RELATIONS) | set(LEGACY_RELATIONS) | {"none"} | declared, {}
    for o in objs:
        new = _make_id(o["orig"], o["words"], taken, bad) if (not ID_RE.match(o["orig"]) or o["orig"] in taken or o["orig"] in bad) else o["orig"]
        if new != o["orig"]:
            note("id_fix", f"obj id '{o['orig']}' -> '{new}'")
        o["id"] = new
        taken.add(new)
        idmap.setdefault(o["orig"], new)

    # ---- rels
    out_rels, seen = [], set()
    for toks in rels_raw:
        shown = "rel " + " ".join(toks)
        toks = [t_.strip() for t_ in toks]
        if len(toks) == 2:   # spacing slip: "rel plant inurn" / "rel plantin urn"
            a, rb = toks
            fixed = None
            for r in _ALL_RELS:
                if rb.startswith(r) and (rb[len(r):] in idmap or rb[len(r):] in declared):
                    fixed = [a, r, rb[len(r):]]; break
            if not fixed:
                for r in _ALL_RELS:
                    if a.endswith(r) and a[:-len(r)] in idmap:
                        fixed = [a[:-len(r)], r, rb]; break
            if fixed:
                note("rel_spacing", f"'{shown}' -> 'rel {' '.join(fixed)}'")
                toks = fixed
        if len(toks) < 3:
            note("rel_drop", f"dropped '{shown}' (malformed)")
            continue
        a, b = toks[0], toks[-1]
        r = _canon_rel_name(toks[1:-1])
        if r in LEGACY_RELATIONS:                      # a right_of b -> b left_of a ; a in_front_of b -> b behind a
            if b in declared and b not in idmap:
                note("rel_drop", f"dropped '{shown}' (legacy relation '{r}' with a layer target)")
                continue
            a, b, r2 = b, a, LEGACY_RELATIONS[r]
            note("rel_canon", f"'{shown}' -> 'rel {a} {r2} {b}'")
            r = r2
        if r not in _REL_SET:
            note("rel_drop", f"dropped '{shown}' (unknown relation '{r}')")
            continue
        if a in dropped_surface or a not in idmap:
            note("rel_drop", f"dropped '{shown}' (subject '{a}' is not an obj)")
            continue
        a = idmap[a]
        if b in idmap:
            tgt = idmap[b]
        elif b in declared:
            if r not in LAYER_RELATIONS:
                note("rel_drop", f"dropped '{shown}' (relation '{r}' not allowed with a layer target)")
                continue
            tgt = b
        elif b in dropped_surface:
            role = dropped_surface[b]
            if role in declared and r in LAYER_RELATIONS:
                note("rel_retarget", f"'{shown}' -> target layer '{role}'")
                tgt = role
            else:
                note("rel_drop", f"dropped '{shown}' (target was a dropped surface obj)")
                continue
        else:
            note("rel_drop", f"dropped '{shown}' (undefined target '{b}')")
            continue
        if a == tgt:
            note("rel_drop", f"dropped '{shown}' (self relation)")
            continue
        key = (a, r, tgt)
        if key in seen:
            note("rel_drop", f"dropped duplicate '{shown}'")
            continue
        seen.add(key)
        out_rels.append(key)

    out = [f"setting: {st} | time: {time_} | weather: {weather}"]
    out += [f"layer {r}: {' '.join(w)}" + (f" ~{s}" if s else "") for r, w, s in out_layers]
    out += ["obj %s: %s%s [%s] ~%s" % (o["id"], " ".join(o["words"]), f" x{o['count']}" if o["count"] else "", o["size"], o["anim"]) for o in objs]
    out += [f"rel {a} {r} {b}" for a, r, b in out_rels]
    return "\n".join(out), repairs


repair = repair_scene_graph


if __name__ == "__main__":
    import sys
    t, rp = repair_scene_graph(sys.stdin.read())
    print(t)
    for r in rp:
        print("#", r["code"], r["msg"], file=sys.stderr)
