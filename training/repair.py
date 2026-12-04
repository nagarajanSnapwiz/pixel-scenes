"""Automatic repair pass for planner output (SPEC v3 scene-graph text).  Mirror of repairSceneGraph() in
webapp/pixel-scene/scene_compiler.js -- keep the two in sync (shared fixture: repair_cases.json).

PUBLIC API (stable)
    from repair import repair, repair_scene_graph      # same function
    text, repairs = repair(raw, vocab=None, default_size="small")
      raw     : planner output (any string; may be empty / contain fences / chatter)
      vocab   : set/frozenset of allowed caption+layer words; None -> validate.load_vocab() (mini-pixel-art vocab)
      returns : (repaired_text, repairs) with repairs = [{"code": str, "msg": str}]; repaired_text always passes validate.validate()
                (except the WordNet 'worn_obj' lint, which is not repaired); `none` if no drawable obj survives. Idempotent.

General rules only (closed sets from SPEC / validate.py + the vocab):
  * lowercase everything; strip code fences / unknown lines; find the header (default `setting: none | time: day | weather: clear`)
  * header: time / weather outside the closed sets -> defaults; setting -> 1-3 plain words
  * layer lines: role must be a closed-set role, each role once; words lowercased, OOV words dropped, last 3 kept; empty -> the role word
  * obj lines: tolerant of spacing slips (`objurn: urn`); id normalised to [a-z][a-z0-9_]{0,11} (relation word / `none` / declared layer role /
    duplicate -> renamed); caption lowercased, OOV words dropped, trimmed to 5 words keeping the head noun; count clamped to 2..9;
    missing / bad size -> default size; objs whose head noun is a large surface (validate.SURFACE_ROLE) are dropped (and turned into a layer
    if that role is not declared yet); > 8 objs -> extras dropped; no obj left -> `none`
  * rel lines: relation spelling normalised (`next to`, `in-front-of`, `inurn` -> `in urn`); rels with undefined ids / unknown relation /
    layer target with a non-layer relation / self / duplicate are dropped; rels that pointed at a dropped surface obj are re-targeted to its layer
  * lines are re-ordered header, layers, objs, rels
"""
import re
from validate import (TIMES, WEATHERS, ROLES, RELATIONS, SIZES, VIEWS, MAX_OBJS, LAYER_RELATIONS, LAYER_MAX_WORDS, CAP_MAX_WORDS,
                      SURFACE_ROLE, _HEAD_STOP, ID_RE, SETTING_MAX_WORDS, COUNT_MIN, COUNT_MAX, load_vocab)

DEFAULT_SIZE = "small"     # most frequent class in the training labels
ID_MAX = 12
_REL_SET = set(RELATIONS)
_REL_BY_LEN = sorted(RELATIONS, key=len, reverse=True)


def _clean_word(w):
    return re.sub(r"[^a-z0-9'\-]", "", w).strip("-")


def _head_index(ws):
    """index of the caption head noun (same rule as validate.head_noun: last word before the first stop word, view words skipped)"""
    nv = [i for i, w in enumerate(ws) if w not in VIEWS]
    for j in range(1, len(nv)):
        if ws[nv[j]] in _HEAD_STOP:
            return nv[j - 1]
    return nv[-1] if nv else len(ws) - 1


def _head(ws):
    return ws[_head_index(ws)] if ws else ""


def _fit(words, vocab, limit, note, ctx):
    """lowercase words -> in-vocab words, at most `limit`, keeping the head noun. note(code, msg)"""
    ws = [_clean_word(w) for w in words]
    ws = [w for w in ws if w]
    if vocab is not None:
        kept = [w for w in ws if w in vocab]
        for w in ws:
            if w not in vocab:
                note("oov_word", f"dropped out-of-vocab word '{w}' ({ctx})")
        ws = kept
    if len(ws) > limit:
        h = _head_index(ws)
        cut = ws[:limit] if h < limit else ws[h - limit + 1:h + 1]
        while len(cut) > 1 and cut[-1] in _HEAD_STOP:
            cut = cut[:-1]
        note("trim_caption", f"trimmed {ctx} to {len(cut)} words ('{' '.join(cut)}')")
        ws = cut
    return ws


def _make_id(raw, caption_words, taken, bad):
    s = re.sub(r"[^a-z0-9_]", "", raw.lower())[:ID_MAX]
    if not s or not s[0].isalpha():
        s = re.sub(r"[^a-z0-9_]", "", _head(caption_words).replace("-", "_"))[:ID_MAX]
        if not s or not s[0].isalpha():
            s = "obj"
    base = s
    n = 1
    while s in taken or s in bad:
        suf = str(n)
        s = base[:ID_MAX - len(suf)] + suf
        n += 1
    return s


def repair_scene_graph(text, vocab=None, default_size=DEFAULT_SIZE):
    if vocab is None:
        vocab = load_vocab()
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
    out_layers = []
    for role, rest in layers:
        role = role.replace("-", "_")
        if role not in ROLES:
            note("layer_role", f"dropped layer with unknown role '{role}'")
            continue
        if any(r == role for r, _ in out_layers):
            note("layer_dup", f"dropped duplicate layer '{role}'")
            continue
        toks = [x for x in rest.split() if not re.match(r"^(\[.*\]|x\d+)$", x)]
        ws = _fit(toks, vocab, LAYER_MAX_WORDS, note, f"layer {role}")
        if not ws:
            if vocab is None or role in vocab:
                ws = [role]
                note("layer_words", f"layer {role} had no usable words; using '{role}'")
            else:
                note("layer_role", f"dropped layer '{role}' (no usable words)")
                continue
        out_layers.append((role, ws))
    declared = {r for r, _ in out_layers}

    # ---- objs
    objs = []   # dict(id, orig, words, count, size)
    for oid_raw, rest in objs_raw:
        toks = rest.split()
        size, count = None, None
        for _ in range(2):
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
        objs.append({"orig": oid_raw, "words": words, "count": count, "size": size})

    # surfaces -> layers / dropped
    def surface_role(o):
        return SURFACE_ROLE.get(_head(o["words"]))
    surf = [o for o in objs if surface_role(o)]
    keep_one = None
    if surf and len(surf) == len(objs):
        keep_one = surf[0]          # backdrop-only request: one obj must stay, and its role must not also be a layer
        r = surface_role(keep_one)
        if r in declared:
            out_layers = [(a, w) for a, w in out_layers if a != r]
            declared.discard(r)
            note("layer_dup", f"removed layer '{r}' (backdrop-only scene keeps it as the single obj)")
    dropped_surface = {}   # orig id -> role
    new_objs = []
    for o in objs:
        r = surface_role(o)
        if r and o is not keep_one:
            dropped_surface[o["orig"]] = r
            if r not in declared:
                lw = o["words"][-LAYER_MAX_WORDS:]
                out_layers.append((r, lw))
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

    if not objs:
        note("to_none", "no drawable obj left; output 'none'")
        return "none", repairs

    # ids
    taken, bad, idmap = set(), set(RELATIONS) | {"none"} | declared, {}
    for o in objs:
        new = _make_id(o["orig"], o["words"], taken, bad) if (not ID_RE.match(o["orig"]) or o["orig"] in taken or o["orig"] in bad) else o["orig"]
        if new != o["orig"]:
            note("id_fix", f"obj id '{o['orig']}' -> '{new}'")
        o["id"] = new
        taken.add(new)
        idmap.setdefault(o["orig"], new)    # rels refer to the first obj of a duplicated id

    # ---- rels
    out_rels, seen = [], set()
    for toks in rels_raw:
        shown = "rel " + " ".join(toks)
        toks = [t_.strip() for t_ in toks]
        if len(toks) == 2:   # spacing slip: "rel plant inurn" / "rel plantin urn"
            a, rb = toks
            fixed = None
            for r in _REL_BY_LEN:
                if rb.startswith(r) and (rb[len(r):] in idmap or rb[len(r):] in declared):
                    fixed = [a, r, rb[len(r):]]; break
            if not fixed:
                for r in _REL_BY_LEN:
                    if a.endswith(r) and a[:-len(r)] in idmap:
                        fixed = [a[:-len(r)], r, rb]; break
            if fixed:
                note("rel_spacing", f"'{shown}' -> 'rel {' '.join(fixed)}'")
                toks = fixed
        if len(toks) < 3:
            note("rel_drop", f"dropped '{shown}' (malformed)")
            continue
        a, b = toks[0], toks[-1]
        r = "_".join(toks[1:-1]).replace("-", "_")
        if r not in _REL_SET:
            note("rel_drop", f"dropped '{shown}' (unknown relation '{r}')")
            continue
        if a in dropped_surface or a not in idmap:
            note("rel_drop", f"dropped '{shown}' (subject '{a}' is not an obj)")
            continue
        a = idmap[a]
        if b in declared:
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
        elif b in idmap:
            tgt = idmap[b]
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
    out += [f"layer {r}: {' '.join(w)}" for r, w in out_layers]
    out += ["obj %s: %s%s [%s]" % (o["id"], " ".join(o["words"]), f" x{o['count']}" if o["count"] else "", o["size"]) for o in objs]
    out += [f"rel {a} {r} {b}" for a, r, b in out_rels]
    return "\n".join(out), repairs


repair = repair_scene_graph


if __name__ == "__main__":
    import sys
    t, rp = repair_scene_graph(sys.stdin.read())
    print(t)
    for r in rp:
        print("#", r["code"], r["msg"], file=sys.stderr)
