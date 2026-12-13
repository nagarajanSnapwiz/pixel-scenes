"""Validator / parser / serialiser for SPEC v5 (SPEC_v5.md): v4 scene lines + `surround` + `beat` lines, `scene` separators.

    from validate_v5 import validate, to_text
    r = validate(text, kind="story", n_sent=4)     # kind: "prompt" (no beats / scenes allowed) | "story" | None (either)
    r.ok, r.errors, r.parsed                       # parsed = {"none": bool, "scenes": [{"v4": <validate.py v4 dict>, "surround": {role: [caps]}, "beats": [...]}]}

Each scene's v4 lines go through validate.validate(version=4) unchanged (legacy right_of / in_front_of tolerated only with
allow_legacy_dir=True, as the labeller-side check in label_v4).  Errors carry the line number within the whole output.
"""
import re
from dataclasses import dataclass
import v5_common  # noqa: F401  (sets NLTK_DATA before validate.py loads WordNet)
from validate import validate as v4_validate, canonical_direction, ROLES, RELATIONS_V4

SURROUND_ROLES = ("far", "ceiling", "ground", "fore")
SURROUND_MAX_WORDS, SURROUND_MAX_CAPS = 4, 3
MOTIONS = ("stand", "walk", "run", "sneak", "hop", "jump", "fly", "swim", "climb", "roll", "drive", "float", "fall", "enter", "exit",
           "sit", "lie", "sleep", "crouch", "rear", "alert", "wait", "hide", "look", "turn",
           "eat", "carry", "give", "push", "pull", "throw", "touch", "fight", "work",
           "dance", "say", "think", "emote", "appear", "vanish", "grow", "shrink", "other")
PATIENT_MOTIONS = frozenset({"carry", "give", "push", "pull", "throw", "eat", "work", "touch", "fight", "other"})
TEXT_MOTIONS = frozenset({"say", "think"})
BEAT_RELS = ("chase", "follow", "flee", "toward", "away", "to", "at", "with", "on")
MAX_BEATS = 12
MAX_SCENES = 4
TEXT_MAX_WORDS = 8
VIEWS = ("front-view", "side-view", "top-down", "three-quarter-view")
RESERVED_IDS = set(MOTIONS) | set(BEAT_RELS) | set(RELATIONS_V4) | {"none", "scene"}
IDS_RE = r"[a-z][a-z0-9_]{0,11}(?:,[a-z][a-z0-9_]{0,11})*"
BEAT_RE = re.compile(r'beat (' + IDS_RE + r'): ([a-z]+)(?: (' + IDS_RE + r'))?(?: ([a-z]+) (' + IDS_RE + r'))?'
                     r' "([a-z][a-z\' -]*)" s(\d+)( &)?(?: "([^"]+)")?')
SURROUND_RE = re.compile(r"surround ([a-z]+): (.+)")


@dataclass
class Result:
    ok: bool
    parsed: dict
    errors: list


def _e(errors, code, msg, line=None, **kw):
    errors.append({"code": code, "msg": msg, "line": line, **kw})


def parse_beat(l):
    """-> dict or None.  Handles the patient / rel ambiguity: ids never equal a rel word (RESERVED_IDS)."""
    m = BEAT_RE.fullmatch(l)
    if not m:
        return None
    who, motion, p, rel, tgt, verb, s, sync, text = m.groups()
    if p is not None and rel is None and p in BEAT_RELS:      # "run chase" without target -> malformed
        return None
    return {"who": who.split(","), "motion": motion, "patient": p.split(",") if p else [], "rel": rel,
            "target": tgt.split(",") if tgt else [], "verb": verb, "s": int(s), "sync": bool(sync), "text": text}


def split_scenes(text):
    """-> list of (first_line_no, [lines]) per scene; `scene` lines separate scenes"""
    scenes, cur, start = [], [], 1
    for i, l in enumerate(text.strip().splitlines()):
        l = l.strip()
        if not l:
            continue
        if l == "scene":
            scenes.append((start, cur)); cur, start = [], i + 2
            continue
        cur.append((i + 1, l))
    scenes.append((start, cur))
    return scenes


def validate(text, vocab=None, kind=None, n_sent=None, allow_legacy_dir=False, check_lint=True):
    from v5_common import load_vocab
    vocab = vocab if vocab is not None else load_vocab()
    errors = []
    text = (text or "").strip()
    if not text:
        _e(errors, "empty", "empty output"); return Result(False, None, errors)
    if text == "none":
        return Result(True, {"none": True, "scenes": []}, [])
    scenes = split_scenes(text)
    if kind == "prompt" and len(scenes) > 1:
        _e(errors, "scene_in_prompt", "a scene prompt has exactly one scene (no `scene` lines)")
    if len(scenes) > MAX_SCENES:
        _e(errors, "too_many_scenes", f"{len(scenes)} scenes > {MAX_SCENES}")
    parsed = {"none": False, "scenes": []}
    is_story = kind == "story" or (kind is None and (len(scenes) > 1 or any(l.startswith("beat ") for _, ls in scenes for _, l in ls)))
    for si, (_, lines) in enumerate(scenes):
        if not lines:
            _e(errors, "empty_scene", f"scene {si} is empty"); continue
        v4_lines, sur_lines, beat_lines, stage = [], [], [], 0
        for ln, l in lines:
            if l.startswith("surround "):
                if stage > 1:
                    _e(errors, "order", "surround lines go before beat lines", ln)
                stage = max(stage, 1); sur_lines.append((ln, l))
            elif l.startswith("beat "):
                stage = 2; beat_lines.append((ln, l))
            else:
                if stage:
                    _e(errors, "order", "v4 lines (setting/layer/obj/rel) must come before surround / beat lines", ln)
                v4_lines.append((ln, l))
        v4_text = "\n".join(l for _, l in v4_lines)
        if v4_text.strip() == "none":
            _e(errors, "none_scene", "`none` must be the whole output", v4_lines[0][0]); continue
        r = v4_validate(v4_text, vocab, version=4, allow_legacy_dir=allow_legacy_dir)
        off = {i + 1: ln for i, (ln, _) in enumerate(v4_lines)}
        for e in r.errors:
            if not check_lint and e["code"] in ("surface_obj", "worn_obj"):
                continue
            e = dict(e); e["line"] = off.get(e["line"], e["line"]); e["scene"] = si
            errors.append(e)
        v4p = r.parsed or {"objs": [], "layers": [], "rels": []}
        ids = {o["id"]: o for o in v4p.get("objs", [])}
        sc = {"v4": r.parsed, "v4_text": v4_text, "surround": {}, "beats": []}
        # ---- surround
        obj_caps = {o["caption"] for o in ids.values()}
        last_role = -1
        for ln, l in sur_lines:
            m = SURROUND_RE.fullmatch(l)
            if not m:
                _e(errors, "surround_syntax", "surround line must be 'surround <far|ceiling|ground|fore>: <caption>[, <caption>]{0,2}'", ln); continue
            role, caps = m.group(1), [c.strip() for c in m.group(2).split(",")]
            if role not in SURROUND_ROLES:
                _e(errors, "surround_role", f"surround role '{role}' not in {SURROUND_ROLES}", ln); continue
            if role in sc["surround"]:
                _e(errors, "surround_dup", f"duplicate surround role '{role}'", ln); continue
            if SURROUND_ROLES.index(role) < last_role:
                _e(errors, "surround_order", f"surround roles go in the order {', '.join(SURROUND_ROLES)}", ln)
            last_role = max(last_role, SURROUND_ROLES.index(role))
            if not 1 <= len(caps) <= SURROUND_MAX_CAPS:
                _e(errors, "surround_n", f"surround {role}: {len(caps)} captions; 1-{SURROUND_MAX_CAPS} allowed", ln)
            if len(set(caps)) != len(caps):
                _e(errors, "surround_dupcap", f"surround {role}: repeated caption", ln)
            for c in caps:
                w = c.split()
                if not 1 <= len(w) <= SURROUND_MAX_WORDS:
                    _e(errors, "surround_len", f"surround caption '{c}' has {len(w)} words; 1-{SURROUND_MAX_WORDS} allowed", ln)
                if c != c.lower():
                    _e(errors, "surround_case", f"surround caption '{c}' must be lowercase", ln)
                if w and w[0] in VIEWS:
                    _e(errors, "surround_view", f"no view word in surround captions ('{c}')", ln)
                if re.search(r"\bx\d+\b", c):
                    _e(errors, "surround_count", f"no counts in surround captions ('{c}')", ln)
                for x in w:
                    if x not in vocab:
                        _e(errors, "oov", f"'{x}' not in vocab (surround {role})", ln, word=x, where=f"surround {role}")
                if c in obj_caps:
                    _e(errors, "surround_is_obj", f"surround caption '{c}' duplicates an obj of this scene", ln)
                if any(c in v for v in sc["surround"].values()):
                    _e(errors, "surround_cross_dup", f"surround caption '{c}' already used for another role", ln)
            if role == "ceiling" and v4p.get("setting") is None and not v4p.get("layers"):
                _e(errors, "ceiling_no_setting", "ceiling surround needs an enclosed setting", ln)
            sc["surround"][role] = caps
        # ---- beats
        if kind == "prompt" and beat_lines:
            _e(errors, "beat_in_prompt", "scene prompts get no beat lines", beat_lines[0][0])
        if len(beat_lines) > MAX_BEATS:
            _e(errors, "too_many_beats", f"{len(beat_lines)} beats > {MAX_BEATS} in scene {si}")
        for bi, (ln, l) in enumerate(beat_lines):
            b = parse_beat(l)
            if b is None:
                _e(errors, "beat_syntax", 'beat line must be \'beat <ids>: <motion>[ <patient ids>][ <rel> <target ids>] "<verb>" s<N>[ &][ "<text>"]\'', ln); continue
            if b["motion"] not in MOTIONS:
                _e(errors, "beat_motion", f"motion '{b['motion']}' not in the motion set (use 'other' when nothing fits)", ln)
            if b["rel"] is not None and b["rel"] not in BEAT_RELS:
                _e(errors, "beat_rel", f"beat rel '{b['rel']}' not in {BEAT_RELS}", ln)
            if b["patient"] and b["motion"] not in PATIENT_MOTIONS:
                _e(errors, "beat_patient", f"motion '{b['motion']}' takes no patient; use a rel ({', '.join(BEAT_RELS)}) or drop it", ln)
            for x in b["who"] + b["patient"] + b["target"]:
                if x not in ids:
                    _e(errors, "beat_id", f"id '{x}' is not an obj of this scene (declare it with an obj line)", ln)
            if set(b["who"]) & set(b["patient"] + b["target"]):
                _e(errors, "beat_self", "an actor cannot be its own patient / target", ln)
            if len(set(b["who"])) != len(b["who"]):
                _e(errors, "beat_self", "repeated id in who", ln)
            if b["text"] is not None:
                if b["motion"] not in TEXT_MOTIONS:
                    _e(errors, "beat_text", "text only on say / think beats", ln)
                if len(b["text"].split()) > TEXT_MAX_WORDS:
                    _e(errors, "beat_text_len", f"text has {len(b['text'].split())} words; at most {TEXT_MAX_WORDS}", ln)
                if b["text"] != b["text"].lower():
                    _e(errors, "beat_text_case", "text must be lowercase", ln)
            if len(b["verb"].split()) > 3:
                _e(errors, "beat_verb", "verb is 1-3 words", ln)
            if b["sync"] and bi == 0:
                _e(errors, "beat_sync_first", "the first beat of a scene cannot carry '&'", ln)
            if n_sent is not None and b["s"] >= n_sent:
                _e(errors, "beat_s", f"s{b['s']} but the story has {n_sent} sentences", ln)
            sc["beats"].append(b)
        if is_story and r.parsed:
            for o in r.parsed["objs"]:
                if o.get("anim") == "patrol":
                    _e(errors, "story_patrol", f"obj {o['id']}: ~patrol is not used in stories (beats carry motion); use the idle anim")
        parsed["scenes"].append(sc)
    return Result(not errors, parsed, errors)


def to_text(p):
    if p["none"]:
        return "none"
    out = []
    for si, sc in enumerate(p["scenes"]):
        if si:
            out.append("scene")
        out.append(sc["v4_text"])
        for role in SURROUND_ROLES:
            if role in sc["surround"]:
                out.append(f"surround {role}: " + ", ".join(sc["surround"][role]))
        for b in sc["beats"]:
            s = f"beat {','.join(b['who'])}: {b['motion']}"
            if b["patient"]:
                s += " " + ",".join(b["patient"])
            if b["rel"]:
                s += f" {b['rel']} {','.join(b['target'])}"
            s += f' "{b["verb"]}" s{b["s"]}' + (" &" if b["sync"] else "") + (f' "{b["text"]}"' if b["text"] else "")
            out.append(s)
    return "\n".join(out)


def canonicalise(text):
    """canonical direction on every scene's rel lines, surround roles in canonical order (validator output is otherwise unchanged)"""
    r = validate(text, allow_legacy_dir=True, check_lint=False)
    if r.parsed is None or r.parsed["none"]:
        return text.strip()
    for sc in r.parsed["scenes"]:
        sc["v4_text"] = canonical_direction(sc["v4_text"])
    return to_text(r.parsed)


def surround_lines(text):
    """the surround lines of a (single-scene) output, in canonical order"""
    return [l.strip() for l in text.splitlines() if l.strip().startswith("surround ")]


if __name__ == "__main__":
    import sys, json
    r = validate(sys.stdin.read())
    print(json.dumps({"ok": r.ok, "errors": r.errors}, indent=1))
