"""Validator / parser / serialiser for the scene-graph format v4 (SPEC v3 + `~anim` on objs, `~shape` on the `far` layer, new relation set).
New file, now a thin wrapper over validate.validate(version=4, allow_legacy_dir=True) (the grammar checks live in validate.py); it adds the soft
`rel_legacy` error and accepts landscape-only scenes (0 obj lines, >= 1 layer line).

    from validate_v4 import validate, parse, to_text
    res = validate(text)      # validate.Result(ok, parsed, errors, oov)

Grammar (v4):
    setting: <words> | time: <day|night|dawn|dusk> | weather: <clear|rain|snow|fog|storm>
    layer <role>: <words>[ ~<shape>]            # ~shape REQUIRED on `far`, FORBIDDEN on other roles; shape in SHAPES
    obj <id>: <caption>[ x<N>] [<size>] ~<anim> # anim REQUIRED, in ANIMS
    rel <id> <relation> <id|layer-role>         # relation in RELATIONS (v4); `faces` obj->obj only; layer targets only with on/in/above/under/near
Legacy relations `right_of` / `in_front_of` are reported as the (soft) error `rel_legacy`; use canon_rel() to swap them into left_of / behind.
Parsed dict = validate.py's parsed dict + objs[i]["anim"] and layers[i]["shape"] (None unless far).
"""
import json
from validate import (Result, validate as _base_validate, load_vocab, head_noun, LINT_CODES, LAYER_RELATIONS, ANIMS, SHAPES,
                      RELATIONS_V4 as RELATIONS, LEGACY_DIR as LEGACY_RELATIONS)   # LEGACY_RELATIONS: `a right_of b` == `b left_of a`
INVERSE = {"left_of": "right_of", "right_of": "left_of", "behind": "in_front_of", "in_front_of": "behind", "above": "under", "under": "above"}
SOFT = frozenset({"oov", "rel_legacy", *LINT_CODES})
FAR_ROLE = "far"


def canon_rel(a, r, b):
    """swap legacy relations: (a right_of b) -> (b left_of a), (a in_front_of b) -> (b behind a); others unchanged"""
    if r in LEGACY_RELATIONS:
        return b, LEGACY_RELATIONS[r], a
    return a, r, b


def validate(text, vocab=None):
    """thin wrapper over validate.validate(version=4) (the shared v4 grammar checks live there):
    legacy right_of / in_front_of are tolerated by the base validator and reported here as the soft error `rel_legacy`;
    a scene with 0 obj lines is valid when it has >= 1 layer line (landscape-only, SPEC v4)."""
    r = _base_validate(text or "", vocab, version=4, allow_legacy_dir=True)
    if r.parsed is None or r.parsed["none"]:
        return r
    errors = [e for e in r.errors if not (e["code"] == "no_objs" and r.parsed["layers"])]
    ln = {i + 1: l.strip() for i, l in enumerate((text or "").strip().splitlines())}
    for rel in r.parsed["rels"]:
        if rel["rel"] in LEGACY_RELATIONS:
            errors.append({"code": "rel_legacy", "msg": f"relation '{rel['rel']}' is no longer emitted; swap into '{LEGACY_RELATIONS[rel['rel']]}'", "line": None})
    return Result(not errors, r.parsed, errors, r.oov)


def parse(text, vocab=None):
    r = validate(text, vocab)
    if not r.ok:
        raise ValueError("; ".join(e["msg"] for e in r.errors))
    return r.parsed


def to_text(p):
    """canonical serialisation (inverse of parse)"""
    if p["none"]:
        return "none"
    out = [f"setting: {p['setting'] or 'none'} | time: {p['time']} | weather: {p['weather']}"]
    out += [f"layer {l['role']}: {' '.join(l['words'])}" + (f" ~{l['shape']}" if l.get("shape") else "") for l in p["layers"]]
    out += [f"obj {o['id']}: {o['caption']}" + (f" x{o['count']}" if o["count"] > 1 else "") + f" [{o['size']}] ~{o['anim']}" for o in p["objs"]]
    out += [f"rel {r['a']} {r['rel']} {r['b']}" for r in p["rels"]]
    return "\n".join(out)


if __name__ == "__main__":
    import sys
    r = validate(sys.stdin.read())
    print(json.dumps({"ok": r.ok, "errors": r.errors, "parsed": r.parsed}, indent=1))
