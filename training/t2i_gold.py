"""Programmatic gold for T2I-CompBench spatial / 3d_spatial template prompts  ('a <X> <relation phrase> a <Y>').
The gold is derived ONLY from the template text with the regex below (no model involved).
Relation phrase -> canonical triple (subject, rel, object) + the set of acceptable labeller relations."""
import re

PHRASES = [  # phrase, canonical relation (X rel Y), accepted set for (X ? Y) -- inverse accepted as (Y ?' X)
    ("on the left of", "left_of", {"left_of"}),
    ("on the right of", "right_of", {"right_of"}),
    ("on the top of", "on", {"on", "above"}),
    ("on the bottom of", "under", {"under"}),
    ("on side of", "next_to", {"next_to", "near"}),
    ("on the side of", "next_to", {"next_to", "near"}),
    ("next to", "next_to", {"next_to", "near"}),
    ("near", "near", {"near", "next_to"}),
    ("in front of", "in_front_of", {"in_front_of"}),
    ("behind", "behind", {"behind"}),
    ("hidden by", "behind", {"behind"}),          # X hidden by Y  ==  X behind Y
]
INV = {"left_of": "right_of", "right_of": "left_of", "behind": "in_front_of", "in_front_of": "behind", "on": "under", "under": "on",
       "above": "under", "next_to": "next_to", "near": "near"}
_RE = re.compile(r"a (.+?) (" + "|".join(re.escape(p[0]) for p in sorted(PHRASES, key=lambda p: -len(p[0]))) + r") an? (.+)")


def derive(text):
    m = _RE.fullmatch(text.strip().lower())
    if not m:
        return None
    x, phrase, y = m.groups()
    canon, acc = next((c, a) for p, c, a in PHRASES if p == phrase)
    xid = re.sub(r"[^a-z0-9]", "", x)[:12] or "x"
    yid = re.sub(r"[^a-z0-9]", "", y)[:12] or "y"
    if xid == yid:
        yid = yid[:10] + "_2"
    gold_text = f"setting: none | time: day | weather: clear\nobj {xid}: {x}\nobj {yid}: {y}\nrel {xid} {canon} {yid}"
    return {"x": x, "y": y, "phrase": phrase, "rel": canon, "accept": acc, "text": gold_text}
