"""Categorise the sprite vocabulary (mini-pixel-art vocab.json, 10.9k words) into seed classes for story generation.

One cheap gpt-6-luna pass (effort none, 500 words per call), cached.  Output: data/vocab_v5/categories.json
    {"<category>": {"common": [...], "rare": [...]}, ...}
Only words that are in the vocab are kept (the model may only *select*, never invent).
"""
import json, os
from v5_common import VOCAB_DIR, load_vocab, call, cache_file, sha

CATS = ["person", "animal", "fantasy", "robot", "vehicle", "object", "furniture", "plant", "food", "structure", "nature", "place"]
INSTR = """You sort words from a pixel-art sprite caption vocabulary. For each word that is a concrete, drawable NOUN in its usual sense, give one
category:
- person: a human or human role/occupation (girl, farmer, knight, astronaut, chef, pirate)
- animal: a real animal, bird, fish, insect (fox, owl, shark, beetle)
- fantasy: a mythical / fictional creature or being (dragon, unicorn, goblin, ghost, fairy, mermaid, alien, monster, wizard)
- robot: a robot, android, mech, automaton
- vehicle: car, boat, train, rocket, bicycle, airship, cart ...
- object: a portable thing that a character could hold, carry, push, give or use (ball, sword, lantern, book, key, basket, box)
- furniture: furniture, appliances and large indoor fixtures (sofa, table, bed, oven, bookshelf, piano)
- plant: plants, trees, flowers, mushrooms
- food: food and drink
- structure: buildings and built things (house, tower, bridge, castle, tent, fence, well, windmill)
- nature: natural features (rock, boulder, mountain, volcano, waterfall, cloud, log, crystal, coral)
- place: a word naming a setting / location where a scene happens (kitchen, beach, forest, cave, library, station, desert, space)
Also set common=true if the word is an everyday word most 10-year-olds know, false if it is rare / technical / obscure.
Skip adjectives, verbs, colours, materials, clothing, body parts, abstract nouns, plurals of words already listed and anything not drawable.
Return JSON {"items": [{"w": <word>, "c": <category>, "common": <bool>}]} with ONLY the qualifying words."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {"items": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["w", "c", "common"],
    "properties": {"w": {"type": "string"}, "c": {"type": "string", "enum": CATS}, "common": {"type": "boolean"}}}}}}


def main():
    vocab = sorted(w for w in load_vocab() if w.isalpha() or "-" in w)
    out = {c: {"common": set(), "rare": set()} for c in CATS}
    vs = set(vocab)
    from concurrent.futures import ThreadPoolExecutor
    chunks = [vocab[i:i + 500] for i in range(0, len(vocab), 500)]

    def run(ch):
        p = cache_file("vocab_cat", sha("v1", *ch))
        if os.path.exists(p):
            return json.load(open(p))
        d, _ = call("vocab_cat", INSTR, "Words:\n" + "\n".join(ch), SCHEMA, effort="none", max_out=16000, n_items=len(ch))
        json.dump(d, open(p, "w"))
        return d

    with ThreadPoolExecutor(6) as ex:
        for d in ex.map(run, chunks):
            for x in d["items"]:
                if x["w"] in vs:
                    out[x["c"]]["common" if x["common"] else "rare"].add(x["w"])
    os.makedirs(VOCAB_DIR, exist_ok=True)
    res = {c: {k: sorted(v) for k, v in d.items()} for c, d in out.items()}
    json.dump(res, open(f"{VOCAB_DIR}categories.json", "w"), indent=0)
    for c, d in res.items():
        print(c, len(d["common"]), len(d["rare"]), d["common"][:12])


if __name__ == "__main__":
    main()
