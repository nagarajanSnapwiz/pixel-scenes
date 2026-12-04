"""Build webapp/pixel-scene/vocab_priors.json: per-word default animation + horizon shape, classified by an LLM (OpenAI gpt-6-luna).
usage: build_vocab_priors.py [--batch 200] [--workers 4]   (reads OPENAI_API_KEY from the project .env; never prints it)
Raw per-batch responses are cached in constrained_work/priors_raw/ so reruns are free."""
import argparse, json, os, sys, time, concurrent.futures as cf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
VOCAB = f"{ROOT}/data/caption_corpora/raw/mini-pixel-art/vocab.json"
OUT = f"{ROOT}/webapp/pixel-scene/vocab_priors.json"
RAW = f"{HERE}/constrained_work/priors_raw"
MODEL = "gpt-6-luna"
ANIMS = ("breathe", "sway", "bob", "flicker")
SHAPES = ("jagged", "rolling", "blocky", "spiky", "flat")

PROMPT = """You label words from a pixel-art caption vocabulary for a 2D scene renderer.
For each word below that can be the HEAD NOUN of a drawable sprite (a thing: animal, person, plant, vehicle, building, object, ...), decide:

1. anim = default idle animation of that thing:
   - "breathe": a living creature (animal, person, humanoid, monster, bird, fish, insect, ghost, dragon ...)
   - "sway": plants and flexible/wind-blown things (tree, flower, grass, bush, flag, banner, curtain, kite, ribbon ...)
   - "bob": boats and things that float on water (boat, ship, raft, buoy, duck-toy, lily pad ...)
   - "flicker": fire and light sources (fire, flame, candle, torch, lantern, lamp, campfire, star, neon ...)
   - "none": everything rigid or inanimate (house, car, sword, chair, rock, castle, robot, statue ...)
   Never output "patrol". Judge the noun's usual sense.
2. shape = ONLY if the noun can be a distant backdrop silhouette along the horizon (mountain, dune, skyline, forest, hill, cliff, city, volcano, ridge, castle-on-horizon ...): the outline of that backdrop, one of
   "jagged" (mountains, cliffs, rocky ridges), "rolling" (hills, dunes, waves of forest, meadows), "blocky" (city/skyline, buildings, ruins), "spiky" (pine forest, spires, crystals, fir trees), "flat" (plains, desert, sea horizon, mesa).
   Otherwise shape = null.

Skip words that are not nouns (adjectives, verbs, prepositions, colours, numbers, style words) and nouns that cannot be a sprite (abstract nouns, materials, textures).
Return ONLY JSON of the form {"items": [{"w": "<word>", "a": "<anim>", "s": "<shape or null>"}, ...]} listing every qualifying noun (include "none" anim entries too; omit non-nouns).

Words:
"""


def load_env():
    for l in open(f"{ROOT}/.env"):
        l = l.strip()
        if "=" in l and not l.startswith("#"):
            k, v = l.split("=", 1)
            os.environ[k.strip()] = v.strip().strip('"').strip("'")


def run_batch(client, i, words, retries=4):
    path = f"{RAW}/batch_{i:03d}.json"
    if os.path.exists(path):
        return json.load(open(path))
    for att in range(retries):
        try:
            r = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": PROMPT + json.dumps(words)}],
                                               response_format={"type": "json_object"})
            d = {"words": words, "content": r.choices[0].message.content, "usage": r.usage.model_dump()}
            json.loads(d["content"])
            json.dump(d, open(path, "w"))
            return d
        except Exception as e:   # noqa
            print(f"batch {i} attempt {att + 1} failed: {type(e).__name__}", file=sys.stderr)
            time.sleep(2 + 3 * att)
    raise RuntimeError(f"batch {i} failed")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--batch", type=int, default=200); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    load_env()
    from openai import OpenAI
    client = OpenAI()
    os.makedirs(RAW, exist_ok=True)
    words = sorted(json.load(open(VOCAB)).keys())
    batches = [words[i:i + a.batch] for i in range(0, len(words), a.batch)]
    if a.limit:
        batches = batches[:a.limit]
    with cf.ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda ib: run_batch(client, *ib), enumerate(batches)))
    anim, shape, tot = {}, {}, {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    vocab = set(words); n_items = 0; n_none = 0; bad = 0
    for d in res:
        u = d["usage"]
        tot["prompt_tokens"] += u["prompt_tokens"]; tot["completion_tokens"] += u["completion_tokens"]
        tot["reasoning_tokens"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        for it in json.loads(d["content"]).get("items", []):
            w, an, sh = it.get("w"), it.get("a"), it.get("s")
            if w not in vocab or w not in d["words"]:
                bad += 1; continue
            n_items += 1
            if an in ANIMS:
                anim[w] = an
            elif an == "none":
                n_none += 1
            else:
                bad += 1
            if sh in SHAPES:
                shape[w] = sh
    out = {"version": 1, "anim": dict(sorted(anim.items())), "shape": dict(sorted(shape.items()))}
    json.dump(out, open(OUT, "w"), separators=(",", ":"), ensure_ascii=False)
    print(json.dumps({"batches": len(batches), "nouns_labelled": n_items, "none": n_none, "bad_items": bad, "anim": len(anim), "shape": len(shape), "usage": tot,
                      "bytes": os.path.getsize(OUT)}))


if __name__ == "__main__":
    main()
