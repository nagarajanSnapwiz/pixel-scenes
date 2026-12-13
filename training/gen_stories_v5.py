"""Generate open-ended short stories for SPEC v5 (stage A: text only; labels come from label_story_v5.py).

Every story gets a deterministic BRIEF from its seed: sentence count (2-7), scene count (1-4), cast (1-5 actors drawn from the sprite
vocabulary categories in data/vocab_v5/categories.json: person / animal / fantasy / robot / vehicle / object), settings (indoor, outdoor,
underwater, space, cave ...), props (vocab objects), style, and 0-2 deliberate hard phenomena at controlled rates.
gpt-6-luna writes K stories per call from K briefs.  Cached per call (sha256 of the briefs), resumable.

    python gen_stories_v5.py --start 0 --n 50 --out data/story_v5/gen_pilot.jsonl          # training seeds: 0 ... 99999
    python gen_stories_v5.py --start 900000 --n 100 --out data/story_v5/gen_test.jsonl     # test seeds: 900000+ (never in training)
Rows: {sid, seed, brief, text, sentences}.  Stories that echo the animal-rigs eval sets or the fewshot-extract luna stories are dropped
(dedupe_v5.py does the check; it is also applied here).
"""
import argparse, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor
from v5_common import VOCAB_DIR, STORY, call, cache_file, sha, split_sentences, write_jsonl, BudgetExceeded, spent

PROMPT_VERSION = "gen5-b"
K = 10

SETTINGS = {
    "outdoor": ["meadow", "pine forest", "sunny beach", "sandy desert", "snowy mountain slope", "farmyard", "city street", "town park",
                "river bank", "jungle", "swamp", "rocky island", "harbor", "playground", "market square", "orchard", "vegetable garden",
                "country road", "campsite", "lake shore", "savanna", "bamboo grove", "castle courtyard", "village square", "rooftop",
                "train platform", "bridge over a river", "volcano slope", "autumn woods", "flower field", "zoo", "racetrack",
                "construction site", "pumpkin patch", "frozen lake", "waterfall pool", "canyon", "graveyard at night", "fairground",
                "airfield", "football field", "parking lot", "ski slope", "cliff top", "rice field", "oasis", "ruined temple"],
    "indoor": ["kitchen", "bakery", "library", "classroom", "attic", "toy shop", "museum hall", "train carriage", "castle hall",
               "wizard's tower room", "laboratory", "greenhouse", "barn", "garage", "hospital room", "candy factory", "bedroom",
               "living room", "restaurant", "supermarket", "gym", "music room", "workshop", "throne room", "post office",
               "pet shop", "art studio", "bathroom", "ballroom", "spaceship cabin", "robot factory", "theater stage",
               "basement", "diner", "flower shop", "fire station", "clock tower room", "pirate ship cabin", "bank vault", "dungeon"],
    "underwater": ["coral reef", "sunken pirate ship", "kelp forest", "deep sea trench", "underwater cave", "lagoon floor",
                   "shipwreck", "underwater city", "rock pool"],
    "space": ["moon surface", "space station", "alien planet", "asteroid field", "rocket cabin", "Mars crater", "ice planet",
              "starship bridge", "alien jungle"],
    "cave": ["crystal cave", "ice cave", "dragon's lair", "mine tunnel", "bat cave", "lava cave", "goblin tunnel", "sea cave",
             "underground river"],
}
SETTING_W = {"outdoor": 0.45, "indoor": 0.30, "underwater": 0.09, "space": 0.07, "cave": 0.09}
ACTOR_W = {"person": 0.33, "animal": 0.38, "fantasy": 0.14, "robot": 0.07, "vehicle": 0.05, "object": 0.03}
THEME_W = {"person": 0.38, "animal": 0.40, "fantasy": 0.14, "robot": 0.08}
PROP_CATS = ["object", "object", "object", "food", "furniture", "plant", "structure", "nature"]
PHENOMENA = {
    "pronoun_chain": "refer to the same characters mostly with pronouns (he / she / it / they) across several sentences",
    "passive": "put at least one action in the passive voice with the doer named (\"the ball was kicked by the robot\")",
    "negation": "include an action that does NOT happen (\"did not run\", \"never looked back\")",
    "modal": "include a wish / plan / possibility that does not happen in the story (\"wanted to fly\", \"could have jumped\", \"planned to\")",
    "phrasal": "use phrasal verbs (run off, climb up, pick up, sneak away, look around, set off)",
    "synonyms": "vary the verbs with near-synonyms and refer to one character with different descriptions (\"the pup\", \"the little dog\")",
    "dialogue": "include a short line of quoted dialogue with a speech verb",
    "names": "give a character a name with its kind (\"Rosie the hedgehog\", \"a robot called Bolt\") and use the name later",
    "group": "include a group or plural characters acting together (\"three ducks\", \"the crowd of kids\", \"they all\")",
    "clauses": "join actions with while / as / after / before / when in multi-clause sentences",
    "handling": "include carrying, giving, pushing or pulling an object between characters",
    "thinking": "include a character thinking or wondering something (\"she wondered if ...\")",
    "odd_verb": "include one unusual action that is not plain movement (juggle, knit, sneeze, polish, bake, paint, vacuum)",
}
STYLES = ["simple children's picture book, past tense", "storybook, past tense", "present tense narration", "plain modern prose, past tense",
          "playful and funny, past tense", "short and simple, present tense", "fairy-tale tone, past tense", "adventure tone, past tense"]


def load_cats():
    return json.load(open(f"{VOCAB_DIR}categories.json"))


def wpick(rng, weights):
    r, acc = rng.random(), 0.0
    for k, w in weights.items():
        acc += w
        if r < acc:
            return k
    return list(weights)[-1]


def word(rng, cats, cat, p_rare=0.18):
    d = cats[cat]
    pool = d["common"] if (rng.random() >= p_rare or not d["rare"]) else d["rare"]
    return rng.choice(pool)


def brief(seed, cats):
    rng = random.Random(f"v5story|{seed}")
    n_sent = rng.choice([2, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 7])
    sc = wpick(rng, {1: 0.62, 2: 0.25, 3: 0.09, 4: 0.04})
    n_scenes = max(1, min(sc, n_sent // 2 if n_sent >= 4 else 1, 4))
    n_act = wpick(rng, {1: 0.14, 2: 0.38, 3: 0.26, 4: 0.13, 5: 0.09})
    theme = wpick(rng, THEME_W)                       # a dominant category, so casts are coherent but mixed
    cast = []
    for i in range(n_act):
        c = theme if rng.random() < 0.6 else wpick(rng, ACTOR_W)
        cast.append(word(rng, cats, c))
    places = []
    for _ in range(n_scenes):
        cat = wpick(rng, SETTING_W)
        places.append(rng.choice(SETTINGS[cat]))
    props = [word(rng, cats, rng.choice(PROP_CATS), p_rare=0.05) for _ in range(rng.choice([0, 1, 1, 2, 2, 3]))]
    k = wpick(rng, {0: 0.25, 1: 0.45, 2: 0.30})
    phen = rng.sample(sorted(PHENOMENA), k)
    time = rng.choice(["", "", "", "at night", "at dawn", "in the evening", "on a rainy day", "on a snowy day", "on a foggy morning"])
    return {"seed": seed, "n_sent": n_sent, "n_scenes": n_scenes, "cast": cast, "places": places, "props": props, "phenomena": phen,
            "style": rng.choice(STYLES), "time": time}


INSTR = """You write very short stories that a 2D pixel-art animation engine will act out. Each story follows its BRIEF exactly.
Rules for every story:
- Exactly the requested number of sentences (a sentence ends with . ! or ?; do not use abbreviations like Mr. or Dr.).
- Characters: use the given kinds (you may add a simple adjective, a name, or make one a small group). Every character should DO
  visible things: move, chase, hide, carry, give, eat, talk, look, sit, jump, fly, swim, dance ... Mix verbs; avoid repeating one verb.
- Places: if the brief lists several places, the story moves through them in order (one place per part of the story), saying where
  the characters go. With one place, everything happens there.
- Use the given props, time and weather only if they fit the place naturally (no rain on the moon); leave them out otherwise.
- Keep it coherent and physically sensible (fantasy characters and robots may do magic or odd things); concrete and easy to picture;
  no abstract morals, no long descriptions.
- Follow the hard phenomena requested for that story naturally (they test a story-understanding model).
- Plain English, 6-22 words per sentence. Varied openings; do not start every story with "Once upon a time".
Return JSON {"stories": [{"id": <brief number>, "text": "<the story>"}]}, one per brief, same order."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["stories"], "properties": {"stories": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["id", "text"], "properties": {"id": {"type": "integer"}, "text": {"type": "string"}}}}}}


def fmt_brief(i, b):
    s = [f"### Brief {i}", f"sentences: {b['n_sent']}", f"characters: {', '.join(b['cast'])}",
         f"place{'s in order' if len(b['places']) > 1 else ''}: {' -> '.join(b['places'])}" + (f" ({b['time']})" if b["time"] else "")]
    if b["props"]:
        s.append(f"props: {', '.join(b['props'])}")
    s.append(f"style: {b['style']}")
    if b["phenomena"]:
        s.append("hard phenomena: " + "; ".join(PHENOMENA[p] for p in b["phenomena"]))
    return "\n".join(s)


def gen_call(briefs, effort):
    key = sha("gpt-6-luna", effort, PROMPT_VERSION, json.dumps(briefs, sort_keys=True))
    p = cache_file("story_gen", key)
    if os.path.exists(p):
        return json.load(open(p))
    user = "\n\n".join(fmt_brief(i + 1, b) for i, b in enumerate(briefs))
    d, u = call("story_gen", INSTR, user, SCHEMA, effort=effort, max_out=12000, n_items=len(briefs))
    json.dump(d, open(p, "w"))
    return d


def generate(start, n, effort="none", workers=8):
    from dedupe_v5 import Deduper
    cats = load_cats()
    briefs = [brief(s, cats) for s in range(start, start + n)]
    chunks = [briefs[i:i + K] for i in range(0, len(briefs), K)]
    rows = []

    def work(ch):
        try:
            return ch, gen_call(ch, effort)
        except BudgetExceeded as e:
            print(e, file=sys.stderr); return ch, None
        except Exception as e:  # noqa
            print(f"gen failed: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr); return ch, None

    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for ch, d in ex.map(work, chunks):
            done += 1
            if done % 50 == 0:
                print(f"[gen] {done}/{len(chunks)} calls, spent ${spent():.3f}", flush=True)
            if not d:
                continue
            got = {int(x["id"]): x["text"].strip() for x in d["stories"]}
            for i, b in enumerate(ch):
                t = got.get(i + 1)
                if t:
                    t = re.sub(r"\s+", " ", t)
                    rows.append({"sid": f"st{b['seed']:06d}", "seed": b["seed"], "brief": b, "text": t, "sentences": split_sentences(t)})
    dd = Deduper()
    keep, drop = [], []
    for r in rows:
        why = dd.check(r["text"])
        (drop if why else keep).append(r if not why else {**r, "dropped": why})
        if not why:
            dd.add(r["text"])
    return keep, drop


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True); ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--effort", default="none"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    keep, drop = generate(a.start, a.n, a.effort, a.workers)
    write_jsonl(a.out, keep)
    write_jsonl(a.out.replace(".jsonl", "_dropped.jsonl"), drop)
    ns = [len(r["sentences"]) for r in keep]
    ok = sum(len(r["sentences"]) == r["brief"]["n_sent"] for r in keep)
    print(json.dumps({"kept": len(keep), "dropped": len(drop), "sent_count_matches_brief": ok, "spent_total_usd": round(spent(), 4)}))
