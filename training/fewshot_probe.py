"""Build the horizon probe set + regression set for the few-shot prompting experiment (FEWSHOT.md)."""
import json, random, re, sys, collections
from gen_lib import ROOT, LABELS, read_jsonl
sys.path.insert(0, f"{ROOT}/experiments/scene_graph")
import splits as S

DATA = f"{ROOT}/data/scene_graph/splits/"
train = {S.clean(r["text"]).lower() for r in read_jsonl(DATA + "train_inputs.jsonl")}
train_groups = {r["group"] for r in read_jsonl(DATA + "train_inputs.jsonl")}
# backdrop noun (canonical) -> regex.  Keyword selection only picks the eval set.
# one regex per backdrop kind; named group n = the backdrop head noun as written.  Keyword selection only picks the eval set.
BACK = {
    "dune": r"\b(?P<n>dunes?)\b", "skyline": r"\b(?P<n>skylines?|city ?scapes?)\b", "hill": r"\b(?P<n>hills?|hillsides?)\b",
    "treeline": r"\b(?P<n>tree ?lines?)\b", "mountain": r"\b(?P<n>mountains?|peaks?|ridges?)\b",
    "horizon": r"\b(?P<n>horizon)\b",
    "forest": r"\b(?P<n>forest|woods)\b(?= (in|on|at|behind) the (background|distance|horizon)| (in the distance|behind))",
    "background": r"\b(?P<n>city|town|village|buildings?|castle|forest|mountains?|hills?)\b(?= (in|at|on) the (background|distance))|\bdistant (?P<n2>mountains?|hills?|city|town|buildings?|forest)\b",
}
RX = {k: re.compile(v, re.I) for k, v in BACK.items()}


def backdrop_terms(text):
    """-> list of (kind, noun, preceding-words) found in text"""
    out = []
    low = text.lower()
    for k, rx in RX.items():
        for m in rx.finditer(low):
            n = m.groupdict().get("n") or m.groupdict().get("n2")
            pre = re.findall(r"[a-z]+", low[:m.start("n") if m.groupdict().get("n") else m.start("n2")])[-2:]
            out.append((k, n, pre))
    return out


def backdrop_nouns(text):
    return sorted({k for k, _, _ in backdrop_terms(text)})


def build(seed=7):
    rng = random.Random(seed)
    cands = []  # (text, source)
    for sp in ("dev", "test"):
        for r in read_jsonl(DATA + f"{sp}_inputs.jsonl"):
            cands.append((r["text"], f"{sp}:{r['source']}"))
    # held-out filtered pools: Pick-a-Pic (filtered) and COCO val / localized narratives whose group hashes to dev/test, and not in train
    pool = S.load_pool()
    for p in pool:
        if p["source"] in ("pickapic", "coco", "localized_narratives") and S.bucket(p["group"]) != "train" and p["group"] not in train_groups:
            cands.append((p["text"], f"pool:{p['source']}"))
    seen, out = set(), []
    for t, s in cands:
        t = S.clean(t); k = t.lower()
        if k in seen or k in train or len(t.split()) > 45 or len(t) > 400 or S.is_nsfw(t): continue
        seen.add(k)
        b = backdrop_nouns(t)
        if b: out.append({"text": t, "source": s, "backdrop": b})
    print("candidates", len(out), collections.Counter(x["source"].split(":")[0] for x in out), collections.Counter(b for x in out for b in x["backdrop"]))
    return out

if __name__ == "__main__":
    out = build()
    json.dump(out, open("runs/fewshot/probe_candidates.json", "w"), indent=0)


OWN = [
 "a lone traveler resting in the desert with endless sand dunes behind him",
 "a red fox walking through a snowy field with a dark pine treeline in the distance",
 "a cozy cabin beside a lake with rolling hills in the background",
 "a glowing city skyline at night with a full moon above it",
 "a sailboat on calm water with a distant mountain range at sunset",
 "a farmer standing in a wheat field with a forest on the horizon",
 "a wide desert at dawn with tall dunes stretching to the horizon",
 "a little robot on a rooftop watching the downtown skyline at dusk",
 "a herd of sheep grazing on green rolling hills",
 "a skateboarder in an empty parking lot with a skyline in the background",
 "two hikers on a trail with snowy mountains in the distance",
 "a vineyard with a small villa and hills behind it",
 "a lone tree in a barren field with a dark treeline in the background",
 "a motorcycle on a desert highway with sand dunes on both sides",
 "a bridge over a river with a futuristic city skyline in the background",
]
EXCL = ("lava specs", "climb a mountain", "movie dune", "sandworm", "dune pattern", "on a sand dune", "four floor", "skiing down", "snowboards down",
        "riding down a hill", "going down a hill", "skier going down", "skis", "tents", "tree on a hill", "tree on a hill top", "hill top", "mountain top")
CAPS = {"mountain": 13, "hill": 12, "skyline": 10, "background": 8, "horizon": 7, "dune": 6, "forest": 2, "treeline": 1}


def select(seed=7):
    cands = json.load(open("runs/fewshot/probe_candidates.json"))
    rng = random.Random(seed); rng.shuffle(cands)
    cands.sort(key=lambda x: not x["source"].startswith(("dev", "test")))      # dev/test first
    cnt = collections.Counter(); out = []
    for c in cands:
        if any(w in c["text"].lower() for w in ("camel", "bench", "umbrella")): continue     # few-shot overlap
        if any(w in c["text"].lower() for w in EXCL): continue     # manual curation: keyword hit is not a distant backdrop (object / film title / the ground slope itself)
        k = min(c["backdrop"], key=lambda b: cnt[b] / CAPS[b])
        if all(cnt[b] >= CAPS[b] for b in c["backdrop"]): continue
        cnt[k] += 1; out.append(c)
        if len(out) >= 60: break
    probe = [{**c, "terms": backdrop_terms(c["text"])} for c in out]
    probe += [{"text": t, "source": "own", "backdrop": backdrop_nouns(t), "terms": backdrop_terms(t)} for t in OWN]
    reg = read_jsonl(LABELS + "dev.jsonl")
    reg = random.Random(1).sample(reg, 150)
    json.dump(probe, open("runs/fewshot/probe.json", "w"), indent=1)
    json.dump([{"id": r["id"], "source": r["source"], "input": r["input"], "output": r["output"]} for r in reg], open("runs/fewshot/regression.json", "w"), indent=1)
    print(len(probe), collections.Counter(p["source"].split(":")[0] for p in probe), collections.Counter(b for p in probe for b in p["backdrop"]))
    print(collections.Counter(r["source"] for r in reg))
    return probe

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "select":
    for p in select(): print(p["source"], "|", p["text"][:130], "|", [(n) for _, n, _ in p["terms"]])
