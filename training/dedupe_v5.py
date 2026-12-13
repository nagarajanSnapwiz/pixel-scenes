"""Keep v5 stories clear of the animal-rigs eval sets and the fewshot-extract luna stories (both read-only), and of each other.

Reference text: every string of >= 4 words in ~/experiments/animal-rigs/motion/eval/*.json (narrations, held-out, silver / stress
stories, judge logs) + every sentence of fewshot-extract/data/raw/luna/{stories,pilot}.jsonl.
A story is rejected if (a) one of its sentences with >= 5 words equals a reference sentence (normalised: lowercase, letters/digits only), or
(b) >= 40% of its word 6-grams occur in the reference, or (c) the same holds against stories already accepted (near-duplicate).
"""
import glob, json, os, re

EXP = os.path.expanduser("~/experiments")
REF_GLOBS = [f"{EXP}/animal-rigs/motion/eval/*.json"]
REF_JSONL = [f"{EXP}/fewshot-extract/data/raw/luna/stories.jsonl", f"{EXP}/fewshot-extract/data/raw/luna/pilot.jsonl"]


def norm(s):
    return " ".join(re.findall(r"[a-z0-9']+", s.lower()))


def sents(t):
    return [x for x in re.split(r"(?<=[.!?])[\"')”]*\s+", t) if x.strip()]


def grams(t, n=6):
    w = norm(t).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


class Deduper:
    def __init__(self):
        texts = []

        def walk(o):
            if isinstance(o, str):
                if len(o.split()) >= 4:
                    texts.append(o)
            elif isinstance(o, dict):
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        for g in REF_GLOBS:
            for f in sorted(glob.glob(g)):
                try:
                    walk(json.load(open(f)))
                except Exception:  # noqa
                    pass
        for f in REF_JSONL:
            if os.path.exists(f):
                for l in open(f):
                    r = json.loads(l)
                    texts += r.get("sentences", [])
        self.ref_sent = {norm(s) for t in texts for s in sents(t) if len(norm(s).split()) >= 5}
        self.ref_grams = set()
        for t in texts:
            self.ref_grams |= grams(t)
        self.own_grams = {}
        self.own_sent = set()
        self.n_ref_texts = len(texts)

    def check(self, text):
        ss = [norm(s) for s in sents(text)]
        if any(s in self.ref_sent for s in ss if len(s.split()) >= 5):
            return "eval_sentence"
        g = grams(text)
        if g and len(g & self.ref_grams) / len(g) >= 0.4:
            return "eval_ngram"
        if any(s in self.own_sent for s in ss if len(s.split()) >= 8):
            return "dup_sentence"
        if g:
            hits = {}
            for x in g:
                for sid in self.own_grams.get(x, ()):
                    hits[sid] = hits.get(sid, 0) + 1
            if hits and max(hits.values()) / len(g) >= 0.4:
                return "dup_ngram"
        return None

    def add(self, text, sid=None):
        sid = sid if sid is not None else len(self.own_sent)
        for s in sents(text):
            if len(norm(s).split()) >= 8:
                self.own_sent.add(norm(s))
        for x in grams(text):
            self.own_grams.setdefault(x, []).append(sid)
