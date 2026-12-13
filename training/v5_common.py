"""Shared helpers for the SPEC v5 data pipeline (surround add-on labels, open-ended stories, test sets, SFT v5).

Paths
    V4_DATA   read-only v4 data (labels, sft_v4) in $SCENE_PROJECT/data/scene_graph   (default ~/experiments/scene-project)
    OUT_DATA  everything new lives under pixel-scenes/data/  (scene_graph/{cache_v5,labels_v5,sft_v5}, story_v5/, vocab_v5/)
    VOCAB     the sprite-model (AnticPan/mini-pixel-art) caption vocabulary, $SCENE_PROJECT/data/caption_corpora/raw/mini-pixel-art/vocab.json
              (the same file validate.py / label_v4.py use; the web diffuser worker fetches the identical vocab.json from the model repo)

API: gpt-6-luna ONLY (hard-wired, asserted), Responses API, strict JSON schema.  The key is read from $SCENE_PROJECT/.env by python-dotenv
and never printed.  Every request appends its token usage to OUT_DATA/scene_graph/cache_v5/usage.jsonl with a cost at CONSERVATIVE prices
(the label_v4 assumed rates, $0.25 / $0.025 / $2.00 per 1M input / cached input / output tokens; the gpt-6-luna list price recorded in
~/experiments/semantic-search-pipeline/server/lib/agents/modelPricing.json is lower, $0.10 / $0.01 / $0.50).  A hard budget guard refuses
any request once the conservative total (all v5 stages) reaches BUDGET_USD - RESERVE_USD.
"""
import hashlib, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PIX = os.path.abspath(os.path.join(HERE, ".."))
SCENE_PROJECT = os.environ.get("SCENE_PROJECT", os.path.expanduser("~/experiments/scene-project"))
V4_DATA = f"{SCENE_PROJECT}/data/scene_graph/"
VOCAB_PATH = f"{SCENE_PROJECT}/data/caption_corpora/raw/mini-pixel-art/vocab.json"
OUT_DATA = f"{PIX}/data/"
SG = f"{OUT_DATA}scene_graph/"
CACHE = f"{SG}cache_v5/"
STORY = f"{OUT_DATA}story_v5/"
VOCAB_DIR = f"{OUT_DATA}vocab_v5/"
os.environ.setdefault("NLTK_DATA", f"{SCENE_PROJECT}/experiments/caption_analysis/nltk_data")   # WordNet for validate.py's lint

MODEL = "gpt-6-luna"
PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.25, 0.025, 2.00            # conservative (label_v4 assumed) USD / 1M
LIST_IN, LIST_CACHED, LIST_OUT = 0.10, 0.01, 0.50                # recorded list price (semantic-search-pipeline modelPricing.json, 2026-10-07)
BUDGET_USD = float(os.environ.get("V5_BUDGET_USD", 15.0))
RESERVE_USD = float(os.environ.get("V5_RESERVE_USD", 0.40))       # headroom for requests in flight when the guard trips

_lock = threading.Lock()
_client = None
_spent = None
_spent_t = 0.0   # when _spent was last re-read from the shared ledger (several processes may run at once)


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha(*parts):
    return hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).hexdigest()


def load_vocab():
    return frozenset(json.load(open(VOCAB_PATH)).keys())


# ------------------------------------------------------------------------------------------------ cost ledger
def cost_of(u, list_price=False):
    pi, pc, po = (LIST_IN, LIST_CACHED, LIST_OUT) if list_price else (PRICE_IN, PRICE_CACHED, PRICE_OUT)
    return ((u["input"] - u["cached"]) * pi + u["cached"] * pc + u["output"] * po) / 1e6


def spent(list_price=False):
    """total over the v5 usage ledger (conservative prices unless list_price)"""
    p = f"{CACHE}usage.jsonl"
    if not os.path.exists(p):
        return 0.0
    return sum(cost_of(r, list_price) for r in read_jsonl(p))


class BudgetExceeded(RuntimeError):
    pass


def client():
    global _client
    if _client is None:
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(f"{SCENE_PROJECT}/.env")
        _client = OpenAI(max_retries=4, timeout=400)
    return _client


def call(stage, instructions, user, schema, effort="low", max_out=16000, n_items=1, schema_name="batch"):
    """One gpt-6-luna request -> (parsed JSON, usage).  Budget-guarded; usage is logged before parsing."""
    global _spent, _spent_t
    assert MODEL == "gpt-6-luna"
    with _lock:
        if _spent is None or time.time() - _spent_t > 15:   # the ledger is shared: re-read it so parallel runs see each other
            _spent, _spent_t = spent(), time.time()
        if _spent >= BUDGET_USD - RESERVE_USD:
            raise BudgetExceeded(f"v5 spend ${_spent:.3f} reached the guard (${BUDGET_USD - RESERVE_USD:.2f})")
    r = client().responses.create(
        model=MODEL, instructions=instructions, input=user, reasoning={"effort": effort}, max_output_tokens=max_out,
        text={"format": {"type": "json_schema", "name": schema_name, "schema": schema, "strict": True}})
    u = r.usage
    usage = {"input": u.input_tokens, "cached": u.input_tokens_details.cached_tokens, "output": u.output_tokens,
             "reasoning": u.output_tokens_details.reasoning_tokens}
    c = cost_of(usage)
    with _lock:
        _spent += c
        os.makedirs(CACHE, exist_ok=True)
        with open(f"{CACHE}usage.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "stage": stage, "model": r.model, "effort": effort, "n_items": n_items, **usage,
                                "cost_usd": round(c, 6), "cost_list_usd": round(cost_of(usage, True), 6)}) + "\n")
    if r.status != "completed":
        raise RuntimeError(f"incomplete response: {r.status} {getattr(r, 'incomplete_details', None)}")
    return json.loads(r.output_text), usage


ITEMS_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"],
                "properties": {"items": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["id", "output"],
                    "properties": {"id": {"type": "integer"}, "output": {"type": "string"}}}}}}


def cache_file(stage, key):
    d = f"{CACHE}{stage}/"
    os.makedirs(d, exist_ok=True)
    return f"{d}{key}.json"


def run_item_batches(stage, jobs, instructions, fmt_one, batch, workers=8, effort="low", preamble="", max_out=16000, log_every=20):
    """jobs: [(key, payload)] -> {key: {"output", "usage"}}.  Per-item disk cache (resumable).  A batch whose reply misses items is
    retried once; items that still fail are retried singly.  Stops cleanly (returns what it has) when the budget guard trips."""
    res, todo = {}, []
    for key, payload in jobs:
        p = cache_file(stage, key)
        if os.path.exists(p):
            res[key] = json.load(open(p))
        else:
            todo.append((key, payload))
    if not todo:
        return res
    batches = [todo[i:i + batch] for i in range(0, len(todo), batch)]
    stop = threading.Event()
    done = [0]

    def one(b):
        user = preamble + "\n\n".join(fmt_one(i + 1, pl) for i, (_, pl) in enumerate(b))
        for attempt in range(2):
            if stop.is_set():
                return []
            try:
                data, usage = call(stage, instructions, user, ITEMS_SCHEMA, effort=effort, max_out=max_out, n_items=len(b))
                outs = {int(x["id"]): x["output"].strip() for x in data["items"]}
                break
            except BudgetExceeded as e:
                print(f"[{stage}] {e}", file=sys.stderr); stop.set(); return []
            except Exception as e:  # noqa
                if attempt == 1:
                    print(f"[{stage}] batch failed: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
                    return []
        share = {k: v / len(b) for k, v in usage.items()}
        recs = []
        for i, (key, _) in enumerate(b):
            if (i + 1) in outs:
                rec = {"output": outs[i + 1], "usage": share}
                json.dump(rec, open(cache_file(stage, key), "w"))
                recs.append((key, rec))
        return recs

    def work(b):
        recs = one(b)
        got = {k for k, _ in recs}
        miss = [x for x in b if x[0] not in got]
        if miss and len(b) > 1 and not stop.is_set():
            for x in miss:
                recs += one([x])
        with _lock:
            done[0] += 1
            if done[0] % log_every == 0:
                print(f"[{stage}] {done[0]}/{len(batches)} batches, spent ${_spent:.3f}", flush=True)
        return recs

    with ThreadPoolExecutor(workers) as ex:
        for recs in ex.map(work, batches):
            for key, rec in recs:
                res[key] = rec
    return res


# ------------------------------------------------------------------------------------------------ OOV neighbours
_neigh = None


class Neighbours:
    """In-vocab candidates for an OOV word: singular / lemma variants, then MiniLM embedding neighbours (embeddings cached on disk)."""

    def __init__(self):
        import numpy as np
        self.vocab = sorted(load_vocab())
        self.vs = set(self.vocab)
        p = f"{VOCAB_DIR}minilm_vocab.npy"
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        if os.path.exists(p):
            self.E = np.load(p)
        else:
            os.makedirs(VOCAB_DIR, exist_ok=True)
            self.E = self.m.encode(self.vocab, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
            np.save(p, self.E)

    def variants(self, w):
        c = [w[:-3] + "y" if w.endswith("ies") else None, w[:-2] if w.endswith("es") else None, w[:-1] if w.endswith("s") else None,
             w.replace("-", ""), w.split("-")[-1]]
        return [x for x in c if x and x in self.vs and x != w]

    def candidates(self, w, k=12):
        import numpy as np
        out = self.variants(w)
        q = self.m.encode([w.replace("-", " ")], normalize_embeddings=True, show_progress_bar=False)[0]
        for i in np.argsort(-(self.E @ q))[:k * 2]:
            if self.vocab[i] not in out:
                out.append(self.vocab[i])
            if len(out) >= k:
                break
        return out


def neighbours():
    global _neigh
    if _neigh is None:
        _neigh = Neighbours()
    return _neigh


# ------------------------------------------------------------------------------------------------ sentences


SPEECH_VERBS = ("said|says|asked|asks|shouted|shouts|cried|cries|yelled|yells|whispered|whispers|called|calls|replied|replies|answered|"
                "answers|exclaimed|exclaims|squeaked|squeaks|laughed|laughs|giggled|giggles|added|adds|sang|sings|roared|roars|barked|barks|"
                "chirped|chirps|beeped|beeps|muttered|mutters|grumbled|grumbles|announced|announces|screamed|screams|gasped|gasps|boomed|booms|"
                "squealed|squeals|growled|growls|hissed|hisses|told|tells|begged|begs|wondered|wonders|thought|thinks")
_TAG_RE = re.compile(r"^(?:[A-Za-z'-]+ ){0,4}(?:" + SPEECH_VERBS + r")\b")


def split_sentences(text):
    """SPEC v5 sentence index rule: split after . ! ? (plus any closing quote / bracket) when followed by whitespace and then an
    uppercase letter, digit or opening quote; never after the titles Mr. Mrs. Ms. Dr. St. Prof. Mt., and never between a quotation
    that ends in . ! or ? and its speech tag (a SPEECH_VERBS word within the next 5 words: `"Hey!" Rosie shouted.` is one sentence).
    `"Who is there?" asked the owl.` stays one sentence anyway (lowercase continuation)."""
    t = re.sub(r"\s+", " ", text.strip())
    out, start = [], 0
    for m in re.finditer(r'[.!?]+["”’)]*\s+(?=["“‘(]?[A-Z0-9])', t):
        if re.search(r"\b(Mr|Mrs|Ms|Dr|St|Prof|Mt)\.$", t[:m.end()].rstrip()):
            continue
        if re.search(r'[.!?]["”’]$', m.group(0).rstrip()) and _TAG_RE.match(t[m.end():]):
            continue
        out.append(t[start:m.end()].strip())
        start = m.end()
    if t[start:].strip():
        out.append(t[start:].strip())
    return out
