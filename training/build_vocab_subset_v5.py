"""Token subset for the v5 fast browser head (logits only over these ids; JS maps subset index -> token id).
Union of
  - the v4 subset (web/models/smollm2-scene-v4-fast/vocab_subset.json: v4 outputs, every sprite-vocab word, byte singletons, EOS)
  - every token of every assistant output in sft_v5 train + valid (beats, quotes, speech text, names as ids)
  - the tokens of every lowercased word of every sft_v5 train + valid INPUT, with and without a leading space (story text is copied into
    ids, verbs and speech text, lowercased, so words the outputs never used still keep their usual tokenisation)
Test outputs are NOT used.  The v4 subset alone misses tokens in 100 / 100 test_story gold outputs.
usage: build_vocab_subset_v5.py OUT.json"""
import json, os, re, sys
from transformers import AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__)); PIX = os.path.dirname(HERE)
V4 = f"{PIX}/web/models/smollm2-scene-v4-fast"
tok = AutoTokenizer.from_pretrained(V4)
S = set(json.load(open(f"{V4}/vocab_subset.json"))); stats = {"v4_subset": len(S)}
words = set()
for sp in ("train", "valid"):
    for l in open(f"{PIX}/data/scene_graph/sft_v5/{sp}.jsonl"):
        m = json.loads(l)["messages"]
        S |= set(tok(m[-1]["content"], add_special_tokens=False)["input_ids"])
        words |= set(re.findall(r"[a-z']+", m[1]["content"].lower()))
stats["with_outputs"] = len(S)
for w in words:
    for v in (w, " " + w):
        S |= set(tok(v, add_special_tokens=False)["input_ids"])
stats["input_words"] = len(words); stats["subset_size"] = len(S); stats["full_vocab"] = len(tok)
for sp in ("test", "test_story", "test_surround30"):
    T = [tok(json.loads(l)["messages"][-1]["content"], add_special_tokens=False)["input_ids"] for l in open(f"{PIX}/data/scene_graph/sft_v5/{sp}.jsonl")]
    stats[f"{sp}_gold_items_with_token_outside"] = sum(any(t not in S for t in x) for x in T)
json.dump(sorted(S), open(sys.argv[1], "w"))
json.dump(stats, open(sys.argv[1].replace(".json", "_stats.json"), "w"), indent=1)
print(stats)
