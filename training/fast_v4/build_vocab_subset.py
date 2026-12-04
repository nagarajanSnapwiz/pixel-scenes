"""Token subset the planner can emit = union of
   - every token in the tokenisation of every assistant output in sft_v4 train/valid/test (+ <|im_end|>)
   - every token in the tokenisations of every word of mini-pixel-art/vocab.json, with and without a leading space (also capitalised / upper variants are NOT added)
   - the 256 byte-level single tokens (so any ASCII / byte fallback stays emittable) + newline etc. come from the outputs
writes vocab_subset.json = sorted list of token ids (subset index -> token id) and vocab_subset_stats.json"""
import json, os, sys
from transformers import AutoTokenizer
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
tok = AutoTokenizer.from_pretrained(f"{ROOT}/webapp/models/smollm2-scene-v4")
S = set(); stats = {}
EOS = tok.convert_tokens_to_ids("<|im_end|>"); S.add(EOS); S.add(2); S.add(0)
n_out = 0
for sp in ("train", "valid", "test"):
    c = set()
    for l in open(f"{ROOT}/data/scene_graph/sft_v4/{sp}.jsonl"):
        r = json.loads(l); a = r["messages"][-1]["content"]; n_out += 1
        c.update(tok(a, add_special_tokens=False)["input_ids"])
    stats[f"sft_{sp}"] = len(c); S |= c
stats["sft_outputs"] = n_out
vocab = json.load(open(f"{ROOT}/data/caption_corpora/raw/mini-pixel-art/vocab.json"))
c = set()
for w in vocab:
    for v in (w, " " + w):
        c.update(tok(v, add_special_tokens=False)["input_ids"])
stats["pixel_vocab_words"] = len(vocab); stats["pixel_vocab_tokens"] = len(c); S |= c
# byte-level singletons
b = set()
for i in range(256):
    t = tok.convert_tokens_to_ids(tok.convert_ids_to_tokens(0)) if False else None
for t, i in tok.get_vocab().items():
    if len(t) == 1 and ord(t[0]) < 0x200: b.add(i)
stats["byte_singletons"] = len(b); S |= b
ids = sorted(S); stats["subset_size"] = len(ids); stats["full_vocab"] = len(tok)
json.dump(ids, open("vocab_subset.json", "w")); json.dump(stats, open("vocab_subset_stats.json", "w"), indent=1)
print(stats)
