"""Tokenise prompts for onnx_fast_run_v5.mjs (chat template + generation prompt, identical to the page's FastPlanner.chatIds) and decode its output.
usage: onnx_fast_prep_v5.py enc TOK_DIR texts.json(list of {key,input}) in.json      |  onnx_fast_prep_v5.py dec TOK_DIR out.json decoded.jsonl"""
import json, sys
from transformers import AutoTokenizer
SYSTEM = "Convert the scene description into a scene graph."
cmd, tokdir = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(tokdir)
ids = lambda u: tok.encode(tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": u}], add_generation_prompt=True, tokenize=False), add_special_tokens=False)
if cmd == "enc":
    a, b = ids("a"), ids("zq"); L = 0
    while L < min(len(a), len(b)) and a[L] == b[L]: L += 1
    items = json.load(open(sys.argv[3]))
    json.dump({"prefix": a[:L], "items": [{"key": x["key"], "ids": ids(x["input"])} for x in items]}, open(sys.argv[4], "w"))
else:
    o = json.load(open(sys.argv[3]))
    with open(sys.argv[4], "w") as f:
        for it in o["items"]:
            f.write(json.dumps({"key": it["key"], "pred": tok.decode(it["ids"], skip_special_tokens=True).strip(), "ids": it["ids"], "n": it["n"],
                                "prefill_ms": it["prefill_ms"], "decode_ms": it["decode_ms"]}) + "\n")
