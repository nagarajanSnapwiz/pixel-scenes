"""Dump, for the gold v4 outputs of N test items, the token ids and a hash of the sorted allowed-token set at every step (constrained_v4.Tables, python reference),
so the JS port (webapp/pixel-scene/test_constraint_v4_parity.mjs) can be checked mask-for-mask.   usage: dump_masks_v4.py OUT.json [N]"""
import hashlib, json, sys
from transformers import AutoTokenizer
from gen_lib import DATA, read_jsonl
from constrained_v4 import build_tables, Tables
out = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
B = "runs/quant/v4"
tok = AutoTokenizer.from_pretrained(B); tb = build_tables(B, fmt="v4")
rows = (read_jsonl(f"{DATA}labels_v4/test.jsonl")[:n] + read_jsonl(f"{DATA}labels_v4/probe.jsonl"))
res = []
for r in rows:
    ids = tok(r["output"], add_special_tokens=False)["input_ids"] + [tb.eos]
    st = Tables.INIT; hs = []; ok = 0
    for t in ids:
        al = tb.allowed(st)
        hs.append(hashlib.sha1(",".join(map(str, al.tolist())).encode()).hexdigest()[:12])
        if t not in set(al.tolist()):
            break
        ok += 1; st = tb.advance(st, t)
    res.append({"id": r["id"], "ids": ids[:len(hs)], "hashes": hs, "ok": ok == len(ids)})
json.dump(res, open(out, "w"))
print(len(res), "items;", sum(x["ok"] for x in res), "gold outputs fully legal under the python grammar;", sum(len(x["hashes"]) for x in res), "steps")
