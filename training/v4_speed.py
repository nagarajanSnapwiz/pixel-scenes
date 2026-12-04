"""batch-1 CPU speed of v4 ep3: free greedy vs token-mask vs lookahead, first N test items.  usage: v4_speed.py [N]"""
import sys, json, time, torch
torch.set_num_threads(2)
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList
from gen_lib import read_jsonl, DATA, prompt_ids, MAX_NEW, HERE
from constrained_v4 import build_tables, generate, make_logits_processor
n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
M = f"{HERE}/runs/smollm2-scene-v4_ep3"
tok = AutoTokenizer.from_pretrained(M); model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32).eval(); tables = build_tables(M, fmt="v4")
rows = read_jsonl(f"{DATA}labels_v4/test.jsonl")[:n]
res = {}
for mode in ("free", "token", "lookahead"):
    secs = 0; ntok = 0
    for r in rows:
        ids = torch.tensor([prompt_ids(tok, r["input"])])
        t0 = time.perf_counter()
        with torch.no_grad():
            if mode == "lookahead":
                new, _ = generate(model, ids, tables, width=4, max_new=MAX_NEW)
                k = len(new)
            else:
                kw = dict(eos_token_id=tables.eos, logits_processor=LogitsProcessorList([make_logits_processor(tables, ids.shape[1])])) if mode == "token" else {}
                out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id, **kw)
                k = out.shape[1] - ids.shape[1]
        secs += time.perf_counter() - t0; ntok += k
    res[mode] = {"secs": secs, "tokens": ntok, "tok_per_s": ntok / secs, "s_per_item": secs / n}
    print(mode, res[mode], flush=True)
json.dump(res, open(f"{HERE}/runs/v4_ep3_speed.json", "w"), indent=1)
