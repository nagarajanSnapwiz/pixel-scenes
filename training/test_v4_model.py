"""Smoke test: the v4 constraint forces valid v4 syntax even from a model that never saw v4 (runs/smollm2-scene-v3r, CPU, 2 threads, ~10 dev prompts).
Anim / shape values are arbitrary here; what is checked: every output parses under validate_v4 with only the soft lint codes (surface_obj / worn_obj), has ~anim on every
obj, ~shape exactly on far, only v4 relations, vocab 100 %, no dead ends.  usage: nice -n 15 .venv/bin/python test_v4_model.py [N=10]"""
import json, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList
from gen_lib import HERE, LABELS, read_jsonl, prompt_ids, clean_out, MAX_NEW
from validate_v4 import validate
from constrained_v4 import build_tables, generate, make_logits_processor

torch.set_num_threads(2)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
M = f"{HERE}/runs/smollm2-scene-v3r"
dev = read_jsonl(f"{LABELS}dev.jsonl")
sel = [dev[i * 37 % len(dev)] for i in range(N)]
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.float32).eval()
tables = build_tables(M, fmt="v4")
SOFTOK = {"surface_obj", "worn_obj"}
report = {}
for mode in ("token", "lookahead"):
    outs, bad, secs, beams = [], 0, 0.0, 0
    for r in sel:
        ids = torch.tensor([prompt_ids(tok, r["input"])])
        t0 = time.time()
        if mode == "lookahead":
            new, info = generate(model, ids, tables, width=4, max_new=MAX_NEW); beams += info["beams"]; assert info["dead_ends"] == 0
            txt = clean_out(tok.decode(new, skip_special_tokens=True))
        else:
            proc = make_logits_processor(tables, ids.shape[1])
            with torch.no_grad():
                o = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW, do_sample=False, eos_token_id=tables.eos, pad_token_id=tok.eos_token_id,
                                   logits_processor=LogitsProcessorList([proc]))
            txt = clean_out(tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)); assert proc.dead_ends == 0
        secs += time.time() - t0
        res = validate(txt)
        hard = [e for e in res.errors if e["code"] not in SOFTOK]
        bad += bool(hard)
        outs.append({"input": r["input"], "out": txt, "errors": [e["code"] for e in res.errors]})
        assert not hard, (mode, txt, hard)
        assert res.parsed["none"] or all(o["anim"] for o in res.parsed["objs"])
    report[mode] = {"n": N, "hard_invalid": bad, "secs_per_item": secs / N, "lookahead_runs": beams, "outputs": outs}
    print(mode, f"{N - bad}/{N} syntactically valid v4, {secs / N:.2f} s/item, lookahead runs {beams}")
json.dump(report, open(f"{HERE}/constrained_work/test_v4_model.json", "w"), indent=1)
print(report["lookahead"]["outputs"][0]["out"]); print(); print(report["lookahead"]["outputs"][3]["out"])
