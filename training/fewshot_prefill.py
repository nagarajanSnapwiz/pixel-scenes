import json, time, statistics as st, torch
torch.set_num_threads(2)
from transformers import AutoModelForCausalLM, AutoTokenizer
from fewshot_shots import msgs
d = "runs/smollm2-scene-v3r"
tok = AutoTokenizer.from_pretrained(d); m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
probe = json.load(open("runs/fewshot/probe.json"))
out = {}
for c in "abcd":
    ts = []; n = []
    for p in probe[:20]:
        e = tok(tok.apply_chat_template(msgs(c, p["text"]), add_generation_prompt=True, tokenize=False), return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            m(**e, use_cache=True)
            t0 = time.perf_counter(); m(**e, use_cache=True); ts.append(time.perf_counter() - t0)
        n.append(e["input_ids"].shape[1])
    out[c] = {"prefill_ms_median": 1000 * st.median(ts), "prompt_tokens": st.mean(n)}
print(json.dumps(out)); json.dump(out, open("runs/fewshot/prefill.json", "w"))
