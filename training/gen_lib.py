"""Prompt format + generation helpers shared by training-eval, final eval and ONNX parity."""
import json, os, re, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = f"{ROOT}/data/scene_graph/"
SYSTEM = "Convert the scene description into a scene graph."
MAX_NEW = 300
BASE = f"{HERE}/runs/{os.environ.get('BASE_DIR', 'base_fp32_rope')}"   # base_fp32 (rope_theta only in rope_parameters) made mlx train at theta 10000 -- see RESULTS "RoPE fix"
LABELS = f"{DATA}{os.environ.get('LABELS_DIR', 'labels_v3')}/"   # SPEC v3 labels by default (v2: LABELS_DIR=labels)
SFT = f"{DATA}{os.environ.get('SFT_DIR', 'sft_v3')}/"


def messages(text, shots=()):
    m = [{"role": "system", "content": SYSTEM}]
    for u, a in shots:
        m += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    m.append({"role": "user", "content": text})
    return m


def prompt_ids(tok, text, shots=()):
    s = tok.apply_chat_template(messages(text, shots), add_generation_prompt=True, tokenize=False)
    return tok.encode(s, add_special_tokens=False)


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


def clean_out(s):
    s = s.replace("<|im_end|>", "").strip()
    return s


# ---------------------------------------------------------------------------------------------- MLX (dev selection)
def mlx_generate(model_dir, texts, adapter_file=None, batch=32, max_tokens=MAX_NEW, shots=()):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    model, tok = load(model_dir)
    if adapter_file:
        w = mx.load(adapter_file)
        model.load_weights(list(w.items()), strict=False)
        mx.eval(model.parameters())
    outs = []
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    res = [None] * len(texts)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        prompts = [prompt_ids(tok, texts[i], shots) for i in idx]
        r = batch_generate(model, tok, prompts, max_tokens=max_tokens)
        for i, t in zip(idx, r.texts):
            res[i] = clean_out(t)
    return res


# ---------------------------------------------------------------------------------------------- torch HF
def hf_generate(model_dir, texts, device="cpu", batch=16, max_new=MAX_NEW, shots=(), dtype=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype or torch.float32).to(device).eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    res = [None] * len(texts)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        prompts = [tok.apply_chat_template(messages(texts[i], shots), add_generation_prompt=True, tokenize=False) for i in idx]
        enc = tok(prompts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for k, i in enumerate(idx):
            res[i] = clean_out(tok.decode(out[k, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return res
