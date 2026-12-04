import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
m = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct", torch_dtype=torch.float32)
t = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
m.save_pretrained("runs/base_fp32"); t.save_pretrained("runs/base_fp32")
print(m.config.tie_word_embeddings, m.dtype)
