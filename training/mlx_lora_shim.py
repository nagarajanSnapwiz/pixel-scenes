"""Run `mlx_lm lora` under transformers 5 (apply_chat_template defaults to return_dict=True there, which breaks mlx-lm's ChatDataset).
usage: python mlx_lora_shim.py -c config.yaml"""
import sys, runpy
from transformers import PreTrainedTokenizerBase as T
_orig = T.apply_chat_template
def _patched(self, *a, **k):
    k.setdefault("return_dict", False)
    return _orig(self, *a, **k)
T.apply_chat_template = _patched
sys.argv = ["mlx_lm.lora"] + sys.argv[1:]
runpy.run_module("mlx_lm.lora", run_name="__main__")
