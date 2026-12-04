"""HF model dir -> browser ONNX (transformers.js v3 / onnxruntime-web 1.20 WASM safe), reusable quantisation recipe.

usage (in .venv-export, throttle externally):
  export_browser.py HF_DIR OUT_DIR [--recipe NAME] [--rope-theta 10000] [--tok DIR] [--keep-fp32] [--out-name model_q4.onnx]

  1. optimum-onnx export of HF_DIR (text-generation-with-past, opset 17) -> fp32 ONNX (written to OUT_DIR/onnx/model.onnx, the reference graph)
     A temp copy of the config is used so rope_theta can be forced (--rope-theta); the exported Cos/Sin frequency constant is read back and the
     script aborts if theta in the graph differs from the requested / configured value (guards the mlx-lm theta=10000 vs 100000 mix-up).
  2. quant_build.build(recipe) on that graph -> OUT_DIR/onnx/<out-name>   (recipes below; see quant_build.py for the spec keys)
  3. tokenizer / config files copied next to it (same layout as onnx_export.py).
Recipes are the variants evaluated in QUANT.md.
"""
import argparse, json, os, shutil, subprocess, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import onnx
from onnx import numpy_helper as nh
import quant_build

RECIPES = {   # name -> quant_build spec (see QUANT.md)
    "q4_b32": dict(block="32", table="q4"),
    "q4_b64": dict(block="64", tblock="64", table="q4"),
    "q4_b32_i8tab": dict(block="32", table="i8"),
    "mix_edge8": dict(block="32", edge8="2", table="q4"),
    "int8wo": dict(layers="i8", table="i8"),
    "int8dyn": dict(dyn="1"),
}
DEFAULT_RECIPE = "q4_b32"


def graph_theta(path):
    m = onnx.load(path, load_external_data=False)
    for n in m.graph.node:
        if n.op_type == "Constant":
            t = n.attribute[0].t
            if t.dims and int(np.prod(t.dims)) == 32 and t.data_type == 1:      # inv_freq (head_dim 64 / 2)
                a = nh.to_array(t).flatten()
                return float(a[1]) ** (-32.0)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf"); ap.add_argument("out")
    ap.add_argument("--recipe", default=DEFAULT_RECIPE, choices=sorted(RECIPES))
    ap.add_argument("--rope-theta", type=float, default=None)
    ap.add_argument("--tok", default=None); ap.add_argument("--out-name", default=None)
    ap.add_argument("--fp32-onnx", default=None, help="skip the optimum export and quantise this fp32 ONNX")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/onnx", exist_ok=True)
    cfg = json.load(open(f"{a.hf}/config.json"))
    cfg_theta = (cfg.get("rope_parameters") or {}).get("rope_theta", cfg.get("rope_theta"))
    want = a.rope_theta or cfg_theta
    fp32 = a.fp32_onnx or f"{a.out}/onnx/model.onnx"
    if not a.fp32_onnx:
        with tempfile.TemporaryDirectory() as tmp:
            src = f"{tmp}/hf"; os.makedirs(src)
            for f in os.listdir(a.hf):
                if f.endswith((".safetensors", ".json", ".txt", ".model")):
                    os.symlink(os.path.abspath(f"{a.hf}/{f}"), f"{src}/{f}")
            if a.rope_theta:
                os.remove(f"{src}/config.json")
                cfg["rope_theta"] = a.rope_theta
                cfg.setdefault("rope_parameters", {})["rope_theta"] = a.rope_theta
                json.dump(cfg, open(f"{src}/config.json", "w"), indent=1)
            exp = f"{tmp}/exp"
            subprocess.run([os.path.join(os.path.dirname(sys.executable), "optimum-cli"), "export", "onnx", "-m", src, "--task", "text-generation-with-past", "--opset", "17", exp], check=True)
            shutil.copy(f"{exp}/model.onnx", fp32)
    th = graph_theta(fp32)
    print("rope theta in exported graph:", th, "| requested/configured:", want)
    if th is not None and want is not None and abs(th - want) / want > 0.01:
        sys.exit(f"ABORT: graph rope_theta {th} != {want}; pass --rope-theta (or fix config.json) and re-export")
    name = a.out_name or f"model_{a.recipe}.onnx"
    p = quant_build.build(name[:-5], RECIPES[a.recipe], fp32, f"{a.out}/onnx")
    print(p, round(os.path.getsize(p) / 1e6, 1), "MB")
    tok = a.tok or a.hf
    for fn in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt", "added_tokens.json"):
        for d in ((tok, a.hf) if fn not in ("config.json", "generation_config.json") else (a.hf,)):
            if os.path.exists(f"{d}/{fn}") and not os.path.exists(f"{a.out}/{fn}"):
                shutil.copy(f"{d}/{fn}", f"{a.out}/{fn}"); break


if __name__ == "__main__":
    main()
