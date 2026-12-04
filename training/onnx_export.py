"""HF checkpoint -> transformers.js v3 bundle (onnx/model.onnx fp32, model_q4.onnx, model_q4f16.onnx).
usage: onnx_export.py HF_DIR OUT_DIR      (run in .venv-onnx; throttle externally with nice/taskpolicy)
fp32: optimum-onnx export (text-generation-with-past, opset 17).
q4  : onnxruntime MatMulNBitsQuantizer, 4-bit, block 16, asymmetric (transformers.js defaults are block 32 symmetric; 16/asymmetric tracked fp32 better on 50 test items).
q4f16: q4 model with the remaining fp32 tensors converted to fp16 (keep_io_types=True, so inputs/outputs / KV cache stay fp32)."""
import os, shutil, subprocess, sys, json
import onnx
HF, OUT = sys.argv[1], sys.argv[2]
TOK = sys.argv[3] if len(sys.argv) > 3 else HF   # dir holding tokenizer files incl. chat_template inside tokenizer_config.json (transformers.js v3)
tmp = OUT + "_tmp"
os.makedirs(f"{OUT}/onnx", exist_ok=True)
subprocess.run([sys.executable.replace("python", "optimum-cli"), "export", "onnx", "-m", HF, "--task", "text-generation-with-past", "--opset", "17", tmp], check=True)
shutil.copy(f"{tmp}/model.onnx", f"{OUT}/onnx/model.onnx")
for fn in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt", "added_tokens.json"):
    for d in ((TOK, HF, tmp) if fn not in ("config.json", "generation_config.json") else (HF, tmp)):
        if os.path.exists(f"{d}/{fn}"):
            shutil.copy(f"{d}/{fn}", f"{OUT}/{fn}"); break
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer, DefaultWeightOnlyQuantConfig
m = onnx.load(f"{OUT}/onnx/model.onnx")
q = MatMulNBitsQuantizer(m, bits=4, block_size=16, is_symmetric=False)   # shipped: block 16 asymmetric (block 32 symmetric agreed less with fp32, see RESULTS)
q.process()
q4 = q.model.model if hasattr(q.model, "model") else q.model
onnx.save(q4, f"{OUT}/onnx/model_q4.onnx", save_as_external_data=False) if q4.ByteSize() < 1.9e9 else None
from onnxruntime.transformers.float16 import convert_float_to_float16
m16 = convert_float_to_float16(onnx.load(f"{OUT}/onnx/model_q4.onnx"), keep_io_types=True)
onnx.save(m16, f"{OUT}/onnx/model_q4f16.onnx")
shutil.rmtree(tmp, ignore_errors=True)
for f in sorted(os.listdir(f"{OUT}/onnx")):
    print(f, round(os.path.getsize(f"{OUT}/onnx/{f}") / 1e6, 1), "MB")
