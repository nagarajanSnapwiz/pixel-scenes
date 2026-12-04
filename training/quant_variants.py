"""Experimental q4 variants from the fp32 ONNX (written next to the bundle as model_<name>.onnx).  usage: quant_variants.py BUNDLE name:block:sym:excl_lm_head ..."""
import sys, onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from onnxruntime.transformers.float16 import convert_float_to_float16
b = sys.argv[1]
for spec in sys.argv[2:]:
    name, block, sym, excl = spec.split(":")
    m = onnx.load(f"{b}/onnx/model.onnx")
    q = MatMulNBitsQuantizer(m, bits=4, block_size=int(block), is_symmetric=sym == "1", nodes_to_exclude=["/lm_head/MatMul"] if excl == "1" else None)
    q.process()
    mm = q.model.model if hasattr(q.model, "model") else q.model
    onnx.save(mm, f"{b}/onnx/model_{name}.onnx")
    if excl == "1":
        onnx.save(convert_float_to_float16(onnx.load(f"{b}/onnx/model_{name}.onnx"), keep_io_types=True), f"{b}/onnx/model_{name}f16.onnx")
    print(name, "done", flush=True)
