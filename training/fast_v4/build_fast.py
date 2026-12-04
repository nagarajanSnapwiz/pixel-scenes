"""Build speed variants of the v4 planner graph from the fp32 ONNX (reuses quant_build helpers). Same int8 weights as the shipped int8wo (per-channel symmetric int8 for DQ variants).
usage: build_fast.py OUT.onnx --layers dq8|nb8:BS|nb4:BS|fp32|dqfold(=dq8, same file)  [--head full|last|sub|subnb8] [--subset vocab_subset.json] [--table i8|fp32] [--nogather-dup 1] [--acc 0|1|4] [--f16s 1]
  --head full : logits for every position, full vocab (as shipped)
  --head last : slice the hidden state to the LAST position before lm_head (exactly equivalent logits[-1], prefill does not project the prompt positions) -> logits [B,1,V]
  --head sub  : last position + lm_head restricted to the subset rows (logits [B,1,S]); JS maps subset index -> vocab_subset.json[idx]
  --head subnb8: like sub, the subset table stored as an 8-bit MatMulNBits (block 64... per-row scales)
"""
import argparse, os, sys, json
import numpy as np, onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import quant_build as qb
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--fp32", default=f"{os.path.dirname(HERE)}/runs/quant/v4/onnx/model.onnx")
ap.add_argument("--layers", default="dq8"); ap.add_argument("--head", default="full"); ap.add_argument("--subset", default=f"{HERE}/vocab_subset.json")
ap.add_argument("--acc", type=int, default=0); ap.add_argument("--f16s", default="1"); ap.add_argument("--sym", default="1")
a = ap.parse_args()
m = onnx.load(a.fp32)
lin = qb.linear_nodes(m); names = [n.name for n in lin]
kind, _, arg = a.layers.partition(":")
if kind == "dq8": qb.to_int8_dq(m, names)
elif kind in ("nb8", "nb4"):
    bits = 8 if kind == "nb8" else 4; bs = int(arg or 64)
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer, DefaultWeightOnlyQuantConfig
    inc = set(names); exclude = [n.name for n in m.graph.node if n.op_type == "MatMul" and n.name not in inc]
    cfg = DefaultWeightOnlyQuantConfig(block_size=bs, is_symmetric=a.sym == "1", bits=bits, accuracy_level=(a.acc or None))
    q = MatMulNBitsQuantizer(m, bits=bits, block_size=bs, is_symmetric=a.sym == "1", accuracy_level=(a.acc or None), nodes_to_exclude=exclude, op_types_to_quantize=("MatMul",), algo_config=cfg)
    q.process(); m = q.model.model if hasattr(q.model, "model") else q.model
elif kind == "fp32": pass
else: sys.exit("layers?")
# --- table: int8 per-row scales (embedding Gather+dequant). lm_head per --head
ini = qb.inits(m); E = nh.to_array(ini[qb.EMB]); V = E.shape[0]
s = np.maximum(np.abs(E).max(axis=1), 1e-8) / 127.0; Q = np.clip(np.round(E / s[:, None]), -127, 127).astype(np.int8)
m.graph.initializer.extend([nh.from_array(Q, "tbl_q8"), nh.from_array(s.astype(np.float32), "tbl_scale"), nh.from_array(s.astype(np.float32)[:, None], "tbl_scale_col")])
emb = [h.make_node("Gather", ["tbl_q8", "input_ids"], ["e_q"], name="e_gq", axis=0), h.make_node("Cast", ["e_q"], ["e_f"], name="e_cast", to=T.FLOAT),
       h.make_node("Gather", ["tbl_scale_col", "input_ids"], ["e_s"], name="e_gs", axis=0), h.make_node("Mul", ["e_f", "e_s"], ["/model/embed_tokens/Gather_output_0"], name="e_mul")]
qb.replace_node(m, "/model/embed_tokens/Gather", emb)
lm = next(n for n in m.graph.node if n.name == qb.LM); hin = lm.input[0]
I = lambda arr, nm: nh.from_array(np.array(arr, np.int64), nm)
nodes, inits_new = [], []
cur = hin
if a.head in ("last", "sub", "subf", "subnb8"):
    nodes.append(h.make_node("Slice", [hin, "lh_st", "lh_en", "lh_ax"], ["lh_last"], name="lh_slice")); inits_new += [I([-1], "lh_st"), I([2**62], "lh_en"), I([1], "lh_ax")]
    cur = "lh_last"
if a.head in ("full", "last"):
    nodes += [h.make_node("DequantizeLinear", ["tbl_q8", "tbl_scale"], ["tbl_dq"], name="lm_dq", axis=0),
              h.make_node("Reshape", [cur, "lm_shape2"], ["lm_h2"], name="lm_rs1"), h.make_node("Gemm", ["lm_h2", "tbl_dq"], ["lm_o2"], name="lm_gemm", transB=1),
              h.make_node("Shape", [cur], ["lm_shp"], name="lm_shape"), h.make_node("Slice", ["lm_shp", "lm_s0", "lm_s2"], ["lm_bt"], name="lm_slice"),
              h.make_node("Concat", ["lm_bt", "lm_v"], ["lm_oshape"], name="lm_cat", axis=0), h.make_node("Reshape", ["lm_o2", "lm_oshape"], ["logits"], name="lm_rs2")]
    inits_new += [I([-1, 576], "lm_shape2"), I([0], "lm_s0"), I([2], "lm_s2"), I([V], "lm_v")]
else:
    sub = np.array(json.load(open(a.subset)), np.int64); S = len(sub)
    inits_new += [nh.from_array(sub, "sub_idx"), I([-1, 576], "lm_shape2"), I([0], "lm_s0"), I([2], "lm_s2"), I([S], "lm_v")]
    if a.head == "subf":   # fp32 subset table (for the fp16 WebGPU ablation: no DequantizeLinear in the graph)
        inits_new += [nh.from_array((Q[sub].astype(np.float32) * s[sub][:, None].astype(np.float32)), "tbl_dq")]
    if a.head == "sub":
        # subset rows materialised as their own int8 table (+6 MB in the file, but no runtime Gather / no cross-chunk dependency on the embedding table)
        inits_new += [nh.from_array(Q[sub], "sub_q8"), nh.from_array(s[sub].astype(np.float32), "sub_sc")]
        nodes += [h.make_node("DequantizeLinear", ["sub_q8", "sub_sc"], ["tbl_dq"], name="lm_dq", axis=0)]
    else:  # subnb8: 8-bit MatMulNBits over the subset rows, block 64 (K=576 = 9 blocks), symmetric (zp 128)
        BS = 64; Es = E[sub]; nb = 576 // BS; blk = Es.reshape(S, nb, BS)
        sc = np.maximum(np.abs(blk).max(axis=2), 1e-8) / 127.0; qq = np.clip(np.round(blk / sc[..., None]), -127, 127).astype(np.int16) + 128
        inits_new += [nh.from_array(qq.astype(np.uint8), "sub_nb"), nh.from_array(sc.reshape(-1).astype(np.float32), "sub_nbs")]
        nodes += [h.make_node("MatMulNBits", [cur, "sub_nb", "sub_nbs"], ["logits"], name="lm_nb8", domain="com.microsoft", K=576, N=S, bits=8, block_size=BS, accuracy_level=a.acc)]
    if a.head in ("sub", "subf"):
        nodes += [h.make_node("Reshape", [cur, "lm_shape2"], ["lm_h2"], name="lm_rs1"), h.make_node("Gemm", ["lm_h2", "tbl_dq"], ["lm_o2"], name="lm_gemm", transB=1),
                  h.make_node("Shape", [cur], ["lm_shp"], name="lm_shape"), h.make_node("Slice", ["lm_shp", "lm_s0", "lm_s2"], ["lm_bt"], name="lm_slice"),
                  h.make_node("Concat", ["lm_bt", "lm_v"], ["lm_oshape"], name="lm_cat", axis=0), h.make_node("Reshape", ["lm_o2", "lm_oshape"], ["logits"], name="lm_rs2")]
m.graph.initializer.extend(inits_new)
qb.replace_node(m, qb.LM, nodes)
# logits output shape annotation: drop stale value_info/shape on the graph output (dim may change)
for o in m.graph.output:
    if o.name == "logits":
        o.type.tensor_type.shape.Clear()
        for d in ("batch_size", "sequence_length", None):
            dim = o.type.tensor_type.shape.dim.add()
            if d: dim.dim_param = d
        o.type.tensor_type.shape.dim[2].dim_param = "vocab" if a.head in ("full", "last") else "subset"
if any(n.op_type == "MatMulNBits" for n in m.graph.node) and a.f16s == "1": qb.scales_to_fp16(m)
del m.graph.value_info[:]
qb.prune(m)
onnx.save(m, a.out); print(a.out, round(os.path.getsize(a.out) / 1e6, 1), "MB", {k: sum(1 for n in m.graph.node if n.op_type == k) for k in ("MatMulNBits", "DequantizeLinear", "MatMul")})
