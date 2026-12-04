"""Build browser-safe quantised variants of the fp32 scene-planner ONNX graph (ops limited to what onnxruntime-web 1.20 WASM runs:
MatMulNBits 4-bit, DequantizeLinear, MatMulInteger/DynamicQuantizeLinear, Gather/Cast/BitShift ... ; NO GatherBlockQuantized, NO 8-bit MatMulNBits, NO fp16 kernels).

usage: quant_build.py FP32_ONNX OUT_DIR SPEC [SPEC ...]      (run in .venv-export, throttle with nice/taskpolicy)

SPEC (name=key:val,key:val):
  layers   q4 | i8                 default q4: MatMulNBits for every linear layer weight (q/k/v/o/gate/up/down)
  block    16|32|64|128            MatMulNBits block size of the layers (default 32)
  sym      0|1                     symmetric 4-bit (default 0 = asymmetric, zero points)
  attn     q4|i8                   override for attention projections
  mlp      q4|i8                   override for MLP projections
  edge8    N                       first N and last N decoder layers use int8 (DequantizeLinear+MatMul, per-output-channel symmetric) instead
  table    q4|i8                   how the tied token embedding / lm_head table (49152x576) is stored: q4 = MatMulNBits table shared with a
                                   Gather+nibble-unpack embedding; i8 = one int8 table with per-row scales (Gather+dequant for the embedding,
                                   DequantizeLinear+Gemm(transB) for the lm_head).  default q4
  tblock   16|32|64                block size of the q4 table (default min(block, 64))
  f16s     0|1                     store MatMulNBits scales as fp16 + Cast to fp32 at load (smaller file, fp32 compute) default 1
  algo     rtn|hqq                 4-bit rounding algorithm (hqq = ORT's half-quadratic quantisation, no calibration data)
  dyn      1                       instead: onnxruntime quantize_dynamic (MatMul + Gather, uint8 weights, per-channel) = transformers.js 'q8'
"""
import os, sys, copy
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T

EMB = "model.embed_tokens.weight"
LM = "/lm_head/MatMul"
K_H = 576


def inits(m):
    return {i.name: i for i in m.graph.initializer}


def prune(m):
    used = {x for n in m.graph.node for x in n.input}
    used |= {o.name for o in m.graph.output}
    keep = [i for i in m.graph.initializer if i.name in used]
    del m.graph.initializer[:]
    m.graph.initializer.extend(keep)


def replace_node(m, name, new_nodes):
    idx = next(i for i, n in enumerate(m.graph.node) if n.name == name)
    nodes = list(m.graph.node)
    nodes[idx:idx + 1] = new_nodes
    del m.graph.node[:]
    m.graph.node.extend(nodes)


def layer_of(name):
    p = name.split("layers.")
    return int(p[1].split("/")[0]) if len(p) > 1 else None


def proj_kind(name):
    if "/self_attn/" in name and name.endswith("_proj/MatMul"):
        return "attn"
    if "/mlp/" in name and name.endswith("_proj/MatMul"):
        return "mlp"
    return None


def linear_nodes(m):
    ini = inits(m)
    return [n for n in m.graph.node if n.op_type == "MatMul" and proj_kind(n.name) and n.input[1] in ini]


def to_int8_dq(m, names):
    """MatMul(x, W[K,N] fp32 init) -> MatMul(x, DequantizeLinear(Wq int8, scale[N], axis=1)); per-output-channel symmetric."""
    ini = inits(m)
    for nm in names:
        node = next(n for n in m.graph.node if n.name == nm)
        w = nh.to_array(ini[node.input[1]])
        s = np.maximum(np.abs(w).max(axis=0), 1e-8) / 127.0
        q = np.clip(np.round(w / s), -127, 127).astype(np.int8)
        qn, sn, dn = nm + "_q8", nm + "_q8scale", nm + "_dq"
        m.graph.initializer.extend([nh.from_array(q, qn), nh.from_array(s.astype(np.float32), sn)])
        dq = h.make_node("DequantizeLinear", [qn, sn], [dn], name=dn + "_node", axis=1)
        node.input[1] = dn
        idx = next(i for i, n in enumerate(m.graph.node) if n.name == nm)
        m.graph.node.insert(idx, dq)


def int8_table(m):
    """tied embedding/lm_head as one int8 table [V,576] with per-row symmetric scales."""
    ini = inits(m)
    e = nh.to_array(ini[EMB])                                   # [V,576]
    s = np.maximum(np.abs(e).max(axis=1), 1e-8) / 127.0
    q = np.clip(np.round(e / s[:, None]), -127, 127).astype(np.int8)
    V = e.shape[0]
    m.graph.initializer.extend([nh.from_array(q, "tbl_q8"), nh.from_array(s.astype(np.float32), "tbl_scale"),
                                nh.from_array(s.astype(np.float32)[:, None], "tbl_scale_col")])
    # embedding: Gather(q,ids) -> float * Gather(scale_col, ids)
    emb = [h.make_node("Gather", ["tbl_q8", "input_ids"], ["e_q"], name="e_gq", axis=0),
           h.make_node("Cast", ["e_q"], ["e_f"], name="e_cast", to=T.FLOAT),
           h.make_node("Gather", ["tbl_scale_col", "input_ids"], ["e_s"], name="e_gs", axis=0),
           h.make_node("Mul", ["e_f", "e_s"], ["/model/embed_tokens/Gather_output_0"], name="e_mul")]
    replace_node(m, "/model/embed_tokens/Gather", emb)
    # lm_head: logits = h @ dq(table)^T via Gemm(transB)
    lm = next(n for n in m.graph.node if n.name == LM)
    hin = lm.input[0]
    nodes = [h.make_node("DequantizeLinear", ["tbl_q8", "tbl_scale"], ["tbl_dq"], name="lm_dq", axis=0),
             h.make_node("Reshape", [hin, "lm_shape2"], ["lm_h2"], name="lm_rs1"),
             h.make_node("Gemm", ["lm_h2", "tbl_dq"], ["lm_o2"], name="lm_gemm", transB=1),
             h.make_node("Shape", [hin], ["lm_shp"], name="lm_shape"),
             h.make_node("Slice", ["lm_shp", "lm_s0", "lm_s2"], ["lm_bt"], name="lm_slice"),
             h.make_node("Concat", ["lm_bt", "lm_v"], ["lm_oshape"], name="lm_cat", axis=0),
             h.make_node("Reshape", ["lm_o2", "lm_oshape"], ["logits"], name="lm_rs2")]
    m.graph.initializer.extend([nh.from_array(np.array([-1, K_H], np.int64), "lm_shape2"), nh.from_array(np.array([0], np.int64), "lm_s0"),
                                nh.from_array(np.array([2], np.int64), "lm_s2"), nh.from_array(np.array([V], np.int64), "lm_v")])
    replace_node(m, LM, nodes)


def q4_matmuls(m, include, block, sym, algo):
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer, DefaultWeightOnlyQuantConfig, HQQWeightOnlyQuantConfig
    cfg = HQQWeightOnlyQuantConfig(block_size=block, bits=4) if algo == "hqq" else DefaultWeightOnlyQuantConfig(block_size=block, is_symmetric=sym, bits=4)
    include = set(include)   # (nodes_to_include is a union with op_types_to_quantize in ORT, so exclude the complement instead)
    exclude = [n.name for n in m.graph.node if n.op_type == "MatMul" and n.name not in include]
    q = MatMulNBitsQuantizer(m, bits=4, block_size=block, is_symmetric=sym, nodes_to_exclude=exclude, op_types_to_quantize=("MatMul",), algo_config=cfg)
    q.process()
    return q.model.model if hasattr(q.model, "model") else q.model


def q4_table_embedding(m):
    """Replace the fp32 embedding Gather by a Gather+nibble-unpack of the lm_head MatMulNBits weights (tied table)."""
    ini = inits(m)
    mm = next(n for n in m.graph.node if n.op_type == "MatMulNBits" and list(n.output) == ["logits"])
    attrs = {a.name: h.get_attribute_value(a) for a in mm.attribute}
    bs, N, K = attrs["block_size"], attrs["N"], attrs["K"]
    nblk = (K + bs - 1) // bs
    qn, sn = mm.input[1], mm.input[2]
    zn = mm.input[3] if len(mm.input) > 3 and mm.input[3] else None
    Q = nh.to_array(ini[qn])                                    # [V, nblk, bs/2] uint8
    assert Q.shape == (N, nblk, bs // 2), Q.shape
    new = []
    if zn:
        z = nh.to_array(ini[zn]).reshape(N, (nblk + 1) // 2)
        zu = np.stack([z & 15, z >> 4], axis=-1).reshape(N, -1)[:, :nblk].astype(np.uint8)[..., None]   # [V,nblk,1]
        m.graph.initializer.append(nh.from_array(zu, "tbl_zp"))
    else:
        m.graph.initializer.append(nh.from_array(np.array(8, np.uint8), "tbl_zp_c"))
    m.graph.initializer.extend([nh.from_array(np.array([N, nblk, 1], np.int64), "tbl_sshape"), nh.from_array(np.array(4, np.uint8), "tbl_four"),
                                nh.from_array(np.array([-1], np.int64), "tbl_ax"), nh.from_array(np.array([0, 0, nblk, bs], np.int64), "tbl_rs4"),
                                nh.from_array(np.array([0, 0, nblk * bs], np.int64), "tbl_rs3"),
                                nh.from_array(np.array([0], np.int64), "tbl_z0"), nh.from_array(np.array([K], np.int64), "tbl_kk"), nh.from_array(np.array([2], np.int64), "tbl_ax2")])
    sc_src = sn
    new += [h.make_node("Reshape", [sc_src, "tbl_sshape"], ["tbl_s3"], name="t_srs")]
    new += [h.make_node("Gather", [qn, "input_ids"], ["t_q"], name="t_gq", axis=0),                       # [B,T,nblk,bs/2] uint8
            h.make_node("BitShift", ["t_q", "tbl_four"], ["t_hi"], name="t_hi", direction="RIGHT"),
            h.make_node("BitShift", ["t_q", "tbl_four"], ["t_l0"], name="t_l0", direction="LEFT"),
            h.make_node("BitShift", ["t_l0", "tbl_four"], ["t_lo"], name="t_lo", direction="RIGHT"),
            h.make_node("Cast", ["t_lo"], ["t_lof"], name="t_clo", to=T.FLOAT), h.make_node("Cast", ["t_hi"], ["t_hif"], name="t_chi", to=T.FLOAT),
            h.make_node("Unsqueeze", ["t_lof", "tbl_ax"], ["t_lou"], name="t_ulo"), h.make_node("Unsqueeze", ["t_hif", "tbl_ax"], ["t_hiu"], name="t_uhi"),
            h.make_node("Concat", ["t_lou", "t_hiu"], ["t_pairs"], name="t_cat", axis=-1),                # [B,T,nblk,bs/2,2]
            h.make_node("Reshape", ["t_pairs", "tbl_rs4"], ["t_w4"], name="t_rs4")]                         # [B,T,nblk,bs]
    if zn:
        new += [h.make_node("Gather", ["tbl_zp", "input_ids"], ["t_z"], name="t_gz", axis=0), h.make_node("Cast", ["t_z"], ["t_zf"], name="t_cz", to=T.FLOAT)]
        zf = "t_zf"
    else:
        new += [h.make_node("Cast", ["tbl_zp_c"], ["t_zf"], name="t_cz", to=T.FLOAT)]
        zf = "t_zf"
    new += [h.make_node("Gather", ["tbl_s3", "input_ids"], ["t_s"], name="t_gs", axis=0),
            h.make_node("Sub", ["t_w4", zf], ["t_wz"], name="t_sub"), h.make_node("Mul", ["t_wz", "t_s"], ["t_wd"], name="t_mul"),
            h.make_node("Reshape", ["t_wd", "tbl_rs3"], ["t_flat"], name="t_rs3")]
    if nblk * bs != K:
        new += [h.make_node("Slice", ["t_flat", "tbl_z0", "tbl_kk", "tbl_ax2"], ["/model/embed_tokens/Gather_output_0"], name="t_slice")]
    else:
        new += [h.make_node("Identity", ["t_flat"], ["/model/embed_tokens/Gather_output_0"], name="t_id")]
    replace_node(m, "/model/embed_tokens/Gather", new)


def scales_to_fp16(m):
    """store every MatMulNBits scales initializer as fp16 followed by Cast->fp32 (folded at load); other consumers (the table reshape) read the cast output."""
    ini = inits(m)
    casts, rename = [], {}
    for n in m.graph.node:
        if n.op_type == "MatMulNBits" and n.input[2] not in rename:
            sn = n.input[2]
            if sn not in ini:
                continue
            arr = nh.to_array(ini[sn]).astype(np.float16)
            ini[sn].CopyFrom(nh.from_array(arr, sn + "_f16"))
            casts.append(h.make_node("Cast", [sn + "_f16"], [sn + "_f32"], name=sn + "_cast", to=T.FLOAT))
            rename[sn] = sn + "_f32"
    for n in m.graph.node:
        n.input[:] = [rename.get(x, x) for x in n.input]
    nodes = casts + list(m.graph.node)
    del m.graph.node[:]
    m.graph.node.extend(nodes)


def build(spec_name, kv, fp32_path, out_dir):
    kv = dict(kv)
    block = int(kv.get("block", 32)); sym = kv.get("sym", "0") == "1"; table = kv.get("table", "q4")
    tblock = int(kv.get("tblock", min(block, 64))); f16s = kv.get("f16s", "1") == "1"; algo = kv.get("algo", "rtn")
    path = f"{out_dir}/{spec_name}.onnx"
    if kv.get("dyn"):
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(fp32_path, path, op_types_to_quantize=["MatMul", "Gather"], weight_type=QuantType.QUInt8, per_channel=True, reduce_range=False)
        return path
    m = onnx.load(fp32_path)
    lin = linear_nodes(m)
    n_layers = 1 + max(layer_of(n.name) for n in lin)
    e8 = int(kv.get("edge8", 0))
    attn, mlp, layers = kv.get("attn"), kv.get("mlp"), kv.get("layers", "q4")
    i8, q4 = [], []
    for n in lin:
        k = proj_kind(n.name); L = layer_of(n.name)
        mode = (attn if k == "attn" else mlp) or layers
        if e8 and (L < e8 or L >= n_layers - e8):
            mode = "i8"
        (i8 if mode == "i8" else q4).append(n.name)
    if i8:
        to_int8_dq(m, i8)
    if table == "i8":
        int8_table(m)
    else:
        # ORT's quantizer quantizes the lm_head separately with the table block size
        m = q4_matmuls(m, [LM], tblock, sym, algo)
    if q4:
        m = q4_matmuls(m, q4, block, sym, algo)
    if table != "i8":
        q4_table_embedding(m)
    if f16s:
        scales_to_fp16(m)
    prune(m)
    onnx.save(m, path)
    return path


if __name__ == "__main__":
    fp32, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for spec in sys.argv[3:]:
        name, _, rest = spec.partition("=")
        kv = dict(x.split(":", 1) for x in rest.split(",") if x)
        p = build(name, kv, fp32, out)
        print(name, kv, round(os.path.getsize(p) / 1e6, 1), "MB", flush=True)
