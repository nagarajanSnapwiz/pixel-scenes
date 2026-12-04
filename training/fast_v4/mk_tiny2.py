import numpy as np, onnx, json
from onnx import helper as h, TensorProto as T, numpy_helper as nh
rng = np.random.default_rng(1)
K, N, BS = 128, 96, 32
def save(name, nodes, ins, outs, inits):
    g = h.make_graph(nodes, name, ins, outs, inits)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)]); m.ir_version = 9
    onnx.save(m, f"tiny/{name}.onnx")
a = rng.standard_normal((1, 3, K)).astype(np.float32)
q = rng.integers(0, 256, (N, K // BS, BS), dtype=np.uint8)
sc = (rng.random((N, K // BS)) * 0.02 + 0.005).astype(np.float32)
W = (q.astype(np.float32) - 128) * sc[..., None]            # [N, nb, BS]
ref = a @ W.reshape(N, K).T                                  # [1,3,N]
for acc in (0, 4):
    save(f"mm8_acc{acc}", [h.make_node("MatMulNBits", ["a", "b", "s"], ["o"], domain="com.microsoft", K=K, N=N, bits=8, block_size=BS, accuracy_level=acc)],
         [h.make_tensor_value_info("a", T.FLOAT, [1, "n", K])], [h.make_tensor_value_info("o", T.FLOAT, [1, "n", N])], [nh.from_array(q, "b"), nh.from_array(sc.reshape(-1), "s")])
json.dump({"a": a.flatten().tolist(), "ref": ref.flatten().tolist(), "K": K, "N": N}, open("tiny/mm8_ref.json", "w"))
# 8-bit with zero points
zp = rng.integers(100, 156, (N * (K // BS),), dtype=np.uint8)
Wz = (q.astype(np.float32) - zp.reshape(N, -1)[..., None].astype(np.float32)) * sc[..., None]
json.dump({"a": a.flatten().tolist(), "ref": (a @ Wz.reshape(N, K).T).flatten().tolist()}, open("tiny/mm8z_ref.json", "w"))
save("mm8z_acc0", [h.make_node("MatMulNBits", ["a", "b", "s", "z"], ["o"], domain="com.microsoft", K=K, N=N, bits=8, block_size=BS, accuracy_level=0)],
     [h.make_tensor_value_info("a", T.FLOAT, [1, "n", K])], [h.make_tensor_value_info("o", T.FLOAT, [1, "n", N])], [nh.from_array(q, "b"), nh.from_array(sc.reshape(-1), "s"), nh.from_array(zp, "z")])
# DQ(int8 per-channel axis 1)->MatMul reference
w8 = rng.integers(-127, 128, (K, N), dtype=np.int8); s8 = (rng.random(N) * 0.02 + 0.005).astype(np.float32)
json.dump({"a": a.flatten().tolist(), "ref": (a @ (w8.astype(np.float32) * s8)).flatten().tolist()}, open("tiny/dqmm2_ref.json", "w"))
save("dqmm2", [h.make_node("DequantizeLinear", ["w", "s"], ["wf"], axis=1), h.make_node("MatMul", ["a", "wf"], ["o"])],
     [h.make_tensor_value_info("a", T.FLOAT, [1, "n", K])], [h.make_tensor_value_info("o", T.FLOAT, [1, "n", N])], [nh.from_array(w8, "w"), nh.from_array(s8, "s")])
print("ok")
