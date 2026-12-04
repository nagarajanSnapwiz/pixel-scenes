"""List ONNX initializers by size/dtype and op-type histogram.  usage: quant_inspect.py model.onnx [topN]"""
import sys, collections, onnx
from onnx import TensorProto as T
m = onnx.load(sys.argv[1], load_external_data=False)
top = int(sys.argv[2]) if len(sys.argv) > 2 else 12
dn = {v: k for k, v in T.DataType.items()}
def nbytes(t):
    if t.HasField("raw_data"): return len(t.raw_data)
    n = 1
    for d in t.dims: n *= d
    return n * {1: 4, 10: 2, 11: 8, 7: 8, 6: 4, 3: 1, 2: 1, 16: 2}.get(t.data_type, 4)
rows = sorted(((nbytes(t), t.name, dn[t.data_type], list(t.dims)) for t in m.graph.initializer), reverse=True)
tot = sum(r[0] for r in rows)
print(f"{sys.argv[1]}: {len(rows)} initializers, {tot/1e6:.1f} MB total")
for r in rows[:top]: print(f"  {r[0]/1e6:8.2f} MB  {r[2]:7s} {r[3]}  {r[1]}")
by = collections.Counter(); 
for r in rows: by[r[2]] += r[0]
print("  by dtype:", {k: round(v/1e6, 1) for k, v in by.most_common()})
ops = collections.Counter(n.op_type for n in m.graph.node)
print("  ops:", dict(ops.most_common()))
print("  opsets:", {o.domain or "ai.onnx": o.version for o in m.opset_import})
