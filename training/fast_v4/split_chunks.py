"""Split the planner ONNX (single graph) into K sequential chunk graphs so that a browser can create the sessions ONE AFTER THE OTHER (the wasm heap high-water mark is then
steady-state + one chunk, instead of steady-state + the whole model's transient copies).  Layers are cut at decoder-layer boundaries; shared tensors (embedding output,
rotary cos/sin, 4-D attention mask) are produced by chunk 0 and passed on as extra inputs.   usage: split_chunks.py MODEL.onnx OUTDIR K [--prefix model_c]
writes OUTDIR/<prefix>{i}.onnx and OUTDIR/chunks.json: [{file, layers:[a,b], inputs:[...], outputs:[...]}]  (tensor names are global: JS keeps a name->Tensor dict)."""
import sys, json, os, re, collections
import numpy as np, onnx
from onnx import helper as h, TensorProto as T
src, out, K = sys.argv[1], sys.argv[2], int(sys.argv[3]); prefix = "model_c"
if "--prefix" in sys.argv: prefix = sys.argv[sys.argv.index("--prefix") + 1]
os.makedirs(out, exist_ok=True)
m = onnx.load(src)
inf = onnx.shape_inference.infer_shapes(m, data_prop=False)
vi = {v.name: v for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
nodes = list(m.graph.node); ini = {i.name: i for i in m.graph.initializer}
gin = [i.name for i in m.graph.input]; gout = [o.name for o in m.graph.output]
layer_of = lambda n: (int(re.search(r"/layers\.(\d+)/", n.name).group(1)) if re.search(r"/layers\.(\d+)/", n.name) else None)
NL = 1 + max(layer_of(n) for n in nodes if layer_of(n) is not None)
bounds = [round(i * NL / K) for i in range(K + 1)]
chunk_of_layer = {l: next(c for c in range(K) if bounds[c] <= l < bounds[c + 1]) for l in range(NL)}
prod = {}
for n in nodes:
    for o in n.output: prod[o] = n
# dependence on layer outputs => post
dep_layer = {}
def depends(n):
    k = id(n)
    if k in dep_layer: return dep_layer[k]
    dep_layer[k] = False
    r = layer_of(n) is not None or any((i in prod and depends(prod[i])) for i in n.input)
    dep_layer[k] = r; return r
# nodes that feed (transitively) a layer node must be computed in chunk 0 (pre); everything else not in a layer is post (last chunk)
feeds_layer = set()
def mark(t):
    p = prod.get(t)
    if p is None or id(p) in feeds_layer or layer_of(p) is not None: return
    feeds_layer.add(id(p))
    for i in p.input: mark(i)
for n in nodes:
    if layer_of(n) is not None:
        for i in n.input: mark(i)
assign = {}
for n in nodes:
    L = layer_of(n)
    if L is not None: assign[id(n)] = chunk_of_layer[L]
    elif n.op_type == "Constant": assign[id(n)] = None   # replicated where consumed
    else: assign[id(n)] = 0 if id(n) in feeds_layer else K - 1
# constants: replicate into every chunk that consumes them
cons = collections.defaultdict(set)   # tensor -> chunks consuming
for n in nodes:
    c = assign[id(n)]
    if c is None: continue
    for i in n.input: cons[i].add(c)
chunk_nodes = [[] for _ in range(K)]
for n in nodes:
    c = assign[id(n)]
    if c is None:
        for cc in sorted(cons[n.output[0]]): chunk_nodes[cc].append(n)
    else: chunk_nodes[c].append(n)
spec = []
for c in range(K):
    ns = chunk_nodes[c]; produced = {o for n in ns for o in n.output}
    used = {i for n in ns for i in n.input if i}
    ins = [t for t in used if t not in produced and t not in ini]            # activations / graph inputs
    extern_out = set()
    for t in produced:
        if t in gout or any(c2 != c for c2 in cons.get(t, ())): extern_out.add(t)
    outs = sorted(extern_out)
    spec.append((ns, ins, outs, used))
# keep graph input order for original inputs, deterministic for the rest
def vinfo(name):
    if name in vi: v = onnx.ValueInfoProto(); v.CopyFrom(vi[name]); v.name = name; return v
    return h.make_tensor_value_info(name, T.FLOAT, None)
meta = []
for c, (ns, ins, outs, used) in enumerate(spec):
    ins = sorted(ins, key=lambda t: (gin.index(t) if t in gin else 10**6, t))
    g = h.make_graph(ns, f"chunk{c}", [vinfo(t) for t in ins], [vinfo(t) for t in outs], [ini[t] for t in sorted(used) if t in ini])
    mm = h.make_model(g, opset_imports=m.opset_import); mm.ir_version = m.ir_version
    path = f"{out}/{prefix}{c}.onnx"; onnx.save(mm, path)
    meta.append({"file": os.path.basename(path), "layers": [bounds[c], bounds[c + 1]], "inputs": ins, "outputs": outs, "bytes": os.path.getsize(path)})
    print(c, "layers", bounds[c], bounds[c + 1], "nodes", len(ns), "MB", round(os.path.getsize(path) / 1e6, 1), "in", len(ins), "out", len(outs))
json.dump(meta, open(f"{out}/chunks.json", "w"), indent=1)
