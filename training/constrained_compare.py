"""Agreement between the browser constrained decoder (Node run of test_constrained_e2e.mjs) and the Python constrained output.
usage: constrained_compare.py NODE_OUT.json PY_CON.jsonl [--unc PY_UNC.jsonl]"""
import json, sys, difflib
node = json.load(open(sys.argv[1]))
py = {}
for l in open(sys.argv[2]):
    r = json.loads(l); py[r["i"]] = r["pred"]
unc = {}
if "--unc" in sys.argv:
    for l in open(sys.argv[sys.argv.index("--unc") + 1]):
        r = json.loads(l); unc[r["i"]] = r["pred"]
ids = [int(i) for i in node if int(i) in py]
exact = [i for i in ids if node[str(i)]["text"].strip() == py[i].strip()]
print(f"items {len(ids)}  exact-match {len(exact)}/{len(ids)} = {len(exact) / len(ids):.1%}")
if unc:
    same_unc = [i for i in ids if node[str(i)]["text"].strip() == unc.get(i, "").strip()]
    print(f"node-constrained == python-unconstrained: {len(same_unc)}/{len(ids)}")
for i in ids:
    if i not in exact:
        a, b = py[i].strip().splitlines(), node[str(i)]["text"].strip().splitlines()
        print(f"--- item {i} differs; first differing lines:")
        for d in list(difflib.unified_diff(a, b, "python", "node", lineterm="", n=0))[2:8]:
            print("   ", d)
print("dead ends in node run:", sum(node[str(i)]["deadEnds"] for i in ids))
