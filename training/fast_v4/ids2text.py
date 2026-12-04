import sys, json
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("../../../webapp/models/smollm2-scene-v4")
P = {p["id"]: p for p in json.load(open(sys.argv[3] if len(sys.argv) > 3 else "prompts_gate.json"))}
out = open(sys.argv[2], "w")
for l in open(sys.argv[1]):
    r = json.loads(l); out.write(json.dumps({"id": r["id"], "set": P[r["id"]]["set"], "ids": r["ids"], "text": tok.decode(r["ids"], skip_special_tokens=True).strip(), "ntok": len(r["ids"])}) + "\n")
