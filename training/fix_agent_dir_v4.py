"""v4 label post-step: `hold`/`ride` need an animate subject. If the subject's ~anim is still (none/sway/flicker/bob)
and the target's is animate (breathe/patrol), the labeller reversed the relation -> swap. General rule, no word lists.
Rewrites data/scene_graph/labels_v4/{train,train_extra,dev,test,probe}.jsonl in place (backups in labels_v4/pre_agentfix/)."""
import json, re, shutil, os, sys
from validate import validate
ALIVE = {"breathe", "patrol"}
def fix(text):
    anim = {m.group(1): m.group(2) for m in re.finditer(r"^obj (\S+?):.*~(\w+)\s*$", text, re.M)}
    out, n = [], 0
    for l in text.splitlines():
        t = l.split()
        if len(t) == 4 and t[0] == "rel" and t[2] in ("hold", "ride") and anim.get(t[1]) not in ALIVE and anim.get(t[3]) in ALIVE:
            l, n = f"rel {t[3]} {t[2]} {t[1]}", n + 1
        out.append(l)
    return "\n".join(out), n
if __name__ == "__main__":
    D = "../../data/scene_graph/labels_v4/"; os.makedirs(D + "pre_agentfix", exist_ok=True)
    for f in ["train", "train_extra", "dev", "test", "probe"]:
        p = D + f + ".jsonl"; shutil.copy(p, D + "pre_agentfix/" + f + ".jsonl")
        rows, tot = [json.loads(l) for l in open(p)], 0
        for r in rows:
            new, n = fix(r["output"])
            if n:
                assert validate(new, version=4).ok, new
                r["output"], tot = new, tot + n
        with open(p, "w") as fh:
            for r in rows: fh.write(json.dumps(r) + "\n")
        print(f, "swapped", tot)
