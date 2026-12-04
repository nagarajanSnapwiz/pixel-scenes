"""Assemble test-report fragments (per-source table, 25 random predictions, failure examples) -> runs/report_parts.md"""
import json, random, re
from eval_lib import fmt_table
d = json.load(open("runs/ft_v3_test/metrics.json"))["metrics"]
keys = ("n", "valid", "none_P", "none_R", "obj_F1", "cap_F1", "count_acc", "size_acc", "rel_F1", "layer_F1", "vocab_pct")
out = ["### per-source (fine-tuned v3, test)\n", fmt_table(d, keys=keys), ""]
rows = [json.loads(l) for l in open("runs/ft_v3_test/preds.jsonl")]
EXTRA = {"sperm", "fetus", "corpse", "corpselike", "suicide", "murder", "kill", "killing", "blood", "bloody", "dead", "rape", "weed", "cocaine", "drugs", "nude", "naked", "sex", "sexy", "nsfw", "porn"}
ok = [r for r in rows if not (EXTRA & set(re.findall(r"[a-z]+", r["input"].lower())))]
out.append("### 25 random test predictions (seed 5; NSFW keyword filter applied)\n")
for r in random.Random(5).sample(ok, 25):
    out.append(f"**[{r['source']}]** `{r['input'][:260]}`\n\nGOLD\n```\n{r['gold']}\n```\nPRED\n```\n{r['pred']}\n```\n")
open("runs/report_parts.md", "w").write("\n".join(out))
print(len(out))
