import collections, json, re
from validate import validate
import os; P=os.environ.get("SCENE_PROJECT", "..").rstrip("/"); L=P+"/data/scene_graph/labels_v4/"
def rd(n): return [json.loads(l) for l in open(L+n+".jsonl")]
def stats(rows,name):
    n=len(rows); anim=collections.Counter(); shape=collections.Counter(); far=faces=onfar=none=nr=no=land=0; relc=collections.Counter()
    for r in rows:
        p=validate(r["output"],version=4)
        assert p.ok, (r["id"],p.errors)
        p=p.parsed
        if p["none"]: none+=1; continue
        no+=len(p["objs"]); nr+=len(p["rels"]); land+= not p["objs"]
        far+=any(l["role"]=="far" for l in p["layers"])
        for l in p["layers"]:
            if l.get("shape"): shape[l["shape"]]+=1
        for o in p["objs"]: anim[o["anim"]]+=1
        for x in p["rels"]:
            relc[x["rel"]]+=1; faces+=x["rel"]=="faces"; onfar+=x["b"]=="far"
    d=n-none
    print(f"[{name}] n={n} none={none} ({none/n:.1%}) landscape-only={land} far={far} ({far/n:.1%}) faces={faces} rels-to-far={onfar} objs/item={no/d:.2f} rels/item={nr/d:.2f}")
    tot=sum(anim.values()); print("   anim", {k:f"{v} ({v/tot:.0%})" for k,v in anim.most_common()}, "| shape", dict(shape.most_common()))
    print("   rels", dict(relc.most_common()))
for n in ("test","dev","probe","train","train_extra"): stats(rd(n),n)
ex=rd("train_extra"); meta={json.loads(l)["id"]:json.loads(l) for l in open(P+"/data/scene_graph/splits_v4/train_extra.jsonl")}
by=collections.defaultdict(list)
for r in ex: by[meta[r["id"]]["bucket"]].append(r)
for b,v in sorted(by.items()): stats(v,"extra:"+b)
# drops
c=collections.Counter(); tot=0
for n in ("test","dev","train","train_extra","probe"):
    for l in open(L+n+"_dropped.jsonl"):
        r=json.loads(l); tot+=1
        e=r["errors"][0] if r["errors"] else "?"
        c[re.sub(r"'[^']*'","'X'",e)[:60]]+=1
print("drops",tot,c.most_common(8))
import glob
cost=sum(json.load(open(f))["cost_usd_assumed_prices"] for f in glob.glob(L+"*_summary.json") if "pilot" not in f)
print("full-run cost (assumed prices)",round(cost,2))
