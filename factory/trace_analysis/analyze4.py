import json,collections,re,os
S=[json.loads(l) for l in open("data/trace-dataset/sessions_flagged.jsonl")]
S=[s for s in S if s.get("infra") is None]
U=[s for s in S if not s["resolved"]]
rw=[s for s in U if s.get("patch_files") and s.get("patch_covers_gold")]
r=lambda s:(s["patch_add"]+s["patch_del"])/max(1,s.get("gold_add",0)+s.get("gold_del",0))
P=lambda xs:round(100*sum(bool(x) for x in xs)/max(1,len(xs)))
print("wrong-fix n",len(rw),"call cap",P([s["hit_call_cap"] for s in rw]),"% | patch < half of gold size",P([r(s)<0.5 for s in rw]),"% | > 2x gold",P([r(s)>2 for s in rw]),"% | ran a test",P([s["n_tests"]>0 for s in rw]),"% | last test pass",P([s.get("last_test")=="pass" for s in rw]),"%")
R=[s for s in S if s["resolved"]]
print("resolved: patch < half gold",P([r(s)<0.5 for s in R]),"% | > 2x",P([r(s)>2 for s in R]),"% | ran a test",P([s["n_tests"]>0 for s in R]),"%")
pl=[s for s in U if s.get("patch_files") and s.get("patch_hits_gold") and s.get("patch_covers_gold") is False]
miss=collections.Counter()
for s in pl:
    for f in set(s["gold_src_files"])-set(s["patch_files"]):
        b=os.path.basename(f)
        miss["__init__.py" if b=="__init__.py" else ("docs/changelog" if re.search(r"(doc|changelog|news|changes|readme)",f,re.I) else ("non-py" if not f.endswith(".py") else "other .py"))]+=1
print("partial-location n",len(pl),"missing gold files by kind",miss.most_common())
onlysoft=sum(1 for s in pl if all((not f.endswith(".py")) or re.search(r"(doc|changelog|news)",f,re.I) for f in set(s["gold_src_files"])-set(s["patch_files"])))
print("  partial where every missing file is non-.py or docs:",onlysoft)
for k in (1,2,3):
    pyc=lambda s:len([f for f in (s.get("gold_src_files") or []) if f.endswith(".py")])
    g=[s for s in S if (pyc(s)==k if k<3 else pyc(s)>=3)]
    print("  gold .py src files", str(k)+("+" if k==3 else ""), "pass", P([x["resolved"] for x in g]), "% n", len(g))
