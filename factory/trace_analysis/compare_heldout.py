"""Paired held-out comparison of adapters vs base on clean pairs (both arms graded properly), from the flagged trace dataset."""
import json, collections, math, statistics as st, sys
S=[json.loads(l) for l in open("data/trace-dataset/sessions_flagged.jsonl")]
idx={(s["source"],s["instance_id"],s["seed"]):s for s in S}
def arm(src): return {(s["instance_id"],s["seed"]):s for s in S if s["source"]==src}
def sign_p(w,l):
    n=w+l
    if n==0: return 1.0
    k=min(w,l); return min(1.0,2*sum(math.comb(n,i) for i in range(k+1))/2**n)
def summ(rows):
    if not rows: return {}
    return dict(n=len(rows),pass_=sum(bool(r["resolved"]) for r in rows),call_cap=sum(bool(r.get("hit_call_cap")) for r in rows),
                time_cap=sum(bool(r.get("hit_time_cap")) for r in rows),calls_med=st.median([r["paid_calls"] for r in rows]),
                secs_med=round(st.median([r["seconds"] or 0 for r in rows])),submit=sum(bool(r.get("submitted")) for r in rows),
                malformed=sum(r.get("malformed_calls",0) for r in rows),stray=sum(bool(r.get("stray_files")) for r in rows),
                compl_tok_med=st.median([r.get("completion_tokens",0) for r in rows]))
out={}
pools=[("val","iter1/heldout-base-val","iter1/heldout-adapter-val","iter2/heldout-iter2-val"),
       ("iter1","iter1/heldout-base-iter1","iter1/heldout-adapter-iter1","iter2/heldout-iter2-iter1"),
       ("iter3","iter2/iter3-heldout",None,"iter2/heldout-iter2-iter3")]
for pool,b,a1,a2 in pools:
    B,A2=arm(b),arm(a2); A1=arm(a1) if a1 else {}
    raw=[k for k in A2 if k in B]
    keys=[k for k in raw if B[k].get("infra") is None and A2[k].get("infra") is None]
    w=sum(1 for k in keys if A2[k]["resolved"] and not B[k]["resolved"]); l=sum(1 for k in keys if B[k]["resolved"] and not A2[k]["resolved"])
    r={"raw_pairs":len(raw),"clean_pairs":len(keys),"base":summ([B[k] for k in keys]),"iter2":summ([A2[k] for k in keys]),"w":w,"l":l,"p":round(sign_p(w,l),3),
       "infra_base":sum(1 for k in raw if B[k].get("infra")),"infra_iter2":sum(1 for k in raw if A2[k].get("infra"))}
    tasks=collections.defaultdict(lambda:[0,0])
    for k in keys: tasks[k[0]][0]+=bool(B[k]["resolved"]); tasks[k[0]][1]+=bool(A2[k]["resolved"])
    r["tasks_any_base"]=sum(1 for v in tasks.values() if v[0]); r["tasks_any_iter2"]=sum(1 for v in tasks.values() if v[1]); r["n_tasks"]=len(tasks)
    if A1:
        k3=[k for k in keys if k in A1 and A1[k].get("infra") is None]
        w1=sum(1 for k in k3 if A2[k]["resolved"] and not A1[k]["resolved"]); l1=sum(1 for k in k3 if A1[k]["resolved"] and not A2[k]["resolved"])
        r["vs_iter1"]={"pairs":len(k3),"base":sum(bool(B[k]["resolved"]) for k in k3),"iter1":sum(bool(A1[k]["resolved"]) for k in k3),"iter2":sum(bool(A2[k]["resolved"]) for k in k3),"w":w1,"l":l1,"p":round(sign_p(w1,l1),3),
                       "iter1_summ":summ([A1[k] for k in k3])}
    out[pool]=r
W=sum(out[p]["w"] for p in out); L=sum(out[p]["l"] for p in out)
out["all"]={"w":W,"l":L,"p":round(sign_p(W,L),3),"base":sum(out[p]["base"].get("pass_",0) for p in out if p!="all"),"iter2":sum(out[p]["iter2"].get("pass_",0) for p in out if p!="all"),"pairs":sum(out[p]["clean_pairs"] for p in out if p!="all")}
json.dump(out,open("data/trace-dataset/heldout_iter2_compare.json","w"),indent=1)
print(json.dumps(out,indent=1))
