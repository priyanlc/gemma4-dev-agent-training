import json, collections, statistics as st, re
S=[json.loads(l) for l in open("data/trace-dataset/sessions_flagged.jsonl")]
S=[s for s in S if s.get("infra") is None]
def fam(s):
    if s.get("src_adapter"): return "adapter-"+s["src_adapter"]
    return {"475cc9b7":"budget-fit","2819f2e4":"t2.33"}.get(s.get("src_prompt") or s.get("system_hash"), "public/other")
for s in S: s["fam"]=fam(s)
P=lambda xs:100*sum(bool(x) for x in xs)/max(1,len(xs))
med=lambda xs:(st.median(xs) if xs else None)
def rate(rows): return f"{P([r['resolved'] for r in rows]):5.1f}% of {len(rows):4d}"
print("== families"); 
for f,g in sorted(collections.Counter(s["fam"] for s in S).items()): print(f"  {f:16s}", rate([s for s in S if s["fam"]==f]))
U=[s for s in S if not s["resolved"]]; R=[s for s in S if s["resolved"]]
print("\n== failure taxonomy (unresolved n=%d)"%len(U))
def fclass(s):
    if not s.get("patch_files"): 
        return "no_patch:"+("call_cap" if s["hit_call_cap"] else "time_cap" if s["hit_time_cap"] else "ended")
    if s.get("first_edit_call") is None and not s.get("patch_src_files"): return "only_nonsource_changes"
    if s.get("patch_hits_gold") is False: return "wrong_location"
    if s.get("patch_covers_gold") is False: return "partial_location"
    return "right_files_wrong_fix"
c=collections.Counter(fclass(s) for s in U)
for k,v in c.most_common(): 
    rows=[s for s in U if fclass(s)==k]
    print(f"  {k:24s} {v:5d} {100*v/len(U):5.1f}%  call_cap {P([r['hit_call_cap'] for r in rows]):4.0f}%  time_cap {P([r['hit_time_cap'] for r in rows]):4.0f}%  med calls {med([r['paid_calls'] for r in rows])}  read gold {P([r.get('first_gold_touch_call') is not None for r in rows]):4.0f}%")
print("  caps among all unresolved: call", round(P([s['hit_call_cap'] for s in U]),1), "time", round(P([s['hit_time_cap'] for s in U]),1))
print("  caps among resolved: call", round(P([s['hit_call_cap'] for s in R]),1), "time", round(P([s['hit_time_cap'] for s in R]),1))
print("\n== wrong_location detail: gold seen but not edited", round(P([s.get('first_gold_touch_call') is not None for s in U if fclass(s)=='wrong_location']),1))
def bins(key, edges, rows=S, label=None):
    out=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        g=[s for s in rows if s.get(key) is not None and lo<=s[key]<hi]
        out.append(f"[{lo},{hi}) {P([x['resolved'] for x in g]):4.0f}% n{len(g)}")
    none=[s for s in rows if s.get(key) is None]
    out.append(f"None {P([x['resolved'] for x in none]):4.0f}% n{len(none)}")
    print(f"  {label or key}: "+" | ".join(out))
print("\n== behaviour vs pass rate (all families)")
bins("first_edit_call",[1,4,7,10,13,17,21,29])
bins("first_gold_touch_call",[0,2,4,7,11,29])
bins("repeat_reads",[0,1,3,6,10,100])
bins("edit_failures",[0,1,2,4,100])
bins("malformed_calls",[0,1,2,100])
bins("n_tests",[0,1,2,4,100])
bins("compactions",[0,1,2,100])
bins("nudges",[0,1,100])
bins("thought_chars_sum",[0,5000,10000,20000,40000,10**7])
bins("max_prompt_tokens",[0,8000,12000,16000,24000,10**6])
bins("gold_add",[0,3,8,20,50,10**6],label="gold lines added")
bins("gold_nfiles",[1,2,3,100],label="gold files")
bins("n_fail_to_pass",[0,2,4,10,10**6],label="FAIL_TO_PASS tests")
print("\n== last targeted test outcome")
for k in ("pass","fail","unknown",None):
    g=[s for s in S if s.get("last_test")==k]; print(f"  last_test={k}: {rate(g)}")
print("\n== hygiene")
for k,lab in (("test_file_edits","edited test files"),("config_edits","edited config"),("stray_files","stray files in patch")):
    g=[s for s in S if s.get(k)]; print(f"  {lab}: {len(g)} sessions ({P([bool(s.get(k)) for s in S]):.1f}%), pass {P([x['resolved'] for x in g]):.0f}%")
print("  submitted:", rate([s for s in S if s['submitted']]), " not submitted:", rate([s for s in S if not s['submitted']]))
print("\n== errors per session (mean) pass vs fail")
ek=collections.Counter()
for s in S: ek.update(s.get("errors") or {})
for k,v in ek.most_common(10):
    print(f"  {k:24s} total {v:6d}  sessions {sum(1 for s in S if (s.get('errors') or {}).get(k))}  mean/sess pass {st.mean([(s.get('errors') or {}).get(k,0) for s in R]):.2f} fail {st.mean([(s.get('errors') or {}).get(k,0) for s in U]):.2f}")
print("\n== waste: paid calls")
tot=sum(s["paid_calls"] for s in S)
w={"repeat_reads":sum(s["repeat_reads"] for s in S),"edit_failures":sum(s["edit_failures"] for s in S),"malformed":sum(s["malformed_calls"] for s in S),"repeat_calls":sum(s["repeat_calls"] for s in S)}
print("  paid calls", tot, {k:f"{v} ({100*v/tot:.1f}%)" for k,v in w.items()})
print("\n== time")
print("  model share", round(100*sum(s['model_s'] for s in S)/max(1,sum(s['model_s']+s['tool_s'] for s in S)),1),"%  pass med seconds", med([s['seconds'] for s in R]), "fail", med([s['seconds'] for s in U]))
print("  calls after last edit (resolved) med/p90", med([s['paid_calls']-(s['last_edit_call'] or 0) for s in R if s.get('last_edit_call')]), sorted([s['paid_calls']-(s['last_edit_call'] or 0) for s in R if s.get('last_edit_call')])[int(.9*len(R))-1] if R else None)
