import json, collections, statistics as st, re, os, random
S=[json.loads(l) for l in open("data/trace-dataset/sessions_flagged.jsonl")]
S=[s for s in S if s.get("infra") is None]
TR={}
for d in ["results/iter1","results/iter2"]:
    for src in os.listdir(d):
        rf=f"{d}/{src}/results.jsonl"
        if os.path.exists(rf):
            for l in open(rf):
                try: r=json.loads(l)
                except: continue
                TR[(f"{d.split('/')[1]}/{src}",r["instance_id"],r.get("seed"))]=r.get("trace")
def trace(s):
    p=TR.get((s["source"],s["instance_id"],s["seed"]))
    return json.load(open(p)) if p and os.path.exists(p) else None
random.seed(1)
sample=random.sample(S,1500)
mal=collections.Counter(); mal_ct=[]; mal_keys=collections.Counter(); consec=0; mal_total=0; fwe=collections.Counter(); fwe_ex={}
rep_tool=collections.Counter(); same_range=0; paging=0; reread_after_comp=0; reread_before=0
for s in sample:
    t=trace(s)
    if not t: continue
    prev_mal=False; seen_reads={}; seen_files=set(); pt_prev=None; comp=False; last=[]
    for st_ in t["steps"]:
        if st_.get("source")!="agent" or not st_.get("metrics"): continue
        pt=st_["metrics"].get("prompt_tokens") or 0
        if pt_prev and pt<0.75*pt_prev: comp=True
        pt_prev=pt
        for c in st_.get("tool_calls") or []:
            n=c["function_name"]; a=c.get("arguments") or {}
            o=(st_.get("observation") or {}).get("content")
            oj={}
            try: oj=json.loads(o) if isinstance(o,str) else (o or {})
            except: pass
            key=n+json.dumps(a,sort_keys=True)
            if key in last[-6:]: rep_tool[n]+=1
            last.append(key)
            if "mandatory input parameters" in str(oj.get("error","")):
                mal_total+=1; mal[n]+=1; mal_ct.append(st_["metrics"].get("completion_tokens") or 0); mal_keys[tuple(sorted(a.keys()))]+=1
                if prev_mal: consec+=1
                prev_mal=True
            else: prev_mal=False
            if oj.get("error_type")=="FileWriteError":
                em=oj.get("error_message","")[:90]; k=re.sub(r"/[\w./-]+","PATH",em); fwe[k]+=1; fwe_ex.setdefault(k,(a.get("filepath"),em))
            if n=="read_file":
                f=(a.get("filepath") or "").replace("/workspace/",""); rng=(a.get("start_line"),a.get("end_line"))
                if f in seen_reads:
                    if rng in seen_reads[f]: same_range+=1
                    else: paging+=1
                    if comp: reread_after_comp+=1
                    else: reread_before+=1
                seen_reads.setdefault(f,set()).add(rng)
print("== malformed calls in sample:",mal_total,"by tool",mal.most_common(),"consecutive repeats",consec)
print("   completion tokens of malformed turns p50/p90",st.median(mal_ct) if mal_ct else None,sorted(mal_ct)[int(.9*len(mal_ct))] if mal_ct else None)
print("   arg keys sent",mal_keys.most_common(6))
print("== FileWriteError kinds",fwe.most_common(5)); [print("   ex",k,"->",v) for k,v in list(fwe_ex.items())[:3]]
print("== identical repeated calls by tool",rep_tool.most_common(8))
print("== read_file repeats: same range",same_range,"different range (paging)",paging,"| repeats after a compaction",reread_after_comp,"before",reread_before)
# ---- paired within task
print("\n== paired within task (tasks with both pass and fail sessions)")
by=collections.defaultdict(list)
for s in S: by[s["instance_id"]].append(s)
mixed={k:v for k,v in by.items() if any(x["resolved"] for x in v) and not all(x["resolved"] for x in v)}
print("  mixed tasks",len(mixed),"sessions",sum(len(v) for v in mixed.values()))
feats=["paid_calls","first_edit_call","first_gold_touch_call","first_gold_edit_call","repeat_reads","n_read_calls","read_lines","n_tests","compactions","thought_chars_sum","completion_tokens","malformed_calls","edit_failures","repeat_calls","max_prompt_tokens","patch_add","model_s"]
for f in feats:
    diffs=[]
    for v in mixed.values():
        a=[x[f] for x in v if x["resolved"] and x.get(f) is not None]; b=[x[f] for x in v if not x["resolved"] and x.get(f) is not None]
        if a and b: diffs.append(st.mean(a)-st.mean(b))
    if diffs: print(f"  {f:22s} pass-minus-fail median {st.median(diffs):8.1f}  mean {st.mean(diffs):8.1f}  share pass<fail {100*sum(d<0 for d in diffs)/len(diffs):3.0f}%  n{len(diffs)}")
for f in ["stray_files","test_file_edits","submitted"]:
    a=[bool(x.get(f)) for v in mixed.values() for x in v if x["resolved"]]; b=[bool(x.get(f)) for v in mixed.values() for x in v if not x["resolved"]]
    print(f"  {f:22s} pass {100*sum(a)/len(a):.0f}%  fail {100*sum(b)/len(b):.0f}%")
# ---- right files wrong fix
print("\n== right_files_wrong_fix: grader signals and patch size")
rw=[s for s in S if not s["resolved"] and s.get("patch_files") and s.get("patch_covers_gold")]
sig=collections.Counter()
for s in rw:
    g=s.get("grader_tail") or ""
    if re.search(r"SyntaxError|IndentationError",g): sig["syntax/indent error"]+=1
    elif re.search(r"ImportError|ModuleNotFoundError|NameError|AttributeError",g): sig["import/name/attr error"]+=1
    elif re.search(r"\d+ failed",g): sig["tests failed"]+=1
    elif re.search(r"\d+ error",g): sig["tests errored"]+=1
    elif "passed" in g: sig["all shown passed (skips/missing?)"]+=1
    else: sig["other/empty"]+=1
print("  ",sig.most_common())
ratio=[(s["patch_add"]+s["patch_del"])/max(1,s.get("gold_add",0)+s.get("gold_del",0)) for s in rw]
okr=[(s["patch_add"]+s["patch_del"])/max(1,s.get("gold_add",0)+s.get("gold_del",0)) for s in S if s["resolved"] and s.get("patch_files")]
q=lambda a,p: sorted(a)[int(p*(len(a)-1))]
print("  patch/gold changed-lines ratio: wrong-fix p25/p50/p75",round(q(ratio,.25),2),round(q(ratio,.5),2),round(q(ratio,.75),2)," resolved p25/p50/p75",round(q(okr,.25),2),round(q(okr,.5),2),round(q(okr,.75),2))
print("  wrong-fix ran a test",round(100*sum(s['n_tests']>0 for s in rw)/len(rw)),"%  resolved ran a test",round(100*sum(s['n_tests']>0 for s in S if s['resolved'])/sum(s['resolved'] for s in S)),"%")
# ---- never-solved tasks
print("\n== never-solved tasks (>=3 attempts)")
ns={k:v for k,v in by.items() if len(v)>=3 and not any(x["resolved"] for x in v)}
al={k:v for k,v in by.items() if len(v)>=3 and all(x["resolved"] for x in v)}
def prof(d):
    xs=[v[0] for v in d.values()]
    return f"n{len(d)} gold lines med {st.median([x.get('gold_add',0)+x.get('gold_del',0) for x in xs])} gold src files med {st.median([len(x.get('gold_src_files') or []) for x in xs])} F2P med {st.median([x.get('n_fail_to_pass',0) for x in xs])}"
print("  never:",prof(ns)); print("  always:",prof(al))
nsx=[x for v in ns.values() for x in v]
print("  never-solved sessions: call cap",round(100*sum(bool(x['hit_call_cap']) for x in nsx)/len(nsx)),"%  edited gold file",round(100*sum(bool(x.get('patch_hits_gold')) for x in nsx)/len(nsx)),"%")
