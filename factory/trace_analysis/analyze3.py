import json, collections, re, random
S=[json.loads(l) for l in open("data/trace-dataset/sessions.jsonl")]
S=[s for s in S if not s.get("trace_missing") and s.get("resolved") is not None]
z=[s for s in S if not s["resolved"] and not s.get("patch_files") and s["paid_calls"]==0]
print("zero-call failures",len(z),collections.Counter((s["error"] or "none")[:60] for s in z).most_common(5), "model calls", collections.Counter(s["model_calls"] for s in z).most_common(4), "by source", collections.Counter(s["source"] for s in z).most_common(4))
rw=[s for s in S if not s["resolved"] and s.get("patch_files") and s.get("patch_covers_gold")]
random.seed(3); err_lines=collections.Counter(); ex=[]
for s in rw:
    g=s.get("grader_tail") or ""
    m=re.findall(r"(ImportError|ModuleNotFoundError|NameError|AttributeError|TypeError)[^\n]{0,110}",g)
    for x in m[:1]:
        k=re.sub(r"'[^']*'","'X'",x)[:80]; err_lines[k]+=1
        if len(ex)<8 and random.random()<0.05: ex.append((s["instance_id"],x[:140]))
print("\ngrader error kinds",err_lines.most_common(8))
for e in ex: print("  ex",e)
print("  'cannot import name' in",sum(1 for s in rw if "cannot import name" in (s.get("grader_tail") or "")),"of",len(rw))
print("  'has no attribute' in",sum(1 for s in rw if re.search(r"has no attribute",s.get("grader_tail") or "")))
print("  TypeError in",sum(1 for s in rw if "TypeError" in (s.get("grader_tail") or "")))
