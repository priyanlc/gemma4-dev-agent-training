"""Classify tasks by problem-statement type and compare pass rates and failure mix (clean sessions)."""
import json, re, collections
T={}
for pool in ("iter1","val","iter3"):
    for l in open(f"data/factory/{pool}/tasks.jsonl"):
        r=json.loads(l); T[r["instance_id"]]=r["problem_statement"] or ""
for l in open("data/public_tasks.jsonl"):
    r=json.loads(l); T[r["instance_id"]]=r["problem_statement"] or ""
def cls(ps):
    head=ps[:400].lower()
    if re.search(r"traceback \(most recent call last\)|^\s*file \".*\", line \d+|\b\w+error: ",ps,re.I|re.M): return "crash with traceback"
    if re.search(r"\b(add|support|feature|allow|implement|introduce|new option|enhancement|would be nice|request)\b",head): return "feature / new behaviour"
    if re.search(r"\b(doc|docs|documentation|typo|readme)\b",head): return "docs / text"
    if re.search(r"\b(type hint|typing|mypy|annotation)\b",head): return "typing"
    return "wrong behaviour, no traceback"
S=[json.loads(l) for l in open("data/trace-dataset/sessions_flagged.jsonl")]
S=[s for s in S if s.get("infra") is None and s["instance_id"] in T]
def fclass(s):
    if s["resolved"]: return "pass"
    if not s.get("patch_files"): return "no_patch"
    if s.get("patch_hits_gold") is False: return "wrong_files"
    if s.get("patch_covers_gold") is False: return "partial"
    return "wrong_fix"
g=collections.defaultdict(list); tasks=collections.defaultdict(set)
for s in S: c=cls(T[s["instance_id"]]); g[c].append(s); tasks[c].add(s["instance_id"])
print(f"{'class':32s} tasks sessions pass%  wrong_fix partial wrong_files no_patch  callcap%")
for c,rows in sorted(g.items(),key=lambda x:-len(x[1])):
    f=collections.Counter(fclass(s) for s in rows); n=len(rows); u=n-f["pass"]
    print(f"{c:32s} {len(tasks[c]):5d} {n:8d} {100*f['pass']/n:5.1f}   {100*f['wrong_fix']/max(1,u):6.0f}% {100*f['partial']/max(1,u):6.0f}% {100*f['wrong_files']/max(1,u):9.0f}% {100*f['no_patch']/max(1,u):7.0f}%   {100*sum(bool(s.get('hit_call_cap')) for s in rows)/n:5.0f}")
ep=collections.Counter()
for l in open("data/iter2/sft-draft/sft.jsonl"):
    r=json.loads(l)
    if r["turn"]==0: ep[cls(T.get(r["task"],""))]+=1
print("iter2 training episodes by class:",dict(ep))
