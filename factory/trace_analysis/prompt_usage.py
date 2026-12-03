"""For each Budget-Fit instruction: how often its situation arises, compliance, and how often thoughts refer to it (clean budget-fit sessions)."""
import json, re, os, collections
S=[json.loads(l) for l in open("data/trace-dataset/sessions_flagged.jsonl")]
S=[s for s in S if s.get("infra") is None and s.get("src_prompt")=="475cc9b7"]
TR={}
for d in ["results/iter1","results/iter2"]:
    for src in os.listdir(d):
        rf=f"{d}/{src}/results.jsonl"
        if os.path.exists(rf):
            for l in open(rf):
                try: r=json.loads(l); TR[(f"{d.split('/')[1]}/{src}",r["instance_id"],r.get("seed"))]=r.get("trace")
                except: pass
echo={"edit by call 12 / budget":r"\b12(th)?\b.{0,30}(call|tool)|tool[- ]call budget|calls? (left|remaining)|budget",
      "targeted test only":r"targeted test|only (run|the) (specific|relevant) test|not run (the )?(full|whole|entire) (test )?suite",
      "never edit tests":r"(not|never|shouldn't|should not) (modify|edit|change|touch) (the )?test",
      "ignore broken existing tests":r"pre-?existing|unrelated (test )?fail|already fail|broken test",
      "graph tools":r"search_similar_code|get_code_neighbors|get_code_subgraph",
      "docs_src":r"docs_src",
      "outside /workspace / pip":r"site-packages|/usr/|pip install|outside /workspace",
      "patch_size > 0":r"patch_size|files_changed",
      "minimal fix / no refactor":r"minimal (fix|change)|not refactor"}
E=collections.Counter(); n=0
m=dict(bare=0,anytest=0,outside=0,pip=0,graph=0,grep_head=0,find_tests=0,le10=0,edit_by12=0,expl_after20=0,after_pass_extra=[],docs_src_tasks=0,docs_src_edit=0,sessions_with_tests=0)
for s in S:
    p=TR.get((s["source"],s["instance_id"],s["seed"]))
    if not p or not os.path.exists(p): continue
    t=json.load(open(p)); n+=1
    thoughts=" ".join((x.get("message") or "") for x in t["steps"] if x.get("source")=="agent")
    for k,rx in echo.items():
        if re.search(rx,thoughts,re.I): E[k]+=1
    paid=0; passed_at=None; extra=0; explore_after20=False; had_test=False
    for x in t["steps"]:
        for c in x.get("tool_calls") or []:
            nm=c["function_name"]; a=c.get("arguments") or {}
            if nm not in ("submit_patch","get_status"): paid+=1
            cmd=a.get("command","") if nm=="run_command" else ""
            if re.search(r"\bpytest\b|unittest",cmd):
                had_test=True
                if re.search(r"\bpytest\s*(-[\w-]+\s*)*($|[;&|])|unittest discover",cmd): m["bare"]+=1
                o=str((x.get("observation") or {}).get("content"))
                if re.search(r"\d+ passed",o) and not re.search(r"\d+ (failed|error)",o) and passed_at is None: passed_at=paid
            if re.search(r"/usr/|site-packages|/wheels",cmd): m["outside"]+=1
            if re.search(r"\bpip\b",cmd): m["pip"]+=1
            if nm in ("search_similar_code","get_code_neighbors","get_code_subgraph"): m["graph"]+=1
            if re.search(r"git grep.*\|\s*head",cmd): m["grep_head"]+=1
            if re.search(r"find tests",cmd): m["find_tests"]+=1
            if paid>20 and nm in ("read_file",) or (paid>20 and re.match(r"(git )?grep|find ",cmd.strip())): explore_after20=True
            if passed_at is not None and nm not in ("submit_patch","get_status") and paid>passed_at: extra+=1
            if nm=="submit_patch" and passed_at is not None: m["after_pass_extra"].append(extra); passed_at=None
    m["sessions_with_tests"]+=had_test
    m["le10"]+=s["paid_calls"]<=10
    m["edit_by12"]+=(s.get("first_edit_call") or 99)<=12
    m["expl_after20"]+=explore_after20
    if (s.get("repo") or "").startswith("fastapi"): m["docs_src_tasks"]+=1
P=lambda k:f"{100*m[k]/n:.1f}%"
print("clean budget-fit sessions with traces:",n)
print("thought mentions (share of sessions):",{k:f"{100*v/n:.1f}%" for k,v in E.most_common()})
print("sessions <=10 calls",P("le10")," first edit by call 12",P("edit_by12")," exploring after call 20",P("expl_after20"))
print("sessions that ran a test",P("sessions_with_tests")," bare/full-suite test commands",m["bare"]," commands outside /workspace",m["outside"]," pip commands",m["pip"]," graph-tool calls",m["graph"])
print("git grep|head usage",m["grep_head"]," find tests usage",m["find_tests"]," fastapi tasks",m["docs_src_tasks"])
a=m["after_pass_extra"]; print("after a passing test: sessions",len(a)," submitted next call",sum(1 for x in a if x==0)," median extra calls",sorted(a)[len(a)//2] if a else None)
print("test-file edits (sessions)",sum(1 for s in S if s.get("test_file_edits")),"of",len(S))
