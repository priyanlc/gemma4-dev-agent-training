"""Flag sessions whose outcome is an infrastructure artefact: zero-call sandbox errors, and grader runs where pytest or the
package under test could not be imported (No module named pluggy/execnet/pkg_resources/imp or the task's own package)."""
import json, re, collections
IN="data/trace-dataset/sessions.jsonl"; OUT="data/trace-dataset/sessions_flagged.jsonl"
n=collections.Counter()
with open(OUT,"w") as f:
    for l in open(IN):
        s=json.loads(l); why=None
        if s.get("trace_missing") or s.get("trace_bad"): why="no_trace"
        elif s.get("resolved") is None: why="no_result"
        elif s["paid_calls"]==0 and (s.get("error") or "").startswith("Sandbox execution error"): why="sandbox_error"
        else:
            m=re.search(r"No module named .([\w]+)", s.get("grader_tail") or "")
            if s["resolved"] is False and m and (m.group(1) in ("pluggy","execnet","pkg_resources","imp") or m.group(1).split(".")[0] in s["instance_id"].lower()):
                why="grader_env"
        s["infra"]=why; n[why]+=1; f.write(json.dumps(s)+"\n")
print(dict(n))
