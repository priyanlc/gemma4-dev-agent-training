import json, re, sys, glob
from pathlib import Path
R = Path.home() / "gemma4/results/iter1/fail5-25min"
T = {json.loads(l)["instance_id"]: json.loads(l) for l in open(Path.home() / "gemma4/data/factory/iter1/tasks.jsonl")}
res = [json.loads(l) for l in open(R / "results.jsonl")]
files = lambda p: sorted(set(re.findall(r"^diff --git a/(\S+)", p or "", re.M)))
for r in sorted(res, key=lambda r: (r["instance_id"], r["seed"])):
    i, s = r["instance_id"], r["seed"]
    d = R / f"s{s}" / i
    t = json.load(open(d / "traces" / f"trace_{i}.json"))
    st = t["steps"]; fm = t.get("final_metrics", {})
    agent = [x for x in st if x["source"] == "agent"]
    calls = [c for x in agent for c in (x.get("tool_calls") or [])]
    names = [c["function_name"] for c in calls]
    sub = "submit_patch" in names
    comp = [((x.get("metrics") or {}).get("completion_tokens")) for x in agent]
    comp = [c for c in comp if c is not None]
    first_edit = next((k + 1 for k, c in enumerate(calls) if c["function_name"] == "run_command" and "write_bytes" in str(c["arguments"])), None)
    pf = files(open(d / "patch.diff").read()) if (d / "patch.diff").exists() else []
    gf = files(T[i]["patch"])
    end = "submit" if sub else (r["error"] or ("time" if r["seconds"] > 1480 else "calls" if len(names) >= 36 else "no tool call / nudges"))
    print(f"== {i} s{s}: {r['seconds']:.0f}s, {len(names)} calls, agent turns {len(agent)}, end={end}, first edit at call {first_edit}")
    print(f"   tokens: prompt total {fm.get('total_prompt_tokens')}, completion total {fm.get('total_completion_tokens')}, per-turn completion max {max(comp) if comp else None}")
    print(f"   patch files {pf} | gold files {gf} | overlap {sorted(set(pf) & set(gf))}")
    to = (d / "test_output.txt").read_text(errors="replace") if (d / "test_output.txt").exists() else ""
    fails = re.findall(r"^(?:FAILED|ERROR) (\S+)", to, re.M)
    summ = re.findall(r"=+ (.*(?:passed|failed|error).*) =+", to)
    print(f"   tests: {summ[-1] if summ else to[-200:].strip()!r} | failing: {fails[:4]}")
