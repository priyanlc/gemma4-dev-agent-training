"""Does the agent's own final check predict the hidden tests? Held-out 138 tasks x 4 seeds, base and 1120b step_024.

Per episode, up to the graded submit (the last submit_patch; the whole episode without one):
  pass  = at least one check/test after the last edit, and the last of them exited 0
  fail  = the last check/test after the last edit exited non-zero
  none  = edited but never ran anything after the last edit
  empty = no patch
Then: hidden pass rate per class, and a best-of-4 picker that prefers pass > none > fail > empty (ties at random).
"""
import collections, json, random, sys
from pathlib import Path
sys.path.insert(0, "/workspace/gemma4/stage-v3/rewards")
from detectors import command_kind, load_trace_calls

ROOT = Path("/workspace/gemma4/results/heldout")
RANK = {"pass": 3, "none": 2, "fail": 1, "empty": 0}


def classify(row):
    if not row.get("patch_chars"):
        return "empty", None
    try:
        calls = load_trace_calls(row["trace"])
    except (OSError, ValueError):
        return "notrace", None
    kinds = []
    for c in calls:
        if c["name"] == "submit_patch":
            kinds.append("submit")
        elif c["name"] in ("edit_file", "write_file"):
            kinds.append("edit")
        elif c["name"] == "run_command":
            kinds.append(command_kind(c["command"]))
        else:
            kinds.append("read")
    subs = [i for i, k in enumerate(kinds) if k == "submit"]
    end = subs[-1] if subs else len(kinds)
    edits = [i for i in range(end) if kinds[i] == "edit"]
    start = edits[-1] + 1 if edits else 0
    checks = [i for i in range(start, end) if kinds[i] in ("test", "check")]
    if not checks:
        return "none", None
    last = checks[-1]
    return ("pass" if calls[last]["ok"] else "fail"), kinds[last]


def main():
    out = {}
    for model in ("grpo-base", "grpo-1120b-s24"):
        rows = {}
        for f in sorted((ROOT / model).glob("iter*/results.jsonl")):
            for line in open(f):
                r = json.loads(line)
                rows[(r["instance_id"], r["seed"])] = r
        eps = []
        for (tid, seed), r in rows.items():
            cls, kind = classify(r)
            eps.append({"task": tid, "seed": seed, "cls": cls, "kind": kind, "hidden": bool(r.get("resolved"))})
        by_cls = collections.defaultdict(lambda: [0, 0])
        by_kind = collections.defaultdict(lambda: [0, 0])
        for e in eps:
            by_cls[e["cls"]][0] += 1; by_cls[e["cls"]][1] += e["hidden"]
            if e["cls"] in ("pass", "fail"):
                k = (e["cls"], e["kind"]); by_kind[k][0] += 1; by_kind[k][1] += e["hidden"]
        tasks = collections.defaultdict(list)
        for e in eps:
            tasks[e["task"]].append(e)
        p1 = sum(e["hidden"] for e in eps) / len(eps)
        p4 = sum(any(e["hidden"] for e in v) for v in tasks.values()) / len(tasks)
        pick = 0.0
        for v in tasks.values():
            top = max(RANK.get(e["cls"], 2) for e in v)
            cand = [e for e in v if RANK.get(e["cls"], 2) == top]
            pick += sum(e["hidden"] for e in cand) / len(cand)
        pick /= len(tasks)
        # retry proxy: how often a failed own check came from a patch the hidden tests accept anyway
        out[model] = {"episodes": len(eps), "tasks": len(tasks),
                      "classes": {k: {"n": n, "hidden_pass": round(h / n, 3)} for k, (n, h) in sorted(by_cls.items())},
                      "by_kind": {f"{a}/{b}": {"n": n, "hidden_pass": round(h / n, 3)} for (a, b), (n, h) in sorted(by_kind.items())},
                      "pass@1": round(p1, 3), "pick_by_selfcheck@4": round(pick, 3), "oracle@4": round(p4, 3)}
    print(json.dumps(out, indent=1))
    json.dump(out, open(ROOT / "selfcheck_summary.json", "w"), indent=1)


main()
