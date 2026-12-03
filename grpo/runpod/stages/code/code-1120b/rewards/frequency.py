"""Step 1 + step 5 of the slim-prompt plan, on the logged RunPod sessions.

Step 1: how often each removed-rule behaviour shows (share of runs, tasks with it in any run, tasks with it in
        most runs), on gradeable tasks only.
Step 5: does the reward point toward passing? On mixed tasks (some runs pass, some fail) compare the mean of each
        term on passing vs failing runs of the same task.

Run: .venv/bin/python notebooks/06-grpo/rewards/frequency.py
Writes notebooks/06-grpo/data/sessions_detected.jsonl and frequency.json.
"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from detectors import detect, load_trace_calls  # noqa: E402
from frequency_flags import FLAGS  # noqa: E402
from reward import score  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CPU = ROOT / "backups/runpod-2026-11-17/cpu"
OUT = ROOT / "notebooks/06-grpo/data"

TASKS = {}
for p in ("data/factory/iter1/tasks.jsonl", "data/factory/iter3/tasks.jsonl"):
    for line in open(CPU / p):
        r = json.loads(line)
        f2p = r.get("FAIL_TO_PASS") or []
        r["FAIL_TO_PASS"] = json.loads(f2p) if isinstance(f2p, str) else f2p
        TASKS.setdefault(r["instance_id"], r)
BAD = set(json.load(open(OUT / "ungradeable_tasks.json")))


def arm(rel):
    top, sub = rel.parts[1], rel.parts[2]
    if top == "exam-r3":
        return {"8min": "base-8min", "r3e1": "adapter-r3e1", "r3e2": "adapter-r3e2"}[sub.split("-")[0]]
    return "base-20min"


rows = []
for res in sorted(CPU.glob("results/*/*/results.jsonl")):
    rel = res.parent.relative_to(CPU)
    for line in open(res):
        r = json.loads(line)
        t = r["instance_id"]
        if t not in TASKS:
            continue
        d = res.parent / f"s{r['seed']}" / t
        tp = d / "traces" / f"trace_{t}.json"
        if not tp.exists():
            continue
        sess = {"calls": load_trace_calls(tp),
                "patch": (d / "patch.diff").read_text(errors="replace") if (d / "patch.diff").exists() else "",
                "resolved": r.get("resolved"),
                "test_output": (d / "test_output.txt").read_text(errors="replace") if (d / "test_output.txt").exists() else ""}
        det = detect(sess, TASKS[t])
        sc = score(det)
        rows.append({"task": t, "run": str(rel), "arm": arm(rel), "seed": r["seed"], "gradeable": t not in BAD,
                     "cap": "timeout" in (r.get("error") or "") or "turns" in (r.get("error") or ""),
                     **det, "reward": sc["reward"], "shaping": sc["coverage"] + sc["localisation"] - sc["cost"],
                     "cost": sc["cost"], "cost_terms": sc["costs"]})

with open(OUT / "sessions_detected.jsonl", "w") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")

G = [r for r in rows if r["gradeable"] and r["resolved"] is not None]
print(f"sessions {len(rows)}, gradeable {len(G)}, tasks {len({r['task'] for r in G})}, resolved {sum(bool(r['resolved']) for r in G)}")


by_task = collections.defaultdict(list)
for r in G:
    by_task[r["task"]].append(r)
mixed = {t: v for t, v in by_task.items() if 0 < sum(bool(x["resolved"]) for x in v) < len(v)}


def rate(rs):
    return sum(bool(r["resolved"]) for r in rs) / len(rs) if rs else None


freq = {}
print(f"\n{'behaviour':42s} {'runs%':>6s} {'tasks any':>9s} {'tasks most':>10s} {'pass with':>9s} {'pass w/o':>8s} {'mixed: pass>fail / <':>21s}")
for name, f in FLAGS.items():
    hit = [r for r in G if f(r)]
    miss = [r for r in G if not f(r)]
    any_t = sum(1 for v in by_task.values() if any(f(x) for x in v))
    most_t = sum(1 for v in by_task.values() if sum(bool(f(x)) for x in v) * 2 > len(v))
    more = less = 0
    for v in mixed.values():
        p = [bool(f(x)) for x in v if x["resolved"]]
        q = [bool(f(x)) for x in v if not x["resolved"]]
        a, b = sum(p) / len(p), sum(q) / len(q)
        more += a > b
        less += a < b
    freq[name] = {"runs": len(hit), "runs_share": len(hit) / len(G), "tasks_any": any_t, "tasks_most": most_t,
                  "pass_with": rate(hit), "pass_without": rate(miss), "mixed_more_on_pass": more, "mixed_less_on_pass": less}
    pw = f"{rate(hit):.2f}" if hit else "-"
    print(f"{name:42s} {100 * len(hit) / len(G):5.1f}% {any_t:9d} {most_t:10d} {pw:>9s} {rate(miss):8.2f} {more:>10d} / {less:<4d}")

print(f"\ntasks {len(by_task)}, mixed {len(mixed)}")
terms = {"reward": lambda r: r["reward"], "shaping (reward - pass)": lambda r: r["shaping"], "cost": lambda r: r["cost"],
         "coverage": lambda r: r["coverage"], "first edit in gold file": lambda r: float(r["first_edit_in_gold_file"])}
val = {}
for name, f in terms.items():
    more = less = tie = 0
    for v in mixed.values():
        a = sum(f(x) for x in v if x["resolved"]) / sum(1 for x in v if x["resolved"])
        b = sum(f(x) for x in v if not x["resolved"]) / sum(1 for x in v if not x["resolved"])
        more += a > b + 1e-9
        less += a < b - 1e-9
        tie += abs(a - b) <= 1e-9
    val[name] = {"pass_higher": more, "pass_lower": less, "tie": tie}
    print(f"mixed tasks, {name:28s}: higher on passing {more:3d}, lower {less:3d}, tie {tie:3d}")

never = [v for v in by_task.values() if not any(x["resolved"] for x in v)]
spread = sum(1 for v in never if len(v) > 1 and len({round(x["shaping"], 3) for x in v}) > 1)
print(f"never-solved tasks with >= 2 runs: {sum(1 for v in never if len(v) > 1)}; shaping differs across runs on {spread}")

json.dump({"sessions": len(rows), "gradeable": len(G), "tasks": len(by_task), "mixed": len(mixed),
           "frequency": freq, "validation": val,
           "never_solved_multi": sum(1 for v in never if len(v) > 1), "never_solved_shaping_varies": spread,
           "by_arm": {a: len([r for r in G if r["arm"] == a]) for a in sorted({r["arm"] for r in G})}},
          open(OUT / "frequency.json", "w"), indent=1)
