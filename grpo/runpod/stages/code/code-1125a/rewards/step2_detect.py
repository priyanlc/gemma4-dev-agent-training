"""Detectors per arm on the RunPod step-2 baseline (full prompt 8min vs slim S0 / S1, 31B, iter1 + iter3, seeds 1-2):
which removed-rule behaviours come back when the rules leave the prompt, and how much reward each arm would earn.

Run: .venv/bin/python notebooks/06-grpo/rewards/step2_detect.py
Reads backups/runpod-2026-11-18-step2 (results.jsonl, traces, patch.diff, test_output.txt per session).
Writes notebooks/06-grpo/data/step2_detected.jsonl and step2_detect.json.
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
STEP2 = ROOT / "backups/runpod-2026-11-18-step2"
OUT = ROOT / "notebooks/06-grpo/data"
ARMS = ("8min", "S1", "S0")

TASKS = {}
for p in ("data/factory/iter1/tasks.jsonl", "data/factory/iter3/tasks.jsonl"):
    for line in open(CPU / p):
        r = json.loads(line)
        f2p = r.get("FAIL_TO_PASS") or []
        r["FAIL_TO_PASS"] = json.loads(f2p) if isinstance(f2p, str) else f2p
        TASKS.setdefault(r["instance_id"], r)
BAD = set(json.load(open(OUT / "ungradeable_tasks.json")))

rows = []
for arm in ARMS:
    for it in ("iter1", "iter3"):
        base = STEP2 / f"{arm}-{it}"
        for line in open(base / "results.jsonl"):
            r = json.loads(line)
            t = r["instance_id"]
            d = base / f"s{r['seed']}" / t
            tp = d / "traces" / f"trace_{t}.json"
            if t not in TASKS or not tp.exists():
                continue
            sess = {"calls": load_trace_calls(tp),
                    "patch": (d / "patch.diff").read_text(errors="replace") if (d / "patch.diff").exists() else "",
                    "resolved": r.get("resolved"),
                    "test_output": (d / "test_output.txt").read_text(errors="replace") if (d / "test_output.txt").exists() else ""}
            det = detect(sess, TASKS[t])
            sc = score(det)
            rows.append({"arm": arm, "iter": it, "task": t, "seed": r["seed"], "gradeable": t not in BAD,
                         "cap": "timeout" in (r.get("error") or "") or "turns" in (r.get("error") or ""),
                         **det, "reward": sc["reward"], "early_edit": sc["early_edit"], "cost": sc["cost"],
                         "cost_terms": sc["costs"]})

with open(OUT / "step2_detected.jsonl", "w") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")

G = [r for r in rows if r["gradeable"] and r["resolved"] is not None]
by = {a: [r for r in G if r["arm"] == a] for a in ARMS}
print("gradeable sessions:", {a: len(v) for a, v in by.items()}, " resolved:", {a: sum(bool(r["resolved"]) for r in v) for a, v in by.items()})
print(f"\n{'behaviour (share of sessions)':42s}" + "".join(f"{a:>8s}" for a in ARMS))
res = {}
for name, fn in FLAGS.items():
    shares = {a: sum(bool(fn(r)) for r in v) / len(v) for a, v in by.items()}
    res[name] = shares
    print(f"{name:42s}" + "".join(f"{100 * shares[a]:7.1f}%" for a in ARMS))


def mean(v, k):
    return sum(r[k] for r in v) / len(v)


print()
for k in ("reward", "cost", "early_edit", "coverage"):
    print(f"mean {k:12s}" + "".join(f"{mean(v, k):8.3f}" for v in by.values()))
first = {a: sorted(r["first_gold_edit_call"] for r in v if r["first_gold_edit_call"]) for a, v in by.items()}
print("first gold edit, median call " + "".join(f"{x[len(x) // 2] if x else '-':>8}" for x in first.values()))
cost_share = {a: collections.Counter(k for r in v for k in r["cost_terms"]) for a, v in by.items()}
print("\ncost term fires (share of sessions)")
for k in sorted({k for c in cost_share.values() for k in c}):
    print(f"  {k:24s}" + "".join(f"{100 * cost_share[a][k] / len(by[a]):7.1f}%" for a in ARMS))
json.dump({"flags": res, "cost_share": {a: {k: c / len(by[a]) for k, c in v.items()} for a, v in cost_share.items()},
           "means": {a: {k: mean(v, k) for k in ("reward", "cost", "early_edit", "coverage")} for a, v in by.items()}},
          open(OUT / "step2_detect.json", "w"), indent=1)
