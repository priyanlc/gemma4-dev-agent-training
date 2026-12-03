"""Training list for the 31B GRPO run from the step-3 rollouts (S1, 31B, 4 seeds, T 1.0, 8 min).

Keeps the mixed tasks (1-3 of 4 seeds resolved): their GRPO groups are guaranteed to have reward spread, since a
pass outscores every fail.  All-pass and all-fail tasks are left out (all-pass groups only teach "clean beats messy",
all-fail groups only the shaping terms).  Errored episodes (resolved null) are ignored.

  python pick_train31b.py RESULTS_DIR OUT_DIR      # RESULTS_DIR holds iter1/ and iter3/ results.jsonl
Writes OUT_DIR/train31b.txt and OUT_DIR/train31b_stats.json.
"""
import collections
import json
import sys
from pathlib import Path

res, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
per = collections.defaultdict(list)
root_of = {}
for root in ("iter1", "iter3"):
    for line in (res / root / "results.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            root_of[r["instance_id"]] = root
            if r.get("resolved") is not None:
                per[r["instance_id"]].append(bool(r["resolved"]))

hist = collections.Counter(sum(v) for v in per.values())
mixed = sorted(t for t, v in per.items() if 0 < sum(v) < len(v))
# most balanced first (p(1-p) largest), then id, so a short run sees the most informative tasks
mixed.sort(key=lambda t: (-(sum(per[t]) / len(per[t])) * (1 - sum(per[t]) / len(per[t])), t))
(out / "train31b.txt").write_text("\n".join(mixed) + "\n")
stats = {"tasks": len(per), "episodes": sum(map(len, per.values())),
         "resolved": sum(map(sum, per.values())), "pass_count_hist": dict(sorted(hist.items())),
         "mixed": len(mixed), "mixed_by_root": dict(collections.Counter(root_of[t] for t in mixed)),
         "all_pass": sum(1 for v in per.values() if all(v)), "all_fail": sum(1 for v in per.values() if not any(v))}
(out / "train31b_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
print(json.dumps(stats))
