"""After the step-2 baseline: score every train-candidate episode with the pilot reward and pick the 32 tasks whose
two seeds differ most in reward (ties broken by solve rate nearest 0.5, then task id).  Gate: at least 16 of the 64
candidates have a non-zero spread.  Writes grpo/ids/train32.txt and grpo/data/step2_candidates.csv.
Run from ~/gemma4/grpo/pilot with the harness venv:  ../../.venv/bin/python pick_train.py"""
import sys
from pathlib import Path

from episodes import load_tasks, total_reward
from evaluate_pilot import summarise

W = Path.home() / "gemma4"
tasks = load_tasks(W / "data/factory/iter1/tasks.jsonl")
s = summarise(W / "grpo/results/base-train64-T1", tasks)
df = s["episodes"]
df = df[df.resolved.notna()].copy()
df["reward"] = df.apply(total_reward, axis=1)
g = df.groupby("task").agg(n=("reward", "size"), spread=("reward", lambda x: x.max() - x.min()),
                           solve=("r_pass", "mean"), reward=("reward", "mean")).reset_index()
g = g[g.n >= 2]
g["mid"] = (g.solve - .5).abs()
g = g.sort_values(["spread", "mid", "task"], ascending=[False, True, True])
g.to_csv(W / "grpo/data/step2_candidates.csv", index=False)
with_spread = int((g.spread > 1e-6).sum())
print(s["table"].to_string())
print(f"\ncandidates with both seeds graded: {len(g)}; with reward spread: {with_spread}; mixed pass/fail: {int(((g.solve > 0) & (g.solve < 1)).sum())}")
if with_spread < 16:
    sys.exit("GATE FAIL: fewer than 16 candidates with a reward spread")
(W / "grpo/ids/train32.txt").write_text("\n".join(g.task.head(32)) + "\n")
print("wrote train32.txt")
