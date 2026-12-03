"""Write monitor.ipynb (next to this file): a read-only view of a running GRPO pilot.

Reads only the files the pilot writes (runs/<run>/episodes.jsonl, train_log.jsonl, rollouts/stepNNN/results.jsonl);
loads no model and never touches the GPU, so it is safe to run while training.
Usage: python3 build_monitor.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md("""
# GRPO pilot monitor (read-only)

Re-run all cells to refresh. Reads the run's JSONL files only: no model, no GPU.
Do **not** run `grpo_pilot_spark.ipynb` here while the pilot trains (it loads a second 12B).
""")

code("""
import json, time
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

RUNS = Path.home() / "gemma4/grpo/runs"
RUN = sorted(RUNS.glob("pilot-12b-s1-*"), key=lambda p: p.stat().st_mtime)[-1]   # newest run; or set by hand
W = {"r_pass": 1.0, "r_coverage": 0.3, "r_localisation": 0.2, "r_early": 0.1, "r_cost": 1.0, "r_eff": 0.1}


def jsonl(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


print("run", RUN.name, "| now", time.strftime("%H:%M:%S UTC", time.gmtime()))
""")

md("## Rollout in progress")
code("""
steps = sorted((RUN / "rollouts").glob("step*")) if (RUN / "rollouts").exists() else []
if steps:
    cur = steps[-1]
    done = jsonl(cur / "results.jsonl")
    started = (cur / "ids.txt").stat().st_mtime
    print(f"{cur.name}: {len(done)} of 32 episodes done, {sum(bool(r.get('resolved')) for r in done)} resolved, "
          f"{(time.time() - started) / 60:.0f} min since start")
    print((cur / "rollout.log").read_text().splitlines()[-1] if (cur / "rollout.log").exists() else "")
else:
    print("no rollout yet (model loading or decoded-batch check)")
""")

md("## Episodes per step\nOne row per training step: pass rate, mean reward, groups with spread (tasks whose 8 episodes do not all score the same), cost shares.")
code("""
ep = pd.DataFrame(jsonl(RUN / "episodes.jsonl"))
if ep.empty:
    print("no finished step yet")
else:
    ok = ep[ep.r_pass.notna()].copy()
    ok["reward"] = sum(W[k] * ok[k].fillna(0) for k in W if k in ok)  # runs before r_eff lack the column
    spread = ok.groupby(["step", "task"]).reward.agg(lambda s: s.max() - s.min() > 1e-6).groupby("step").mean()
    costs = ep.costs.apply(lambda c: c or {})
    if "watched" in ep:  # reward v2.1 logs broad_test_runs and extra_submits here, uncharged
        costs = pd.Series([{**c, **(w if isinstance(w, dict) else {})} for c, w in zip(costs, ep.watched)], index=ep.index)
    for name in ["failed_edits", "scratch_files", "no_check_after_edit", "test_file_writes", "broad_test_runs", "extra_submits"]:
        ep[name] = costs.apply(lambda c: name in c)
    per = pd.DataFrame({
        "episodes": ep.groupby("step").size(),
        "errored": ep.groupby("step").resolved.apply(lambda s: s.isna().sum()),
        "pass_rate": ok.groupby("step").r_pass.mean(),
        "reward": ok.groupby("step").reward.mean(),
        "groups_with_spread": spread,
        "first_gold_edit_call_median": ok.groupby("step").first_gold_edit_call.median(),
        "calls_median": ep.groupby("step").calls.median(),
        "minutes_median": ep.groupby("step").seconds.median() / 60,
        **{f"share_{n}": ep.groupby("step")[n].mean() for n in
           ["failed_edits", "scratch_files", "no_check_after_edit", "test_file_writes", "broad_test_runs", "extra_submits"]},
    })
    display(per.round(3))
""")

md("## Trends")
code("""
if not ep.empty:
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
    per[["pass_rate", "reward"]].plot(ax=ax[0], marker="o", title="pass rate and mean reward")
    per[["groups_with_spread"]].plot(ax=ax[1], marker="o", title="groups with spread", ylim=(0, 1.05))
    per[[c for c in per if c.startswith("share_")]].plot(ax=ax[2], marker="o", title="cost shares")
    for a in ax:
        a.set_xlabel("step"); a.grid(alpha=.3)
    plt.tight_layout(); plt.show()
""")

md("## Per task (latest step)\nRewards of the 8 episodes per task: a column of identical values teaches nothing.")
code("""
if not ep.empty:
    last = ok[ok.step == ok.step.max()]
    display(last.pivot_table(index="task", columns="seed", values="reward").round(2))
""")

md("## Trainer log\nWhat TRL logged at each optimiser step: loss, reward, importance-sampling ratios, step time.")
code("""
tl = pd.DataFrame(jsonl(RUN / "train_log.jsonl"))
if tl.empty:
    print("no optimiser step logged yet")
else:
    keep = [c for c in tl.columns if c in ("step", "time", "loss", "reward", "reward_std", "grad_norm", "learning_rate",
                                           "step_time") or "sampling" in c or c.startswith("pilot/")]
    display(tl[keep].round(4))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = HERE / "monitor.ipynb"
out.write_text(json.dumps(nb, indent=1) + "\n")
print("wrote", out.name, len(cells), "cells")
