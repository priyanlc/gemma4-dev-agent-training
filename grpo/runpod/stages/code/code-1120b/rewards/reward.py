"""Combined GRPO reward for the slim-prompt plan.

    R = pass + w_cov * coverage + w_loc * localisation + w_early * early_edit - min(cost_cap, sum of costs)
        + w_eff * efficiency

pass is the hidden-test result (0/1). The shaping terms are zeroed when the patch breaks the build or causes
regressions. Costs apply to failing runs too: in groups where every sample fails, they are the only signal
about the rules removed from the prompt. With the default weights a passing run always outscores a failing one.

Reward v2 (2026-11-19 review of 1,608 logged episodes, notebooks/06-grpo/review-2026-11-19, artifact
https://claude.ai/artifact/9pH7rC6iPfYyqTqPyrc3Zv; v1 code in review-2026-11-19/reward-v1):
  * localisation is judged on the first edit of source that already existed (detectors: first_source_edit_in_gold_file),
    so writing a repro script first no longer forfeits it;
  * the test-file costs are gone: 86% of test_file_writes were tests added to an existing test file, more common in
    passing runs, and the scorer strips and resets test files; test_files_in_patch never fired (the harness strips
    those files before the reward sees the patch);
  * failed_edits counts only errors raised by the edit itself (detectors.edit_failed);
  * extra_submits counts only a submit with no edit since the previous one; outside_calls ignores pip list / show;
  * scratch_files 0.1 -> 0.05 (most frequent cost, weakly tied to failing; the S1F prompt covers it).
The pass label's time budget is set in the rollouts (grpo31b.py --max-minutes, --token-budget), not here.

early_edit is 1 when the first successful edit of a gold file comes by call early_edit_full, falls linearly to 0
at call early_edit_zero, and is 0 with no gold edit: it targets the explore-until-the-cap failures (empty patches,
late wrong fixes) of the S1 run on Kaggle L4 (2026-11-18).

efficiency (added 2026-11-19, weight w_eff) is group-relative: among the passing episodes of one task, the work up
to the first submit_patch (agent turns + generated tokens / efficiency_tokens_per_turn) is standardised to z and
the term is 0.5 - sigmoid(z), so in [-0.5, 0.5]. Failures get 0, so giving up early earns nothing; a task with
fewer than two passes gets 0 throughout. The worst pass (1 - 0.3 - 0.05 = 0.65) still beats the best fail (0.6).
Thinking is short in the 31B S1 rollouts (~140 tokens a turn) and turns dominate wall time, hence the turn count.
"""
from __future__ import annotations

import math

from detectors import detect

WEIGHTS = {
    "coverage": 0.3,
    "localisation": 0.2,
    "early_edit": 0.1,
    "early_edit_full": 12,
    "early_edit_zero": 30,
    "cost_cap": 0.3,
    "efficiency": 0.1,
    "efficiency_tokens_per_turn": 250,  # median generated tokens per agent turn, 31B S1 step 0 (2026-11-19)
}

# cost per detector unit; "flag" costs are charged once if the detector is non-zero
COSTS = {
    "broad_test_runs": (0.05, "each"),
    "pip_installs": (0.1, "flag"),
    "outside_calls": (0.05, "each"),
    "oversized": (0.1, "flag"),
    "empty_patch": (0.2, "flag"),
    "failed_edits": (0.02, "each"),
    "scratch_files": (0.05, "flag"),
    "extra_submits": (0.05, "flag"),
    "no_check_after_edit": (0.05, "flag"),
}


def cost_terms(d: dict) -> dict:
    d = dict(d, extra_submits=d.get("redundant_submits") or 0,
             no_check_after_edit=bool(d.get("edits")) and not d.get("checked_after_edit"))
    out = {}
    for k, (w, how) in COSTS.items():
        v = d.get(k) or 0
        if v:
            out[k] = w * (v if how == "each" else 1)
    return out


def early_edit(d: dict, weights: dict = WEIGHTS) -> float:
    """Unweighted early-edit term in [0, 1] from the first successful gold-file edit's call number."""
    c = d.get("first_gold_edit_call")
    if not c:
        return 0.0
    full, zero = weights["early_edit_full"], weights["early_edit_zero"]
    return max(0.0, min(1.0, (zero - c) / (zero - full)))


def efficiency_terms(work: list, passed: list) -> list:
    """Unweighted efficiency terms for the G episodes of one task, from each episode's work (None if unknown) and
    pass value (1.0, 0.0, or None when errored). Errored episodes get None, failures 0, and passes
    0.5 - sigmoid(z) with z standardised over the passes with known work (0 if fewer than two or no spread)."""
    out = [None if p is None else 0.0 for p in passed]
    idx = [i for i, (w, p) in enumerate(zip(work, passed)) if p and w is not None]
    if len(idx) < 2:
        return out
    mu = sum(work[i] for i in idx) / len(idx)
    sd = (sum((work[i] - mu) ** 2 for i in idx) / len(idx)) ** 0.5
    if sd < 1e-9:
        return out
    for i in idx:
        out[i] = 0.5 - 1.0 / (1.0 + math.exp(-(work[i] - mu) / sd))
    return out


def score(d: dict, weights: dict = WEIGHTS) -> dict:
    """Detector dict -> reward breakdown."""
    passed = 1.0 if d.get("resolved") else 0.0
    harmed = bool(d.get("broke_build") or d.get("regressions"))
    cov = 0.0 if harmed else weights["coverage"] * d.get("coverage", 0.0)
    loc = 0.0 if harmed else weights["localisation"] * (1.0 if d.get("first_source_edit_in_gold_file") else 0.0)
    early = 0.0 if harmed else weights["early_edit"] * early_edit(d, weights)
    costs = cost_terms(d)
    cost = min(weights["cost_cap"], sum(costs.values()))
    return {"reward": passed + cov + loc + early - cost, "pass": passed, "coverage": cov, "localisation": loc,
            "early_edit": early, "cost": cost, "costs": costs, "harmed": harmed}


def reward(session: dict, task: dict, weights: dict = WEIGHTS) -> float:
    return score(detect(session, task), weights)["reward"]
