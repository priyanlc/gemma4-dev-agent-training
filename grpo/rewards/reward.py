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

Reward v2.1 (2026-11-21 review of run 1120b's 766 episodes and the 1,512-episode S1-9min screen,
notebooks/06-grpo/review-2026-11-21): broad_test_runs and extra_submits are no longer charged. Both were more common
in passing than in failing episodes (extra_submits 37% of passes vs 26% of fails in training; broad_test_runs 17% vs
10% in the screen). They are still detected and logged (WATCHED, pilot/share_*).

early_edit is 1 when the first successful edit of a gold file comes by call early_edit_full, falls linearly to 0
at call early_edit_zero, and is 0 with no gold edit: it targets the explore-until-the-cap failures (empty patches,
late wrong fixes) of the S1 run on Kaggle L4 (2026-11-18).

efficiency (added 2026-11-19, weight w_eff) is group-relative: among the passing episodes of one task, the work up
to the first submit_patch (agent turns + generated tokens / efficiency_tokens_per_turn) is standardised to z and
the term is 0.5 - sigmoid(z), so in [-0.5, 0.5]. Failures get 0, so giving up early earns nothing; a task with
fewer than two passes gets 0 throughout. The worst pass (1 - 0.3 - 0.05 = 0.65) still beats the best fail (0.6).
Thinking is short in the 31B S1 rollouts (~140 tokens a turn) and turns dominate wall time, hence the turn count.

Reward v3 (2026-11-21, after an external review and an audit of 2,280 episodes, rewards/REWARD-REVIEW-RESPONSE.md)
is the default for new runs:

    R = pass + (1 - pass) * w_progress * progress - w_empty * empty_patch

progress is the share of the task's fail-to-pass tests that pass, read from the hidden-test output; it is 0 when the
tests could not be read, the build broke or another test regressed. Gold-patch proximity (coverage, localisation,
early_edit) and the habit costs are still detected and logged but no longer rewarded: among failures they did not
track test progress, failures on never-solved tasks collected more of them than failures on solvable ones, and no
habit moved in 24 steps. `score` below is v2.1 and stays for reproducing earlier runs (grpo31b.py --reward v2).

Reward v3s (2026-11-22, run 1122a, user decision) is v3 plus a speed bonus for passes:

    R = v3 + w_speed * pass * (1 - tokens_to_submit / token_budget)

tokens_to_submit is what the token budget already counts (generated tokens to the effective submit), so a pass is
always within the budget and the bonus lies in [0, w_speed]; 0.15 keeps the slowest pass (1.0) above the best fail
(0.3). It is absolute, not group-relative like `efficiency_terms`: two passes 100 tokens apart get bonuses 0.001 apart,
where a z-score would push them a full standard deviation apart. In 1121a steps 0-6, passes were not longer per turn
than finished fails (-14 +- 92 tokens/turn), but tokens to submit varied about 2x within all-pass groups, which v3
scores identically; the scorer's 8-minute L4 limit rewards the shorter fix.

Capped speed bonus (2026-11-25, user decision after run 1123a and the external audit): with `speed_knee` set
(grpo31b.py --speed-knee 10000) a pass at or under the knee gets the full bonus and the bonus falls linearly to 0
between the knee and the token budget. A pass at 3,000 tokens then earns no more than one at 9,000, so nothing pays
for attempts shorter than the knee (1123a: median tokens to submit 10,000 -> 3,000 and solves fell from update ~24),
while long passes still lose something (thinking per turn grew 756 -> 1,353 characters over the three runs before).
Without a knee the bonus is the 1122a / 1123a form.

Floor (2026-11-25, user decision): with `speed_floor` = (zero, full) (grpo31b.py --speed-floor 4000 5000) a pass at
or under `zero` tokens gets no bonus and the bonus rises linearly to its full value at `full`. In the two runs before
attempts shortened 3% of passes were under 4,000 tokens; at the end of 1123a 72% were. The slope keeps a pull back up
between the two values; below `zero` every pass is paid alike.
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

REWARD_VERSION = "v3"   # what total_reward and the trainer use unless told otherwise
WEIGHTS_V3 = {"progress": 0.3, "empty_patch": 0.2}
# knee in tokens, None = uncapped (1122a, 1123a); floor = (zero, full) in tokens, None = no floor
# short_penalty (2026-11-26, user decision): reward taken from a pass at or under the floor's `zero` tokens, fading
# linearly to nothing at `full`; flat below `zero`, so a task whose solves are all short gives no signal and nothing
# pays for padding. In reward units (grpo31b.py --short-penalty 0.05), carried inside r_speed; 0 = off (1125a).
# speed_action_budget (2026-11-27, user decision): when set, the speed term and the short penalty count the tokens
# generated outside the thinking channel (tool calls, edits, text) up to the effective submit, with this many of them
# as the point where the bonus reaches 0; knee and floor are then in those tokens too. Thinking neither earns nor
# costs reward inside the token budget, which still counts every token (an over-budget pass stays a fail). In 5,878
# attempts of 1123a-1126b more thinking never went with passing at any turn position, and a speed term on all tokens
# shortened it by 15-30%. None = all generated tokens against the token budget (1126b and before).
WEIGHTS_V3S = {**WEIGHTS_V3, "speed": 0.15, "speed_knee": None, "speed_floor": None, "short_penalty": 0.0,
               "speed_action_budget": None}


def harmed(d: dict) -> bool:
    return bool(d.get("broke_build") or d.get("regressions"))


def progress(d: dict, passed: float) -> float:
    """Unweighted v3 progress term in [0, 1]: verified fail-to-pass progress of an episode that did not pass."""
    tp = d.get("test_progress")
    if passed or tp is None or harmed(d):
        return 0.0
    return float(tp)


def speed(tokens: int | None, passed: float, token_budget: int | None, knee: int | None = None,
          floor: tuple[int, int] | None = None) -> float:
    """Unweighted v3s speed term in [0, 1] for a pass. Without a knee: the unused share of the token budget at the
    effective submit. With a knee (argument, else WEIGHTS_V3S["speed_knee"]): 1 at or under the knee, falling linearly
    to 0 at the budget. With a floor (zero, full) (argument, else WEIGHTS_V3S["speed_floor"]): additionally 0 at or
    under `zero` tokens, rising linearly to the full value at `full`. With WEIGHTS_V3S["short_penalty"] > 0 the term
    goes below 0 under `full`: -short_penalty / WEIGHTS_V3S["speed"] at or under `zero`, so that the weighted term is
    -short_penalty there. 0 for a non-pass, without a budget, or when the tokens are unknown."""
    if not passed or not token_budget or tokens is None:
        return 0.0
    knee = WEIGHTS_V3S.get("speed_knee") if knee is None else knee
    floor = WEIGHTS_V3S.get("speed_floor") if floor is None else floor
    if knee:
        if knee >= token_budget:
            raise ValueError(f"speed knee {knee} must be below the token budget {token_budget}")
        s = max(0.0, min(1.0, (token_budget - tokens) / (token_budget - knee)))
    else:
        s = max(0.0, min(1.0, 1.0 - tokens / token_budget))
    if floor:
        zero, full = floor
        if not 0 <= zero < full <= (knee or token_budget):
            raise ValueError(f"speed floor {floor} needs 0 <= zero < full <= the knee (or the budget)")
        ramp = max(0.0, min(1.0, (tokens - zero) / (full - zero)))
        s = min(s, ramp)
        if WEIGHTS_V3S.get("short_penalty"):
            s -= WEIGHTS_V3S["short_penalty"] / WEIGHTS_V3S["speed"] * (1.0 - ramp)
    return s


def score_v3(d: dict, passed: float | None = None, weights: dict = WEIGHTS_V3) -> dict:
    """Detector dict -> v3 reward breakdown. `passed` overrides the grader's verdict (the token budget can void it)."""
    p = (1.0 if d.get("resolved") else 0.0) if passed is None else float(passed)
    prog = weights["progress"] * progress(d, p)
    empty = weights["empty_patch"] if d.get("empty_patch") else 0.0
    return {"reward": p + prog - empty, "pass": p, "progress": prog, "empty_patch": empty}


# cost per detector unit; "flag" costs are charged once if the detector is non-zero
COSTS = {
    "pip_installs": (0.1, "flag"),
    "outside_calls": (0.05, "each"),
    "oversized": (0.1, "flag"),
    "empty_patch": (0.2, "flag"),
    "failed_edits": (0.02, "each"),
    "scratch_files": (0.05, "flag"),
    "no_check_after_edit": (0.05, "flag"),
}

# detected and logged, not charged (reward v2.1)
WATCHED = ("broad_test_runs", "extra_submits")


def _derived(d: dict) -> dict:
    return dict(d, extra_submits=d.get("redundant_submits") or 0,
                no_check_after_edit=bool(d.get("edits")) and not d.get("checked_after_edit"))


def cost_terms(d: dict) -> dict:
    d = _derived(d)
    out = {}
    for k, (w, how) in COSTS.items():
        v = d.get(k) or 0
        if v:
            out[k] = w * (v if how == "each" else 1)
    return out


def watched_terms(d: dict) -> dict:
    """Counts of the uncharged behaviours that occurred, for the logs."""
    d = _derived(d)
    return {k: d[k] for k in WATCHED if d.get(k)}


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
    harm = harmed(d)
    cov = 0.0 if harm else weights["coverage"] * d.get("coverage", 0.0)
    loc = 0.0 if harm else weights["localisation"] * (1.0 if d.get("first_source_edit_in_gold_file") else 0.0)
    early = 0.0 if harm else weights["early_edit"] * early_edit(d, weights)
    costs = cost_terms(d)
    cost = min(weights["cost_cap"], sum(costs.values()))
    return {"reward": passed + cov + loc + early - cost, "pass": passed, "coverage": cov, "localisation": loc,
            "early_edit": early, "cost": cost, "costs": costs, "harmed": harm}


def reward(session: dict, task: dict, weights: dict = WEIGHTS) -> float:
    return score(detect(session, task), weights)["reward"]
