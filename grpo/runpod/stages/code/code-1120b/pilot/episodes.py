"""Turn one logged episode (a rollout_pilot.py session dir) into training turns and reward fields.

An episode is s<seed>/<task>/ under a rollout dir: llm_calls.jsonl.gz (every model call with the exact prompt and
reply token ids and, for agent turns, the sampled tokens' log-probs), traces/trace_<task>.json (ATIF), patch.diff,
test_output.txt, plus the row in results.jsonl (resolved, error).

Earlier thoughts are dropped from the history, so an episode is not one token sequence: each agent turn is trained
as its own row (its logged prompt ids + its reply ids). Compaction summary calls carry no tools and are not trained on.
"""
from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rewards"))
from detectors import detect, load_trace_calls  # noqa: E402
from reward import COSTS, WEIGHTS, cost_terms, early_edit, efficiency_terms  # noqa: E402

REWARD_FIELDS = ("r_pass", "r_coverage", "r_localisation", "r_early", "r_cost", "r_eff")


def _tool_names(reply: dict) -> list:
    return [(t.get("function") or {}).get("name") for t in (reply.get("tool_calls") or [])]


def load_tasks(tasks_jsonl: str | Path) -> dict:
    out = {}
    for line in open(tasks_jsonl):
        r = json.loads(line)
        f2p = r.get("FAIL_TO_PASS") or []
        r["FAIL_TO_PASS"] = json.loads(f2p) if isinstance(f2p, str) else f2p
        out[r["instance_id"]] = r
    return out


def agent_turns(ep_dir: Path) -> list[dict]:
    """Agent turns that can be trained on: tools offered, exact ids logged, one log-prob per reply token, not cut
    off by the length limit."""
    turns = []
    with gzip.open(ep_dir / "llm_calls.jsonl.gz", "rt") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if not r.get("tools_sha"):
                continue  # compaction summary call
            p, c, lp = r.get("prompt_token_ids"), r.get("token_ids"), r.get("logprobs")
            if not p or not c or not lp or len(lp) != len(c) or r.get("finish_reason") == "length":
                continue
            turns.append({"call": i, "prompt_ids": p, "completion_ids": c, "logprobs": lp,
                          "submit": "submit_patch" in _tool_names(r.get("reply") or {})})
    return turns


def episode_effort(ep_dir: Path) -> dict | None:
    """Work up to and including the first submit_patch (the whole episode without one): agent turns, generated
    tokens, and `work` = turns + tokens / efficiency_tokens_per_turn. Also per-turn means over the whole episode,
    to watch that thinking does not collapse. Every agent turn counts, including ones cut off at the length limit.
    None without a call log or agent turns."""
    f = ep_dir / "llm_calls.jsonl.gz"
    if not f.exists():
        return None
    turns = tokens = n_all = tokens_all = thought = 0
    submitted = False
    with gzip.open(f, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if not r.get("tools_sha"):
                continue  # compaction summary call
            reply = r.get("reply") or {}
            n = len(r.get("token_ids") or [])
            n_all, tokens_all, thought = n_all + 1, tokens_all + n, thought + len(reply.get("reasoning_content") or "")
            if not submitted:
                turns, tokens = turns + 1, tokens + n
                submitted = "submit_patch" in _tool_names(reply)
    if not n_all:
        return None
    return {"turns_to_submit": turns, "tokens_to_submit": tokens,
            "work": turns + tokens / WEIGHTS["efficiency_tokens_per_turn"],
            "gen_tokens_per_turn": tokens_all / n_all, "thought_chars_per_turn": thought / n_all}


def turn_pool(turns: list[dict], rng: random.Random) -> list[dict]:
    """Turns eligible as training rows: everything up to and including the first submit_patch, plus one random turn
    after it. submit_patch does not end the session, so a model that keeps resubmitting fills the rest of the episode
    with near-identical turns (35-54 of 72 in the S1 Kaggle run); sampling uniformly would mostly train those."""
    first = next((j for j, t in enumerate(turns) if t["submit"]), None)
    if first is None or first == len(turns) - 1:
        return turns
    return turns[:first + 1] + [rng.choice(turns[first + 1:])]


def episode_rewards(ep_dir: Path, result: dict, task: dict, token_budget: int | None = None) -> dict:
    """Unweighted reward fields for the reward functions; None everywhere when the episode errored. r_eff is a
    placeholder 0 here: it depends on the task's other episodes and is filled in by apply_efficiency.

    token_budget makes the pass label's time limit independent of rollout server load: a pass counts only if the
    agent's generated tokens up to its first submit_patch (the whole episode without one) fit the budget. Rollouts on
    one busy GPU decode ~18 tokens/s per session against ~29 on the scorer's L4x4, so the same 8 wall-clock minutes
    allowed ~8,900 tokens in training and ~14,000 on the scorer (reward review, 19 Nov). Run rollouts with a generous
    wall-clock cap and set the budget to scorer tokens/s x the bundle's minutes x 60. An over-budget pass keeps its
    shaping and costs, like any fail."""
    if result.get("resolved") is None:
        return {**dict.fromkeys(REWARD_FIELDS), "costs": {}, "detected": None, "effort": None, "over_budget": False}
    t = task["instance_id"]
    trace = ep_dir / "traces" / f"trace_{t}.json"
    sess = {"calls": load_trace_calls(trace) if trace.exists() else [],
            "patch": (ep_dir / "patch.diff").read_text(errors="replace") if (ep_dir / "patch.diff").exists() else "",
            "resolved": result.get("resolved"),
            "test_output": (ep_dir / "test_output.txt").read_text(errors="replace") if (ep_dir / "test_output.txt").exists() else ""}
    d = detect(sess, task)
    harmed = bool(d.get("broke_build") or d.get("regressions"))
    costs = cost_terms(d)
    effort = episode_effort(ep_dir)
    over = bool(token_budget and effort and effort["tokens_to_submit"] > token_budget)
    return {"r_pass": 1.0 if d.get("resolved") and not over else 0.0,
            "r_coverage": 0.0 if harmed else float(d.get("coverage") or 0.0),
            "r_localisation": 0.0 if harmed else (1.0 if d.get("first_source_edit_in_gold_file") else 0.0),
            "r_early": 0.0 if harmed else early_edit(d),
            "r_cost": -min(WEIGHTS["cost_cap"], sum(costs.values())),
            "r_eff": 0.0,
            "costs": costs, "detected": d, "effort": effort, "over_budget": over}


def apply_efficiency(task_rows: list[list[dict]], rws: list[dict], enabled: bool = True) -> None:
    """Fill r_eff in place for one task's episodes: rws[i] (from rows_for_episode) and the scorable rows of
    task_rows[i]. Disabled, every scorable episode gets 0."""
    if enabled:
        effs = efficiency_terms([(rw.get("effort") or {}).get("work") for rw in rws], [rw["r_pass"] for rw in rws])
    else:
        effs = [None if rw["r_pass"] is None else 0.0 for rw in rws]
    for er, rw, e in zip(task_rows, rws, effs):
        rw["r_eff"] = e
        for r in er:
            if r["r_pass"] is not None:
                r["r_eff"] = e


def rows_for_episode(ep_dir: Path, result: dict, task: dict, k: int, rng: random.Random,
                     token_budget: int | None = None) -> tuple[list[dict], dict]:
    """K training rows for one episode, each carrying the episode's reward fields. An episode with no usable turn,
    or an errored one, still yields K rows (copies of whatever turn exists) whose rewards are None, so TRL leaves
    them out of the group baseline and gives them advantage 0."""
    rw = episode_rewards(ep_dir, result, task, token_budget)
    turns = turn_pool(agent_turns(ep_dir), rng) if (ep_dir / "llm_calls.jsonl.gz").exists() else []
    if not turns:
        return [], rw
    picked = rng.sample(turns, k) if len(turns) >= k else [rng.choice(turns) for _ in range(k)]
    if len(turns) < k:
        rw = dict(rw, **dict.fromkeys(REWARD_FIELDS))
    fields = {key: rw[key] for key in REWARD_FIELDS}
    return [dict(t, **fields, task_id=task["instance_id"], seed=result["seed"]) for t in picked], rw


def total_reward(rw: dict) -> float:
    """Weighted episode reward, as GRPOTrainer sums the reward functions (cost weight 1). Logs from before the
    efficiency term have no r_eff; it counts as 0."""
    eff = rw.get("r_eff")
    eff = 0.0 if eff is None or eff != eff else eff  # missing, None or NaN
    return (rw["r_pass"] + WEIGHTS["coverage"] * rw["r_coverage"] + WEIGHTS["localisation"] * rw["r_localisation"]
            + WEIGHTS["early_edit"] * rw["r_early"] + rw["r_cost"] + WEIGHTS["efficiency"] * eff)


__all__ = ["load_tasks", "agent_turns", "turn_pool", "episode_effort", "episode_rewards", "apply_efficiency",
           "rows_for_episode", "total_reward", "REWARD_FIELDS", "COSTS"]
