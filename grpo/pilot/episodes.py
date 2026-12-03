"""Turn one logged episode (a rollout_pilot.py session dir) into training turns and reward fields.

An episode is s<seed>/<task>/ under a rollout dir: llm_calls.jsonl.gz (every model call with the exact prompt and
reply token ids and, for agent turns, the sampled tokens' log-probs), traces/trace_<task>.json (ATIF), patch.diff,
test_output.txt, plus the row in results.jsonl (resolved, error).

Earlier thoughts are dropped from the history, so an episode is not one token sequence: each agent turn is trained
as its own row (its logged prompt ids + its reply ids). Compaction summary calls carry no tools and are not trained on.

Terminal boundary (21 Nov, rewards/REWARD-REVIEW-RESPONSE.md): the harness grades the LAST submit_patch, so the
episode ends at its *effective submit*, the first submit after the last edit that a submit captured. The token budget
is counted to that turn and no later turn is trained. A resubmission with no edit in between does not move it.
"""
from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rewards"))
from detectors import command_kind, detect, load_trace_calls  # noqa: E402
from reward import (COSTS, REWARD_VERSION, WEIGHTS, WEIGHTS_V3, WEIGHTS_V3S, cost_terms, early_edit,  # noqa: E402
                    efficiency_terms, progress, speed, watched_terms)

REWARD_FIELDS = ("r_pass", "r_coverage", "r_localisation", "r_early", "r_cost", "r_eff", "r_progress", "r_empty",
                 "r_speed")
ACTION_KINDS = ("edit", "check", "test", "submit")   # turns that act; the rest read
THOUGHT_END = 101            # <channel|>: closes the thinking channel in a reply (its opener is usually in the prompt)
THOUGHT_CHARS_PER_TOKEN = 3.55   # median over 1126b replies; only for a turn logged without token ids


def thinking_tokens(reply_ids: list | None, n: int, thought_chars: int) -> int:
    """Reply tokens spent in the thinking channel: everything up to and including the first <channel|>. A reply with
    thinking and no closer was cut off inside the channel and is all thinking. Estimated from the thought's length
    when the ids were not logged."""
    if not reply_ids:
        return min(n, round(thought_chars / THOUGHT_CHARS_PER_TOKEN))
    if THOUGHT_END in reply_ids:
        return reply_ids.index(THOUGHT_END) + 1
    return len(reply_ids) if thought_chars else 0
INFRA_ERRORS = ("Evaluation error",)                 # grading broke on our side (a full disk, 20 Nov): no verdict


def _tool_names(reply: dict) -> list:
    return [(t.get("function") or {}).get("name") for t in (reply.get("tool_calls") or [])]


def turn_kind(reply: dict) -> str:
    """"submit", "edit", "test", "check" or "read" from the turn's tool call; "text" for a reply without one."""
    calls = reply.get("tool_calls") or []
    if not calls:
        return "text"
    if "submit_patch" in _tool_names(reply):
        return "submit"
    cmd = []
    for c in calls:
        a = (c.get("function") or {}).get("arguments")
        if isinstance(a, str):
            try:
                a = json.loads(a)
            except ValueError:
                a = {}
        x = a.get("command", "") if isinstance(a, dict) else ""
        cmd.append(" ".join(map(str, x)) if isinstance(x, list) else str(x or ""))
    return command_kind("\n".join(cmd))


def load_tasks(tasks_jsonl: str | Path) -> dict:
    out = {}
    for line in open(tasks_jsonl):
        r = json.loads(line)
        f2p = r.get("FAIL_TO_PASS") or []
        r["FAIL_TO_PASS"] = json.loads(f2p) if isinstance(f2p, str) else f2p
        out[r["instance_id"]] = r
    return out


def effective_submit(kinds: list[str]) -> int | None:
    """Index of the submit turn whose patch is graded: the first submit after the last edit that precedes the last
    submit. None when the episode never submits. Edits after the last submit are never graded and do not count."""
    subs = [i for i, k in enumerate(kinds) if k == "submit"]
    if not subs:
        return None
    edits = [i for i, k in enumerate(kinds[:subs[-1]]) if k == "edit"]
    return next(i for i in subs if not edits or i > edits[-1])


def _scan(ep_dir: Path, with_ids: bool = False) -> list[dict]:
    """Every agent turn in order: call (line in the log), idx (agent-turn number), kind, n (reply tokens), usable
    (trainable: exact ids logged, one log-prob per reply token, not cut off by the length limit) and after_boundary."""
    turns = []
    with gzip.open(ep_dir / "llm_calls.jsonl.gz", "rt") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if not r.get("tools_sha"):
                continue  # compaction summary call
            reply = r.get("reply") or {}
            p, c, lp = r.get("prompt_token_ids"), r.get("token_ids"), r.get("logprobs")
            usable = bool(p and c and lp and len(lp) == len(c) and r.get("finish_reason") != "length")
            kind = turn_kind(reply)
            t = {"call": i, "idx": len(turns), "kind": kind, "submit": kind == "submit", "n": len(c or []),
                 "usable": usable, "thought": len(reply.get("reasoning_content") or "")}
            t["think_n"] = thinking_tokens(c, t["n"], t["thought"])
            if with_ids and usable:
                t.update(prompt_ids=p, completion_ids=c, logprobs=lp)
            turns.append(t)
    b = effective_submit([t["kind"] for t in turns])
    for t in turns:
        t["after_boundary"] = b is not None and t["idx"] > b
    return turns


def agent_turns(ep_dir: Path) -> list[dict]:
    """Agent turns that can be trained on: tools offered, exact ids logged, one log-prob per reply token, not cut
    off by the length limit. Turns after the effective submit are included and marked `after_boundary`."""
    return [t for t in _scan(ep_dir, with_ids=True) if t["usable"]]


def episode_effort(ep_dir: Path) -> dict | None:
    """Work up to and including the effective submit (the whole episode without one): agent turns, generated
    tokens (and their split into thinking and action tokens, see thinking_tokens), and `work` = turns + tokens /
    efficiency_tokens_per_turn. Also per-turn means over the whole episode,
    to watch that thinking does not collapse. Every agent turn counts, including ones cut off at the length limit.
    None without a call log or agent turns."""
    if not (ep_dir / "llm_calls.jsonl.gz").exists():
        return None
    turns = _scan(ep_dir)
    if not turns:
        return None
    upto = [t for t in turns if not t["after_boundary"]]
    first = next((t["idx"] for t in turns if t["submit"]), None)
    n_turns, tokens = len(upto), sum(t["n"] for t in upto)
    think = sum(t["think_n"] for t in upto)
    return {"turns_to_submit": n_turns, "tokens_to_submit": tokens,
            "think_tokens_to_submit": think, "action_tokens_to_submit": tokens - think,
            "work": n_turns + tokens / WEIGHTS["efficiency_tokens_per_turn"],
            "gen_tokens_per_turn": sum(t["n"] for t in turns) / len(turns),
            "thought_chars_per_turn": sum(t["thought"] for t in turns) / len(turns),
            "tokens_to_first_submit": tokens if first is None else sum(t["n"] for t in turns[:first + 1]),
            "submit_turns": sum(t["submit"] for t in turns),
            "late_fix": first is not None and len(upto) - 1 != first}   # the graded submit is not the first one


def turn_pool(turns: list[dict], rng: random.Random | None = None) -> list[dict]:
    """Turns eligible as training rows: everything up to and including the effective submit. Later turns are
    post-terminal (resubmissions and whatever the agent did after its graded patch): the episode's reward says
    nothing about them, and a resubmit inside a passing episode would be reinforced. (`rng` is unused; until 21 Nov
    one random later turn was kept in the pool.)"""
    return [t for t in turns if not t.get("after_boundary")]


def pick_turns(pool: list[dict], k: int, rng: random.Random, sampler: str = "stratified") -> list[dict]:
    """K training turns from the pool. "uniform": K without replacement. "stratified": the first is an edit turn if
    the episode has one, else another action turn (check, test, submit), else any turn; the rest are uniform from the
    remaining turns. In run 1120b uniform K=2 trained an edit turn in 16% of episodes; stratified does in 90%. The
    rows are not re-weighted, so the edit decision deliberately gets about as much weight as all the reading turns
    together (user decision, 21 Nov). A pool smaller than K is sampled with replacement."""
    if len(pool) < k:
        return [rng.choice(pool) for _ in range(k)]
    if sampler == "uniform":
        return rng.sample(pool, k)
    if sampler != "stratified":
        raise ValueError(f"unknown sampler {sampler!r}")
    lead = ([t for t in pool if t.get("kind") == "edit"] or [t for t in pool if t.get("kind") in ACTION_KINDS] or pool)
    first = rng.choice(lead)
    return [first] + rng.sample([t for t in pool if t is not first], k - 1)


def infra_failure(result: dict) -> bool:
    """No usable verdict: the episode errored, or grading failed on the infrastructure."""
    return result.get("resolved") is None or str(result.get("error") or "").startswith(INFRA_ERRORS)


def episode_rewards(ep_dir: Path, result: dict, task: dict, token_budget: int | None = None) -> dict:
    """Unweighted reward fields for the reward functions; None everywhere when the episode has no verdict. r_eff is
    a placeholder 0 here: it depends on the task's other episodes and is filled in by apply_efficiency.

    token_budget makes the pass label's time limit independent of rollout server load: a pass counts only if the
    agent's generated tokens up to its effective submit (the whole episode without one) fit the budget. Rollouts on
    one busy GPU generate ~18 tokens per session second against ~29 on the scorer's L4x4 (tool time included in
    both), so the same 8 wall-clock minutes allowed ~8,900 tokens in training and ~14,000 on the scorer (reward
    review, 19 Nov). Run rollouts with a generous wall-clock cap and set the budget to scorer tokens/s x the bundle's
    minutes x 60. An over-budget pass keeps its other fields, like any fail.

    v3 fields: r_progress (verified fail-to-pass progress of a non-pass, reward.progress) and r_empty (-1 for an
    empty patch). The v2 fields are still filled, for the logs and for --reward v2. v3s adds r_speed (reward.speed:
    the unused share of token_budget at the effective submit, passes only), filled for every reward version."""
    if infra_failure(result):
        return {**dict.fromkeys(REWARD_FIELDS), "costs": {}, "watched": {}, "detected": None, "effort": None,
                "over_budget": False}
    t = task["instance_id"]
    trace = ep_dir / "traces" / f"trace_{t}.json"
    sess = {"calls": load_trace_calls(trace) if trace.exists() else [],
            "patch": (ep_dir / "patch.diff").read_text(errors="replace") if (ep_dir / "patch.diff").exists() else "",
            "resolved": result.get("resolved"),
            "test_output": (ep_dir / "test_output.txt").read_text(errors="replace") if (ep_dir / "test_output.txt").exists() else "",
            "junit_xml": (ep_dir / "junit.xml").read_text(errors="replace") if (ep_dir / "junit.xml").exists() else ""}
    d = detect(sess, task)
    harmed = bool(d.get("broke_build") or d.get("regressions"))
    costs = cost_terms(d)
    effort = episode_effort(ep_dir)
    action_budget = WEIGHTS_V3S.get("speed_action_budget")   # the speed term on action tokens, thinking is free
    over = bool(token_budget and effort and effort["tokens_to_submit"] > token_budget)
    r_pass = 1.0 if d.get("resolved") and not over else 0.0
    return {"r_pass": r_pass,
            "r_coverage": 0.0 if harmed else float(d.get("coverage") or 0.0),
            "r_localisation": 0.0 if harmed else (1.0 if d.get("first_source_edit_in_gold_file") else 0.0),
            "r_early": 0.0 if harmed else early_edit(d),
            "r_cost": -min(WEIGHTS["cost_cap"], sum(costs.values())),
            "r_eff": 0.0,
            "r_progress": progress(d, r_pass),
            "r_empty": -1.0 if d.get("empty_patch") else 0.0,
            "r_speed": speed((effort or {}).get("action_tokens_to_submit" if action_budget else "tokens_to_submit"),
                             r_pass, action_budget if action_budget and token_budget else token_budget),
            "costs": costs, "watched": watched_terms(d), "detected": d, "effort": effort, "over_budget": over}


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


def flatten_all_fail(task_rows: list[list[dict]], rws: list[dict], ress: list[dict]) -> bool:
    """Flatten an all-fail group (user decision 26 Nov): when no episode of the task passed the hidden tests (within
    the token budget or over it), every scorable row gets 0 in every reward field, so the group's rewards are equal
    and its advantages 0. Fails then differ only where a pass anchors them. In 1125a and 1126a the fails that earned
    progress in such groups were the shorter ones (6,279 against 7,908 tokens). rws (the episode log) keeps the real
    fields and gets flattened=True. Call after apply_efficiency. Returns whether the group was flattened."""
    if any(res.get("resolved") for res in ress) or not any(rw["r_pass"] is not None for rw in rws):
        return False
    for er, rw in zip(task_rows, rws):
        rw["flattened"] = True
        for r in er:
            if r["r_pass"] is not None:
                r.update(dict.fromkeys(REWARD_FIELDS, 0.0))
    return True


def capped_under_budget(result: dict, rw: dict, token_budget: int | None) -> bool:
    """Rule 1 (run 1122b, user decision 23 Nov): the harness stopped the episode on its wall clock, but the agent's
    generated tokens stayed within the token budget, so the rollout server's speed cut it off rather than the agent
    (rollouts decode ~18 tokens/s against ~29 on the scorer). Such an episode carries no verdict. Over the budget,
    without a budget, or without a token count, it stays a fail (Nebius: keep the agent's own slowness).

    The turn limit is no longer covered (user decision 25 Nov, external audit): the scorer has the same 48-turn limit,
    so running into it is the agent's failure. In run 1123a all 128 turn-capped episodes masked by the old rule were
    unresolved and had repeated submits (median 26). They now get the grader's verdict like any other episode."""
    err = str(result.get("error") or "")
    effort = rw.get("effort")
    return bool(token_budget and effort and rw.get("r_pass") is not None
                and "session timeout" in err
                and effort["tokens_to_submit"] <= token_budget)


def rows_for_episode(ep_dir: Path, result: dict, task: dict, k: int, rng: random.Random,
                     token_budget: int | None = None, sampler: str = "stratified",
                     mask_capped: bool = False) -> tuple[list[dict], dict]:
    """K training rows for one episode, each carrying the episode's reward fields. An episode with no usable turn,
    or one without a verdict, still yields K rows (copies of whatever turn exists) whose rewards are None, so TRL
    leaves them out of the group baseline and gives them advantage 0."""
    rw = episode_rewards(ep_dir, result, task, token_budget)
    if mask_capped and capped_under_budget(result, rw, token_budget):   # DeepSWE-style compact filtering, Rule 1
        rw = dict(rw, **dict.fromkeys(REWARD_FIELDS), masked_capped=True)
    turns = turn_pool(agent_turns(ep_dir)) if (ep_dir / "llm_calls.jsonl.gz").exists() else []
    if not turns:
        return [], rw
    picked = pick_turns(turns, k, rng, sampler)
    if len(turns) < k:
        rw = dict(rw, **dict.fromkeys(REWARD_FIELDS))
    fields = {key: rw[key] for key in REWARD_FIELDS}
    return [dict(t, **fields, task_id=task["instance_id"], seed=result["seed"]) for t in picked], rw


def total_reward(rw: dict, version: str | None = None) -> float:
    """Weighted episode reward, as GRPOTrainer sums the reward functions. v3 (the default, reward.REWARD_VERSION):
    pass + 0.3 progress - 0.2 empty patch; logs from before v3 have neither field and count as 0 there. v3s: v3 +
    0.15 speed. v2: pass + shaping - costs (cost weight 1) + efficiency."""
    num = lambda x: 0.0 if x is None or x != x else x  # missing, None or NaN
    version = version or REWARD_VERSION
    if version in ("v3", "v3s"):
        r = (rw["r_pass"] + WEIGHTS_V3["progress"] * num(rw.get("r_progress"))
             + WEIGHTS_V3["empty_patch"] * num(rw.get("r_empty")))
        return r + WEIGHTS_V3S["speed"] * num(rw.get("r_speed")) if version == "v3s" else r
    if version != "v2":
        raise ValueError(f"unknown reward version {version!r}")
    return (rw["r_pass"] + WEIGHTS["coverage"] * rw["r_coverage"] + WEIGHTS["localisation"] * rw["r_localisation"]
            + WEIGHTS["early_edit"] * rw["r_early"] + rw["r_cost"] + WEIGHTS["efficiency"] * num(rw.get("r_eff")))


__all__ = ["load_tasks", "agent_turns", "turn_pool", "pick_turns", "effective_submit", "turn_kind", "episode_effort",
           "episode_rewards", "apply_efficiency", "flatten_all_fail", "capped_under_budget", "thinking_tokens", "rows_for_episode", "total_reward", "infra_failure", "REWARD_FIELDS",
           "COSTS"]
