"""Evaluation helpers for the GRPO pilot notebook: summarise a rollout dir, the decoded-batch check before training,
the held-out run with the final adapter, and the pre/post comparison."""
from __future__ import annotations

import gzip
import json
import math
import random
from pathlib import Path

import pandas as pd

from episodes import REWARD_FIELDS, agent_turns, episode_rewards, rows_for_episode, total_reward
from grpo_pilot import PilotConfig, run_episodes, step_bundle


def summarise(rollout_dir: Path, tasks: dict) -> dict:
    """Per-episode rows (resolved, reward fields, costs, calls, seconds) and a one-line table."""
    rows = []
    for line in (Path(rollout_dir) / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        ep = Path(rollout_dir) / f"s{r['seed']}" / r["instance_id"]
        rw = episode_rewards(ep, r, tasks[r["instance_id"]])
        tok = []
        if (ep / "llm_calls.jsonl.gz").exists():
            with gzip.open(ep / "llm_calls.jsonl.gz", "rt") as f:
                tok = [len(json.loads(l).get("token_ids") or []) for l in f]
        rows.append({"task": r["instance_id"], "seed": r["seed"], "resolved": r.get("resolved"),
                     "error": (r.get("error") or "")[:60], "calls": r.get("tool_calls"), "seconds": r.get("seconds"),
                     "tokens_per_call": sum(tok) / max(1, len(tok)),
                     **{k: rw[k] for k in REWARD_FIELDS},
                     "first_gold_edit_call": (rw["detected"] or {}).get("first_gold_edit_call"),
                     **{f"has_{c}": c in rw["costs"] or c in rw.get("watched", {})  # watched: logged, not charged
                        for c in ("failed_edits", "scratch_files", "no_check_after_edit", "test_file_writes", "empty_patch",
                                  "extra_submits")}})
    df = pd.DataFrame(rows)
    ok = df[df.resolved.notna()]
    table = pd.Series({
        "episodes": len(df), "errored": int(df.resolved.isna().sum()), "solved": int(ok.resolved.sum()),
        "solve_rate": ok.resolved.mean(), "cap_hits": int(df.error.str.contains("budget|timeout").sum()),
        "seconds_mean": ok.seconds.mean(), "seconds_per_call": (ok.seconds / ok.calls.clip(lower=1)).mean(),
        "tokens_per_call": ok.tokens_per_call.mean(),
        "first_gold_edit_call_median": ok.first_gold_edit_call.median(),
        "reward_mean": ok.apply(total_reward, axis=1).mean(),
        **{c: ok[c].mean() for c in ok.columns if c.startswith("has_")}})
    return {"episodes": df, "table": table}


def compare(pre: dict, post: dict) -> pd.DataFrame:
    """Pre/post table with deltas, plus paired wins and losses on (task, seed)."""
    t = pd.DataFrame({"pre": pre["table"], "post": post["table"]})
    t["delta"] = t.post - t.pre
    a = pre["episodes"].set_index(["task", "seed"]).resolved
    b = post["episodes"].set_index(["task", "seed"]).resolved
    j = pd.concat([a, b], axis=1, keys=["pre", "post"]).dropna()
    t.loc["paired_wins", "delta"] = int(((j.post == True) & (j.pre == False)).sum())  # noqa: E712
    t.loc["paired_losses", "delta"] = int(((j.post == False) & (j.pre == True)).sum())  # noqa: E712
    return t


def run_eval(cfg: PilotConfig, task_ids: list[str], seeds: list[int], name: str) -> Path:
    """Held-out run at the current adapter with the bundle's own sampling (no temperature override)."""
    out = cfg.run / "eval" / name
    saved = (cfg.temperature, cfg.top_p)
    cfg.temperature, cfg.top_p = None, None
    try:
        run_episodes(cfg, task_ids, seeds, out, step_bundle(cfg, cfg.adapter))
    finally:
        cfg.temperature, cfg.top_p = saved
    return out


def check_batch(trainer, cfg: PilotConfig, task_ids: list[str], episodes: int = 2) -> pd.DataFrame:
    """Gate before training. One small rollout at the current adapter, then per sampled turn:
    - the logged reply ids decode to the reply text vLLM returned (tool call included),
    - the prompt ids are exactly what the sampler saw (re-encoding the decoded prompt gives the same ids),
    - trainer vs sampler log-prob gap on the reply tokens (TRL masks a sequence whose ratio is above 3)."""
    import torch
    with torch.no_grad():
        return _check_batch(torch, trainer, cfg, task_ids, episodes)


def _check_batch(torch, trainer, cfg, task_ids, episodes):
    tok, model = trainer.processing_class, trainer.model
    out = cfg.run / "check"
    seeds = list(range(1, episodes + 1))
    results = run_episodes(cfg, task_ids, seeds, out, step_bundle(cfg, cfg.adapter))
    rng, rows = random.Random(0), []
    for r in results:
        ep = out / f"s{r['seed']}" / r["instance_id"]
        for t in rows_for_episode(ep, r, cfg.tasks[r["instance_id"]], 2, rng)[0]:
            p, c = torch.tensor([t["prompt_ids"]]), torch.tensor([t["completion_ids"]])
            ids = torch.cat([p, c], 1).to(model.device)
            logits = model(input_ids=ids, logits_to_keep=c.shape[1] + 1).logits[0, :-1].float()
            lp = torch.log_softmax(logits, -1).gather(1, c[0].to(model.device)[:, None])[:, 0].cpu()
            diff = lp - torch.tensor(t["logprobs"])
            text = tok.decode(t["completion_ids"])
            rows.append({"task": t["task_id"], "seed": t["seed"], "call": t["call"], "prompt_tokens": p.shape[1],
                         "reply_tokens": c.shape[1], "reply_has_tool_call": "<|tool_call>" in text,
                         "prompt_roundtrip_exact": tok(tok.decode(t["prompt_ids"]), add_special_tokens=False).input_ids == t["prompt_ids"],
                         "mean_abs_logp_gap": diff.abs().mean().item(), "seq_ratio": math.exp(diff.sum().item()),
                         "masked_by_is": not (math.exp(diff.sum().item()) <= 3.0)})
    return pd.DataFrame(rows)
