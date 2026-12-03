"""GRPO pilot glue for TRL's GRPOTrainer: the rollout function, the four reward functions, the trainer subclass and
the adapter hot-load callback.  Used by grpo_pilot_spark.ipynb; plan https://claude.ai/artifact/D1sL59VdgCfU98XfwTL3NJ

One training step = TASKS_PER_STEP tasks x G episodes.  Each dataset row is a task id; TRL's sampler repeats it
num_generations = G * K times, the rollout function runs G harness episodes per task against vLLM with the current
adapter and returns K agent turns per episode as rows, all carrying the episode's reward fields.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from episodes import REWARD_FIELDS, apply_efficiency, load_tasks, rows_for_episode, total_reward
from reward import WEIGHTS

HERE = Path(__file__).resolve().parent


@dataclass
class PilotConfig:
    work: Path                      # ~/gemma4 on the Spark (same path inside the trainer container)
    run: Path                       # grpo/runs/<run name>: adapters/, bundles/, rollouts/, episodes.jsonl
    base_bundle: Path               # bundles/shell36-S1-12b
    factory_root: Path              # data/factory/iter1
    vllm: str = "http://127.0.0.1:8000"
    vllm_runs_mount: str = "/runs"  # where grpo/runs is mounted inside the vLLM container
    episodes_per_task: int = 8      # G
    turns_per_episode: int = 2      # K
    temperature: float = 1.0
    top_p: float = 1.0              # full-vocabulary sampling, so trainer and sampler log-probs are comparable
    max_minutes: float = 30
    concurrency: int = 10
    image: str = "swebench-sandbox:arm64-st"
    seed: int = 0
    adapter: str | None = None      # current adapter name served by vLLM; None = base model
    efficiency: bool = False        # group-relative efficiency term among passes (reward.py); False = 0 for all
    token_budget: int | None = None  # a pass counts only within this many generated tokens to the first submit
                                     # (episodes.episode_rewards); None = the wall-clock cap alone decides
    tasks: dict = field(default_factory=dict)
    # Hooks for other hosts (runpod/grpo31b.py): episode_runner(cfg, task_ids, seeds, out, bundle) -> results rows
    # replaces run_episodes; before_rollouts(trainer) / after_rollouts(trainer) bracket each rollout phase.
    episode_runner: object = None
    before_rollouts: object = None
    after_rollouts: object = None

    def __post_init__(self):
        self.tasks = load_tasks(self.factory_root / "tasks.jsonl")


# ---------------------------------------------------------------- vLLM adapters

def _post(url: str, body: dict) -> str:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read().decode()


def load_adapter(cfg: PilotConfig, name: str, host_dir: Path) -> None:
    rel = host_dir.resolve().relative_to((cfg.work / "grpo/runs").resolve())
    _post(f"{cfg.vllm}/v1/load_lora_adapter", {"lora_name": name, "lora_path": f"{cfg.vllm_runs_mount}/{rel}"})


def unload_adapter(cfg: PilotConfig, name: str) -> None:
    try:
        _post(f"{cfg.vllm}/v1/unload_lora_adapter", {"lora_name": name})
    except Exception as e:  # noqa: BLE001  (already gone is fine)
        print(f"unload {name}: {e}")


def step_bundle(cfg: PilotConfig, name: str | None) -> Path:
    """The base bundle, or a copy that routes the agent to adapter `name` (the harness maps `adapter:` to
    openai/<name>, which vLLM resolves to the hot-loaded LoRA of that name)."""
    if name is None:
        return cfg.base_bundle
    dst = cfg.run / "bundles" / name
    if not (dst / "agent.yaml").exists():
        shutil.copytree(cfg.base_bundle, dst, ignore=shutil.ignore_patterns("README.md", "adapters"))
        ag = dst / "agent.yaml"
        lines = [l for l in ag.read_text().splitlines() if not l.startswith("adapter:")]
        i = next(j for j, l in enumerate(lines) if l.startswith("model:"))
        lines.insert(i + 1, f"adapter: {name}")
        ag.write_text("\n".join(lines) + "\n")
        shutil.copytree(cfg.run / "adapters" / name, dst / "adapters" / name)
    return dst


# ---------------------------------------------------------------- rollouts

def run_episodes(cfg: PilotConfig, task_ids: list[str], seeds: list[int], out: Path, bundle: Path) -> list[dict]:
    """G harness episodes per task through rollout_pilot.py; returns its results.jsonl rows."""
    out.mkdir(parents=True, exist_ok=True)
    ids = out / "ids.txt"
    ids.write_text("\n".join(task_ids) + "\n")
    env = dict(os.environ, KAGGLE_SANDBOX_DIR=str(cfg.work / "sandbox-local"), TMPDIR=str(cfg.work / "tmp"))
    cmd = [str(cfg.work / ".venv/bin/python"), str(HERE / "rollout_pilot.py"), "--root", str(cfg.factory_root),
           "--ids", str(ids), "--bundle", str(bundle), "--out", str(out), "--seeds", *map(str, seeds),
           "--max-time-minutes", str(cfg.max_minutes),
           "--concurrency", str(cfg.concurrency), "--image", cfg.image, "--tmp-dir", str(cfg.work / "tmp/grpo-pilot")]
    if cfg.temperature is not None:  # None = the bundle's own sampling (evaluation)
        cmd += ["--temperature", str(cfg.temperature), "--top-p", str(cfg.top_p)]
    with open(out / "rollout.log", "a") as log:
        subprocess.run(cmd, cwd=cfg.work, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines() if l.strip()]


def make_rollout_func(cfg: PilotConfig):
    def rollout_func(prompts: list, trainer) -> dict:
        step = trainer.state.global_step
        g, k = cfg.episodes_per_task, cfg.turns_per_episode
        order = list(dict.fromkeys(prompts))                 # unique task ids, sampler order
        assert len(prompts) == len(order) * g * k, (len(prompts), len(order), g, k)
        seeds = [1000 * (step + 1) + j for j in range(1, g + 1)]
        out = cfg.run / "rollouts" / f"step{step:03d}"
        t0 = time.time()
        if cfg.before_rollouts:
            cfg.before_rollouts(trainer)
        try:
            results = (cfg.episode_runner or run_episodes)(cfg, order, seeds, out, step_bundle(cfg, cfg.adapter))
        finally:
            if cfg.after_rollouts:
                cfg.after_rollouts(trainer)
        minutes = (time.time() - t0) / 60
        by_key = {(r["instance_id"], r["seed"]): r for r in results}
        rng = random.Random(cfg.seed * 7919 + step)
        rows, ep_log = [], []
        for t in order:
            task_rows, rws, ress = [], [], []
            for s in seeds:
                res = by_key.get((t, s), {"instance_id": t, "seed": s, "resolved": None, "error": "missing"})
                ep_rows, rw = rows_for_episode(out / f"s{s}" / t, res, cfg.tasks[t], k, rng, cfg.token_budget)
                task_rows.append(ep_rows)
                rws.append(rw)
                ress.append(res)
            apply_efficiency(task_rows, rws, cfg.efficiency)  # needs the whole group
            for s, res, ep_rows, rw in zip(seeds, ress, task_rows, rws):
                ep_log.append({"step": step, "task": t, "seed": s, "adapter": cfg.adapter, "resolved": res.get("resolved"),
                               "error": res.get("error"), "calls": res.get("tool_calls"), "seconds": res.get("seconds"),
                               "turns": len(ep_rows), **{x: rw[x] for x in REWARD_FIELDS},
                               "first_gold_edit_call": (rw["detected"] or {}).get("first_gold_edit_call"),
                               "costs": rw["costs"], "effort": rw["effort"], "over_budget": rw.get("over_budget", False)})
            filler = next((r for er in task_rows for r in er), None)
            if filler is None:
                raise RuntimeError(f"step {step}: no usable turn in any episode of {t}")
            for er in task_rows:  # an episode without rows is padded with unscorable copies (advantage 0)
                er += [dict(filler, **dict.fromkeys(REWARD_FIELDS))] * (k - len(er))
                rows += er
        with open(cfg.run / "episodes.jsonl", "a") as f:
            for e in ep_log:
                f.write(json.dumps(e) + "\n")
        m = trainer._metrics["train"]
        m["pilot/rollout_minutes"].append(minutes)
        m["pilot/pass_rate"].append(sum(bool(e["resolved"]) for e in ep_log) / len(ep_log))
        m["pilot/pass_rate_in_budget"].append(sum(e["r_pass"] == 1.0 for e in ep_log) / len(ep_log))   # what the reward uses
        m["pilot/passes_over_token_budget"].append(sum(bool(e["over_budget"]) for e in ep_log))
        m["pilot/share_wall_clock_cap"].append(sum("session timeout" in (e["error"] or "") for e in ep_log) / len(ep_log))
        m["pilot/errored"].append(sum(e["resolved"] is None for e in ep_log))
        for name in ("failed_edits", "scratch_files", "no_check_after_edit", "empty_patch",
                     "extra_submits", "broad_test_runs", "outside_calls", "pip_installs", "oversized"):
            m[f"pilot/share_{name}"].append(sum(name in e["costs"] for e in ep_log) / len(ep_log))
        eff = [e["effort"] for e in ep_log if e["effort"]]
        if eff:  # guard: stop the arm if thinking per turn falls below about half the base's
            for key in ("gen_tokens_per_turn", "thought_chars_per_turn"):
                m[f"pilot/{key}"].append(sum(x[key] for x in eff) / len(eff))
            passed = [e["effort"]["work"] for e in ep_log if e["effort"] and e["resolved"]]
            if passed:
                m["pilot/work_to_submit_passes"].append(sum(passed) / len(passed))
        spread = []
        for t in order:
            rs = [e for e in ep_log if e["task"] == t and e["r_pass"] is not None]
            tot = [total_reward(e) for e in rs]
            spread.append(max(tot) - min(tot) if len(tot) > 1 else 0.0)
        m["pilot/groups_with_spread"].append(sum(s > 1e-6 for s in spread) / len(spread))
        return {"prompt_ids": [r["prompt_ids"] for r in rows], "completion_ids": [r["completion_ids"] for r in rows],
                "logprobs": [r["logprobs"] for r in rows],
                **{x: [r[x] for r in rows] for x in (*REWARD_FIELDS, "task_id", "seed")}}
    return rollout_func


# ---------------------------------------------------------------- rewards (weights live in GRPOConfig.reward_weights)

def reward_pass(prompts, completions, r_pass, **kw):
    """1 if the hidden tests pass under the scorer's rules, else 0."""
    return list(r_pass)


def reward_coverage(prompts, completions, r_coverage, **kw):
    """Share of gold hunks the final patch touches; 0 if the patch breaks the build or regresses tests."""
    return list(r_coverage)


def reward_localisation(prompts, completions, r_localisation, **kw):
    """1 if the first edit lands in a gold file; 0 if the patch is harmful."""
    return list(r_localisation)


def reward_early_edit(prompts, completions, r_early, **kw):
    """1 if the first successful gold-file edit comes by call 12, falling linearly to 0 at call 30; 0 if harmful."""
    return list(r_early)


def reward_costs(prompts, completions, r_cost, **kw):
    """-min(0.3, sum of the removed-rule costs): the rules the slim prompt no longer states."""
    return list(r_cost)


def reward_efficiency(prompts, completions, r_eff, **kw):
    """0.5 - sigmoid(z) of the work to the first submit among the task's passes; 0 for failures."""
    return list(r_eff)


REWARD_FUNCS = [reward_pass, reward_coverage, reward_localisation, reward_early_edit, reward_costs, reward_efficiency]
REWARD_WEIGHTS = [1.0, WEIGHTS["coverage"], WEIGHTS["localisation"], WEIGHTS["early_edit"], 1.0, WEIGHTS["efficiency"]]


# ---------------------------------------------------------------- trainer

def _check_chunked_logprob_addmm():
    """TRL 1.18.1's chunked log-prob backward calls torch.addmm(fp32 acc, bf16, bf16, out_dtype=fp32). NVIDIA's torch
    2.10.0a0 (nv25.11, the Spark container) rejects that ("self and mat2 must have the same dtype"; it killed the 12B
    pilot's first step on 19 Nov), the 2.10.0 release accepts it. Try it once on the GPU and, if it fails, switch TRL to
    its own upcast fallback (acc.addmm_(a.float(), b.float()))."""
    import torch
    from trl.kernels import chunked_logprob as cl
    if not getattr(cl, "_MM_OUT_DTYPE", False) or not torch.cuda.is_available():
        return
    a = torch.ones(2, 2, device="cuda", dtype=torch.bfloat16)
    try:
        torch.addmm(torch.zeros(2, 2, device="cuda"), a, a, out_dtype=torch.float32)
    except RuntimeError as e:
        cl._MM_OUT_DTYPE = False
        print(f"torch {torch.__version__}: mixed-dtype addmm rejected ({e}); TRL chunked log-prob uses its fp32 fallback")


def make_trainer_class():
    from trl import GRPOTrainer

    _check_chunked_logprob_addmm()

    class PilotGRPOTrainer(GRPOTrainer):
        """GRPOTrainer with use_vllm=False (our own vLLM samples through the harness) but TRL's vLLM
        importance-sampling correction switched on against the log-probs the rollout returned: TRL gates that
        correction on `use_vllm`, so the flag is set after init and cleared only while generating."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.use_vllm = True

        def _generate(self, prompts):
            self.use_vllm = False
            try:
                return super()._generate(prompts)
            finally:
                self.use_vllm = True

    return PilotGRPOTrainer


def AdapterSync(cfg: PilotConfig, model):
    """Trainer callback: after each optimiser step, save the adapter, hot-load it into vLLM as step_<k>, point the
    next rollouts at it and unload the adapter from two steps back; also appends each log to train_log.jsonl and writes
    the wandb run URL to the run directory when training starts.  (Built lazily: the harness venv that runs the
    summaries cannot import transformers.)"""
    from transformers import TrainerCallback

    class _AdapterSync(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):  # make the wandb run URL visible to headless runs
            try:
                import wandb
                url = wandb.run.url if wandb.run is not None else None
            except ImportError:
                url = None
            if url:
                (cfg.run / "wandb_url.txt").write_text(url + "\n")
                (cfg.work / "logs/grpo-pilot.wandb_url").write_text(url + "\n")
                print("wandb:", url, flush=True)
            return control

        def on_step_end(self, args, state, control, **kw):
            k = state.global_step
            d = cfg.run / "adapters" / f"step_{k:03d}"
            model.save_pretrained(str(d))
            load_adapter(cfg, d.name, d)
            cfg.adapter = d.name
            if k >= 2:
                unload_adapter(cfg, f"step_{k - 2:03d}")
            return control

        def on_log(self, args, state, control, logs=None, **kw):  # per-step metrics on disk, for headless runs
            with open(cfg.run / "train_log.jsonl", "a") as f:
                f.write(json.dumps({"step": state.global_step, "time": time.strftime("%H:%M:%S"), **(logs or {})},
                                   default=float) + "\n")
            return control

    return _AdapterSync()
