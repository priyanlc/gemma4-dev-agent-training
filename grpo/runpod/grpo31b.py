"""GRPO on Gemma 4 31B, headless, for a single-GPU RunPod pod (RTX PRO 6000 96 GB now; a larger GPU later).

Same algorithm and glue as the 12B Spark pilot (../pilot/grpo_pilot_spark.ipynb, grpo_pilot.py, episodes.py,
../rewards): Dr. GRPO, no KL, one gradient step per rollout batch, sequence-mask IS against the sampler's log-probs,
G episodes per task, K turns per episode as rows, LoRA r16 / alpha 8.  What differs on RunPod:

  * Rollouts run on the CPU node (harness, factory snapshots, subprocess sandboxes): this script rsyncs the step's
    bundle there, runs cpu_rollouts.sh over SSH and rsyncs the episodes back.
  * Trainer and sampler take turns on the GPU: before each rollout phase the policy moves to CPU RAM and vLLM is
    started with the current adapter (vllm_ctl.sh); after it vLLM is stopped and the policy moves back.
  * LR 2e-5 constant by default (wiki grpo-learning-rate.md: 1e-5 at alpha 8 is 2.5e-6 in the alpha-32 units behind
    the published LoRA LRs); the 1119b relaunch uses 4e-5 after the AE Studio 31B evidence. No warm-up by default;
    --warmup uses our own schedule (with_lr_schedule), whose first step is never at LR 0.
  * Stops after --max-steps or --max-hours, whichever comes first; every step's adapter is kept.
  * --rollout-pod2 (1121a plan): pod 2's vLLM samples the rollouts one step ahead while this pod only trains. Step n+1's
    episodes start (with adapter n) as soon as step n's are back, so they are at most one update old; TRL's
    sequence-mask importance sampling corrects for that. Adapters reach pod 2 through /workspace and are loaded into
    its running vLLM (pod2/pod2_lora.sh, called on the CPU node, which holds pod 2's endpoint key). Tasks then come
    from a seeded schedule (passes over the pool without replacement) instead of TRL's sampler.

Layout on the GPU pod: code in /workspace/grpo/code/{pilot,rewards,runpod}; run dir on local disk
/opt/grpo/runs/<run> (adapters, bundles, rollouts, episodes.jsonl, train_log.jsonl), mirrored after every step to
/workspace/grpo/runs/<run> (adapters + logs, not rollouts).  Launch with run_grpo31b.sh.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import netrc
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "pilot"), str(CODE / "rewards")]

if "--unsloth" in sys.argv:  # Unsloth patches trl/transformers/peft on import, so it has to come first
    import unsloth  # noqa: E402,F401

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoTokenizer, CompressedTensorsConfig, TrainerCallback  # noqa: E402
from trl import GRPOConfig  # noqa: E402

from episodes import load_tasks  # noqa: E402
from kl_probe import KLProbe  # noqa: E402
from grpo_pilot import (AuditDone, PilotConfig, make_rollout_func, make_trainer_class, reward_setup,  # noqa: E402
                        step_bundle, step_plan)

MODEL_DIR = Path("/opt/policy/models/gemma-4-31b-it-qat-w4a16-ct")
BF16_DIR = Path("/opt/models/gemma-4-31b-it-qat-bf16")   # MODEL_DIR dequantised (pod2/export_bf16.py), for --unsloth bf16
LOCAL = Path("/opt/grpo")
PERSIST = Path("/workspace/grpo")
# rollout bundles under PERSIST/bundles and the sha256 prefix their prompt must have (a changed prompt fails loudly)
BUNDLES = {"shell36-S1": "15dfe50d", "shell36-S1-9min-t6144": "d08ec95f"}
VLLM_CTL = ["bash", str(CODE / "runpod/vllm_ctl.sh")]
CPU = {"host": "root@CPU_NODE_HOST", "port": "43913", "key": "/root/.ssh/id_ed25519_cpunode", "work": "/workspace/gemma4"}
ROOTS = {"iter1": "data/factory/iter1", "iter3": "data/factory/iter3",   # factory roots on the CPU node
         "pool1122": "data/factory/pool1122"}                                # 1122a pool (screen1122, 22 Nov)
# vLLM 0.19.1 runtime LoRA applies the MLP part of a Gemma 4 31B adapter in full (fidelity slope 0.987) but only
# ~78% of the attention part (global layers 0.40, local 0.76): lora_fidelity.py, 19 Nov. Train MLP only by default.
LORA_TARGETS = {
    "mlp": r".*language_model.*\.(gate_proj|up_proj|down_proj)",
    "all": r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
}


def sh(cmd, **kw):
    print("$", " ".join(map(str, cmd))[:300], flush=True)
    return subprocess.run(cmd, check=True, **kw)


def ssh_cmd():
    return ["ssh", "-n", "-i", CPU["key"], "-p", CPU["port"], "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ServerAliveInterval=60", CPU["host"]]


def rsync(src, dst, *extra):
    e = f"ssh -i {CPU['key']} -p {CPU['port']} -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=60"
    # no -a: RunPod network volumes refuse chmod and utime, so copy contents only
    sh(["rsync", "-rl", "--inplace", "--no-perms", "--no-owner", "--no-group", "--omit-dir-times", *extra, "-e", e, src, dst])


def wandb_key_present():
    if os.environ.get("WANDB_API_KEY"):
        return True
    hosts = {"api.wandb.ai", "api.forge.coreweave.com", urlparse(os.environ.get("WANDB_BASE_URL", "")).hostname}
    try:
        n = netrc.netrc()
    except (FileNotFoundError, netrc.NetrcParseError):
        return False
    return any(h and n.authenticators(h) for h in hosts)


def mirror(run: Path):
    """Copy adapters and logs (not rollouts) to the network volume; plain copies (the volume refuses chmod)."""
    dst = PERSIST / "runs" / run.name
    for p in [*run.glob("adapters/*/*"), *run.glob("*.jsonl"), *run.glob("*.json"), *run.glob("*.txt")]:
        q = dst / p.relative_to(run)
        if p.is_file() and (not q.exists() or q.stat().st_size != p.stat().st_size or p.suffix == ".jsonl"):
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, q)
            if p.suffix == ".safetensors":  # pod 2 loads it from the shared volume right after this returns
                fd = os.open(q, os.O_RDONLY)
                try:
                    os.fsync(fd)
                except OSError as e:  # the load retries anyway (pod2_lora.sh)
                    print(f"fsync {q}: {e!r}", flush=True)
                finally:
                    os.close(fd)


def task_schedule(ids: list[str], per_step: int, seed: int):
    """step -> task ids: seeded passes over the pool without replacement; a step that spans two passes never gets the
    same task twice (the next pass puts the open step's tasks last)."""
    rng, seq = random.Random(seed), []

    def at(step: int) -> list[str]:
        while len(seq) < (step + 1) * per_step:
            perm = ids[:]
            rng.shuffle(perm)
            open_step = set(seq[len(seq) - len(seq) % per_step:]) if len(seq) % per_step else set()
            seq.extend([t for t in perm if t not in open_step] + [t for t in perm if t in open_step])
        return seq[step * per_step:(step + 1) * per_step]
    return at


def lr_factor(s: int, warmup: int, total: int, kind: str) -> float:
    """LR multiplier for the update made after s optimizer steps: warm-up (s+1)/(W+1), so the first update is never at
    LR 0, then constant (1) or cosine to ~0 at `total`."""
    import math
    if s < warmup:
        return (s + 1) / (warmup + 1)
    if kind == "constant":
        return 1.0
    p = min(1.0, (s - warmup) / max(1, total - warmup))
    return 0.5 * (1 + math.cos(math.pi * p))


def with_lr_schedule(base, kind: str, warmup: int):
    """Trainer subclass whose schedule is lr_factor, for both --scheduler values. HF's own warm-up schedules start at
    LR 0, so grpo31b-pilot-1119 trained step 1 at LR 0; they are no longer used."""
    class ScheduledTrainer(base):
        def create_scheduler(self, num_training_steps, optimizer=None):
            if self.lr_scheduler is None:
                self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                    optimizer or self.optimizer, lambda s: lr_factor(s, warmup, num_training_steps, kind))
                self._created_lr_scheduler = True
                head = ", ".join(f"{lr_factor(s, warmup, num_training_steps, kind):.3g}" for s in range(min(4, num_training_steps)))
                print(f"LR schedule: {kind}, warm-up {warmup}, x LR for updates 1-4: {head}", flush=True)
            return self.lr_scheduler
    return ScheduledTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="grpo31b-" + time.strftime("%m%d-%H%M"))
    ap.add_argument("--train-ids", default=str(PERSIST / "ids/train31b.txt"))
    ap.add_argument("--tasks-per-step", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=8, help="G, episodes per task")
    ap.add_argument("--turns", type=int, default=2, help="K, turns per episode as rows")
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--max-hours", type=float, default=24.0)
    ap.add_argument("--mask-capped", action="store_true",
                    help="Rule 1 (1122b, user decision 23 Nov; wall clock only from 25 Nov): an episode stopped by the wall clock whose "
                         "generated tokens fit --token-budget gets no verdict (advantage 0); over the budget it stays a fail")
    ap.add_argument("--speed-weight", type=float, default=None,
                    help="weight of the v3s speed term instead of reward.py's 0.15 (1122a2: 0.05, user decision 23 Nov)")
    ap.add_argument("--speed-knee", type=int, default=None,
                    help="capped speed bonus (25 Nov): a pass at or under this many tokens to submit gets the full "
                         "bonus, falling linearly to 0 at --token-budget; unset = the 1122a/1123a uncapped form")
    ap.add_argument("--speed-floor", type=int, nargs=2, default=None, metavar=("ZERO", "FULL"),
                    help="floor of the speed bonus (25 Nov): no bonus for a pass at or under ZERO tokens to submit, "
                         "rising linearly to the full bonus at FULL; needs --speed-knee")
    ap.add_argument("--speed-action-budget", type=int, default=None,
                    help="thinking is free for the speed term (27 Nov): the speed bonus and the short penalty count "
                         "the tokens generated outside the thinking channel, reaching 0 at this many; --speed-knee "
                         "and --speed-floor are then in those tokens. --token-budget still counts every token")
    ap.add_argument("--flatten-all-fail", action="store_true",
                    help="a task with no pass among its episodes gives no signal: equal rewards, advantage 0 (26 Nov)")
    ap.add_argument("--short-penalty", type=float, default=None,
                    help="penalty for short solves (26 Nov): this much reward is taken from a pass at or under the "
                         "floor's ZERO tokens, fading to nothing at FULL; needs --speed-floor")
    ap.add_argument("--cpu-script", default="",
                    help="rollout script on the CPU node instead of cpu_rollouts[_pod2].sh (25 Nov: the copy that "
                         "calls the driver saving the grader's per-test report)")
    ap.add_argument("--step-offset", type=int, default=0,
                    help="continuation run: step s samples the tasks of step s + offset of the seeded pool passes (the "
                         "previous run's last update), so the passes go on where that run stopped")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=0,
                    help="linear warm-up steps that start above 0: update s+1 of the warm-up trains at (s+1)/(W+1) x LR "
                         "(HF's warm-up started at LR 0 and cost grpo31b-pilot-1119 its first step)")
    ap.add_argument("--scheduler", choices=["constant", "cosine"], default="constant",
                    help="after the warm-up: constant LR, or cosine decay to ~0 at --max-steps")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.0,
                    help="KL coefficient to the base policy (adapter disabled); 0 = no KL term, no reference pass")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-minutes", type=float, default=13.0,
                    help="wall-clock cap per rollout episode; generous on purpose, --token-budget is the real limit")
    ap.add_argument("--token-budget", type=int, default=14000,
                    help="a pass counts only within this many generated tokens to the first submit: scorer speed "
                         "(~29 tokens/s on L4x4) x the bundle's minutes x 60 (8 min: 14,000; 9 min: 15,500); 0 = off")
    ap.add_argument("--efficiency", action="store_true", help="add the group-relative efficiency term (off by default)")
    ap.add_argument("--smoke", action="store_true", help="1 task x 2 episodes, 1 step")
    ap.add_argument("--no-efficiency", action="store_true", help="kept for old launch commands; efficiency is off unless --efficiency")
    ap.add_argument("--replay", default="",
                    help="profiling: train one step on a saved rollouts/stepNNN dir instead of new rollouts "
                         "(no vLLM, no CPU node, no probe, no wandb); with --profile, times every log-prob pass")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--bundle", choices=sorted(BUNDLES), default="shell36-S1",
                    help="rollout bundle (prompt, thinking budget, caps); 9-minute bundles want --token-budget 15500")
    ap.add_argument("--trim-padding", action="store_true",
                    help="score every row alone at its own length instead of the batch's padded width")
    ap.add_argument("--init-adapter", default="",
                    help="start from this saved LoRA adapter (a previous run's adapters/step_NNN) instead of B = 0; "
                         "Adam's moments start fresh (they are never saved)")
    ap.add_argument("--unsloth", choices=["bf16", "int4"], default=None,
                    help="load and wrap the model with Unsloth (separate venv): bf16 = 16-bit LoRA on BF16_DIR, the "
                         "trainer's usual weights; int4 = LoRA on the W4A16 checkpoint kept packed")
    ap.add_argument("--lora-targets", choices=sorted(LORA_TARGETS), default="mlp")
    ap.add_argument("--rollout-pod2", action="store_true",
                    help="rollouts on pod 2's vLLM, one step ahead; this pod only trains (see the module docstring)")
    ap.add_argument("--reward", choices=["v3", "v3s", "v2"], default="v3",
                    help="v3: pass + 0.3 verified test progress - 0.2 empty patch (21 Nov); v3s: v3 + 0.15 pass x unused "
                         "share of --token-budget (22 Nov, needs --token-budget); v2: pass + gold shaping - costs")
    ap.add_argument("--sampler", choices=["stratified", "uniform"], default="stratified",
                    help="which --turns turns of an episode are trained: stratified = an edit turn first if there is one")
    ap.add_argument("--is-mode", choices=["sequence_mask", "sequence_truncate", "token_mask", "token_truncate"],
                    default="sequence_mask",
                    help="trainer-vs-sampler importance weight per row (TRL vllm_importance_sampling_mode). sequence_mask "
                         "drops a row whose weight exceeds --is-clip-max and has no floor; sequence_truncate clamps the "
                         "weight to [--is-clip-min, --is-clip-max], so no row is dropped or vanishes")
    ap.add_argument("--is-clip-max", type=float, default=3.0)
    ap.add_argument("--is-clip-min", type=float, default=0.0, help="0 = no lower bound")
    ap.add_argument("--max-row-tokens", type=int, default=0,
                    help="rows longer than this (prompt + reply) are made unscorable; 0 = no cap (1121a OOM, 21 Nov)")
    ap.add_argument("--reuse-rollouts", action="store_true",
                    help="a step whose rollouts/stepNNN/results.jsonl already exists in the run dir is not sampled again")
    ap.add_argument("--audit-only", action="store_true",
                    help="score the first batch, write its per-row importance weights to rows.jsonl and stop (no update)")
    ap.add_argument("--probe", default=str(PERSIST / "probe/probe31b.jsonl"),
                    help="fixed KL probe (kl_probe.py build); '' or a missing file disables it")
    a = ap.parse_args()
    if a.smoke:
        a.run_name, a.tasks_per_step, a.episodes, a.max_steps, a.concurrency, a.warmup = \
            "smoke-" + time.strftime("%m%d-%H%M"), 1, 2, 1, 2, 0

    if a.reward == "v3s" and not a.token_budget:
        ap.error("--reward v3s needs --token-budget: the speed bonus is the unused share of it")
    rep = Path(a.replay) if a.replay else None
    if rep:
        rep_res ={(r["instance_id"], r["seed"]): r
                   for r in map(json.loads, (rep / "results.jsonl").read_text().splitlines()) if r.get("resolved") is not None}
        rep_seeds = sorted({s for _, s in rep_res})
        a.run_name = "replay-" + time.strftime("%m%d-%H%M")
        a.max_steps, a.probe, a.episodes = 1, "", min(a.episodes, len(rep_seeds))
    run = LOCAL / "runs" / a.run_name
    (run / "adapters").mkdir(parents=True, exist_ok=True)
    if rep:
        rep_tasks = list(dict.fromkeys(t for t, _ in rep_res))[:a.tasks_per_step]
        a.tasks_per_step = len(rep_tasks)
        a.train_ids = str(run / "replay_ids.txt")
        Path(a.train_ids).write_text("\n".join(rep_tasks) + "\n")
    (run / "args.json").write_text(json.dumps(vars(a), indent=1))
    t_start = time.time()

    base_bundle = PERSIST / "bundles" / a.bundle
    sp = (base_bundle / "prompts/system.md").read_bytes()
    assert hashlib.sha256(sp).hexdigest().startswith(BUNDLES[a.bundle]), f"{a.bundle}: prompt is not {BUNDLES[a.bundle]}"
    print(f"bundle {a.bundle} (prompt {BUNDLES[a.bundle]}), token budget {a.token_budget}", flush=True)
    report_to = "wandb" if wandb_key_present() and not rep else "none"
    os.environ.setdefault("WANDB_PROJECT", "gemma4-grpo-31b")
    print("run", run, "| reporting to", report_to, flush=True)

    # tasks: both factory roots; remember which root each train task comes from
    tasks, root_of = {}, {}
    for name in ROOTS:
        tt = load_tasks(PERSIST / "data/factory" / name / "tasks.jsonl")
        tasks.update(tt)
        root_of.update(dict.fromkeys(tt, name))
    train_ids = [t for t in Path(a.train_ids).read_text().split() if t in tasks]
    print(len(train_ids), "train tasks", flush=True)
    train_ds = Dataset.from_list([{"prompt": t} for t in train_ids])

    # the GPU is the trainer's while the model loads
    sh(VLLM_CTL + ["stop"])
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    if a.unsloth:
        from unsloth import FastModel
        model, _ = FastModel.from_pretrained(
            model_name=str(BF16_DIR if a.unsloth == "bf16" else MODEL_DIR), max_seq_length=16384, dtype=torch.bfloat16,
            load_in_4bit=False, load_in_16bit=a.unsloth == "bf16", full_finetuning=False, fast_inference=False,
            use_gradient_checkpointing="unsloth")
        model = FastModel.get_peft_model(
            model, r=16, lora_alpha=8, lora_dropout=0.0, bias="none", target_modules=LORA_TARGETS[a.lora_targets],
            finetune_vision_layers=False, use_gradient_checkpointing="unsloth", random_state=0)
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_DIR, dtype=torch.bfloat16, device_map="cuda", quantization_config=CompressedTensorsConfig(run_compressed=False))
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=8, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=LORA_TARGETS[a.lora_targets]))
    model.print_trainable_parameters()
    if a.init_adapter:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        src = Path(a.init_adapter)
        ic = json.loads((src / "adapter_config.json").read_text())
        assert (ic["r"], ic["lora_alpha"], ic["target_modules"]) == (16, 8, LORA_TARGETS[a.lora_targets]), \
            f"--init-adapter config differs: r {ic['r']} alpha {ic['lora_alpha']} targets {ic['target_modules']}"
        sd = load_file(str(src / "adapter_model.safetensors"))
        res = set_peft_model_state_dict(model, sd)
        missing = [k for k in res.missing_keys if "lora_" in k]
        assert not res.unexpected_keys and not missing, f"unexpected {res.unexpected_keys[:3]} missing {missing[:3]}"
        msd = model.state_dict()
        bk = [k for k in sd if "lora_B" in k]
        same = all(torch.equal(msd[k.replace(".lora_B.weight", ".lora_B.default.weight")].cpu().to(sd[k].dtype), sd[k])
                   for k in bk[:: max(1, len(bk) // 20)])
        assert same, "--init-adapter: loaded lora_B differs from the file"
        mb = sum(float(sd[k].abs().float().mean()) for k in bk) / len(bk)
        print(f"init adapter {src}: {len(sd)} tensors loaded and checked, mean|B| {mb:.3g}", flush=True)
        # msd holds every weight's current tensor: kept alive, the GPU copies survive the move to CPU before rollouts
        # and vLLM cannot start (smoke-1120-1111: 66 GiB still in use)
        del msd, sd, res
        gc.collect()
        torch.cuda.empty_cache()
    print(f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated after load ({time.time() - t_start:.0f} s)", flush=True)

    cfg = PilotConfig(work=LOCAL, run=run, base_bundle=base_bundle, factory_root=PERSIST / "data/factory/iter1",
                      episodes_per_task=a.episodes, turns_per_episode=a.turns, temperature=1.0,
                      max_minutes=a.max_minutes, concurrency=a.concurrency,
                      efficiency=a.efficiency and not a.no_efficiency, token_budget=a.token_budget or None,
                      reward=a.reward, sampler=a.sampler, audit_only=a.audit_only,
                      max_row_tokens=a.max_row_tokens or None, mask_capped=a.mask_capped)
    cfg.tasks = tasks
    cfg.flatten_all_fail = a.flatten_all_fail
    if a.speed_weight is not None:   # the one dict reward_setup and total_reward both read
        import reward as reward_mod
        reward_mod.WEIGHTS_V3S["speed"] = a.speed_weight
    if a.speed_action_budget is not None:
        import reward as reward_mod
        if a.reward != "v3s" or a.speed_knee is None or not a.speed_knee < a.speed_action_budget < a.token_budget:
            ap.error("--speed-action-budget needs --reward v3s and --speed-knee < its value < --token-budget")
        reward_mod.WEIGHTS_V3S["speed_action_budget"] = a.speed_action_budget
    if a.speed_knee is not None:
        import reward as reward_mod
        if a.reward != "v3s" or not a.token_budget or a.speed_knee >= a.token_budget:
            ap.error("--speed-knee needs --reward v3s and a value below --token-budget")
        reward_mod.WEIGHTS_V3S["speed_knee"] = a.speed_knee
    if a.speed_floor is not None:
        import reward as reward_mod
        if a.speed_knee is None or not 0 <= a.speed_floor[0] < a.speed_floor[1] <= a.speed_knee:
            ap.error("--speed-floor ZERO FULL needs --speed-knee and 0 <= ZERO < FULL <= the knee")
        reward_mod.WEIGHTS_V3S["speed_floor"] = tuple(a.speed_floor)
    if a.short_penalty is not None:
        import reward as reward_mod
        # a short pass must stay above the best fail (0.3) by a wide margin
        if a.speed_floor is None or not 0 <= a.short_penalty <= 0.2 or reward_mod.WEIGHTS_V3S["speed"] <= 0:
            ap.error("--short-penalty needs --speed-floor, a positive speed weight and a value in [0, 0.2]")
        reward_mod.WEIGHTS_V3S["short_penalty"] = a.short_penalty
    reward_funcs, reward_weights = reward_setup(a.reward)
    print(f"reward {a.reward}: {[f.__name__ for f in reward_funcs]} x {reward_weights} | sampler {a.sampler}", flush=True)
    model.save_pretrained(str(run / "adapters/step_000"))
    cfg.adapter = "step_000"

    def to_cpu(trainer):
        trainer.model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        lora = [f"{cfg.adapter}={run / 'adapters' / cfg.adapter}"] if cfg.adapter else []
        sh(VLLM_CTL + ["start", *lora])
        sh(VLLM_CTL + ["wait", *([cfg.adapter] if cfg.adapter else [])])

    def to_gpu(trainer):
        sh(VLLM_CTL + ["stop"])
        trainer.model.to("cuda")

    def remote_runner(cfg, task_ids, seeds, out, bundle):
        if a.reuse_rollouts and (out / "results.jsonl").exists():
            rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines() if l.strip()]
            print(f"rollouts {out.name}: {len(rows)} episodes reused, {sum(bool(r.get('resolved')) for r in rows)} "
                  f"resolved", flush=True)
            return rows
        rbase = f"{CPU['work']}/results/grpo31b/{run.name}"
        rout, rbundle = f"{rbase}/{out.name}", f"{rbase}/bundles/{bundle.name}"
        out.mkdir(parents=True, exist_ok=True)
        specs = []
        for name, root in ROOTS.items():
            ids = [t for t in task_ids if root_of[t] == name]
            if ids:
                (out / f"ids-{name}.txt").write_text("\n".join(ids) + "\n")
                specs.append(f"{root}:{rout}/ids-{name}.txt")
        sh(ssh_cmd() + [f"mkdir -p {rout} {rbase}/bundles"])
        rsync(f"{bundle}/", f"{CPU['host']}:{rbundle}/")
        for p in sorted(out.glob("ids-*.txt")):  # one call per file: rsync(src, dst, *extra) takes a single source
            rsync(str(p), f"{CPU['host']}:{rout}/")
        seeds_s = " ".join(map(str, seeds))
        script = a.cpu_script or ("cpu_rollouts_pod2.sh" if a.rollout_pod2 else "cpu_rollouts.sh")   # which vLLM endpoint samples
        rc = subprocess.run(ssh_cmd() + [f"bash {CPU['work']}/{script} {rout} {rbundle} {cfg.concurrency} "
                                         f"{cfg.max_minutes} '{seeds_s}' {' '.join(specs)}"]).returncode
        rsync(f"{CPU['host']}:{rout}/", f"{out}/remote/", "--exclude", "logs/", "--exclude", "bundle*/")
        rows = []
        for name in ROOTS:  # flatten to out/s<seed>/<task>, the layout rows_for_episode reads
            rdir = out / "remote" / name
            if not rdir.exists():
                continue
            for ep in rdir.glob("s*/*"):
                dst = out / ep.parent.name / ep.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    ep.rename(dst)
            if (rdir / "results.jsonl").exists():
                rows += [json.loads(l) for l in (rdir / "results.jsonl").read_text().splitlines() if l.strip()]
        sampler = bundle.name if bundle.parent == run / "bundles" else None   # the adapter that sampled; None = base
        rows = [dict(r, adapter=sampler) for r in rows]
        (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"rollouts {out.name}: {len(rows)} episodes, {sum(bool(r.get('resolved')) for r in rows)} resolved, "
              f"rc {rc}", flush=True)
        if not rows:
            raise RuntimeError(f"no episodes came back for {out.name} (rc {rc})")
        return rows

    def replay_runner(cfg, task_ids, seeds, out, bundle):
        rows = []
        for t in task_ids:
            for s, s0 in zip(seeds, rep_seeds):
                if (t, s0) not in rep_res:
                    continue
                dst = out / f"s{s}" / t
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    dst.symlink_to((rep / f"s{s0}" / t).resolve())
                rows.append(dict(rep_res[(t, s0)], seed=s))
        return rows

    def pod2_lora(action, name):  # load/unload an adapter in pod 2's running vLLM, from the CPU node
        path = PERSIST / "runs" / run.name / "adapters" / name   # /workspace is the same volume on both pods
        sh(ssh_cmd() + [f"bash {CPU['work']}/pod2_lora.sh {action} {name} {path}"])

    pending, served = {}, []   # step -> [thread, result box]; adapters loaded on pod 2, oldest first

    def start_rollouts(step):
        """Start step's episodes in the background with the newest adapter, loaded into pod 2 first."""
        ids, seeds, out = step_plan(cfg, step)
        if cfg.adapter not in served:
            mirror(run)
            pod2_lora("load", cfg.adapter)
            served.append(cfg.adapter)
            while len(served) > 2:  # nothing samples with older adapters any more
                pod2_lora("unload", served.pop(0))
        bundle, box = step_bundle(cfg, cfg.adapter), {}

        def work():
            try:
                box["rows"] = remote_runner(cfg, ids, seeds, out, bundle)
            except BaseException as e:  # noqa: BLE001  (re-raised in the training thread)
                box["error"] = e
        th = threading.Thread(target=work, name=f"rollouts-{step}", daemon=True)
        th.start()
        print(f"rollouts step{step:03d} started with {cfg.adapter}: {len(ids)} tasks", flush=True)
        pending[step] = (th, box, ids)

    def live_overrides():
        """Settings that may change after launch: logs/<run>.max_minutes (per-episode wall cap of the batches started
        from now on) and logs/<run>.mask_capped (0 or 1, Rule 1 for the batches scored from now on)."""
        for name, cast in (("max_minutes", float), ("mask_capped", lambda t: bool(int(t)))):
            f = PERSIST / "logs" / f"{run.name}.{name}"
            if not f.exists():
                continue
            try:
                v = cast(f.read_text().strip())
            except ValueError:
                print(f"ignoring {f}: bad value", flush=True)
                continue
            if v != getattr(cfg, name):
                print(f"{name}: {getattr(cfg, name)} -> {v} (from {f.name})", flush=True)
                setattr(cfg, name, v)

    def pod2_runner(cfg_, task_ids, seeds, out, bundle):
        live_overrides()
        step = int(out.name.removeprefix("step"))
        if step not in pending:   # the first step: nothing prefetched yet
            start_rollouts(step)
        th, box, ids = pending.pop(step)
        assert ids == task_ids, f"step {step}: prefetched {ids} but the step expects {task_ids}"
        th.join()
        if "error" in box:
            raise box["error"]
        if step + 1 < a.max_steps:   # the next step samples while this one trains
            start_rollouts(step + 1)
        return box["rows"]

    if rep:
        cfg.episode_runner, cfg.before_rollouts, cfg.after_rollouts = replay_runner, None, None
    elif a.rollout_pod2:
        sched = task_schedule(train_ids, a.tasks_per_step, seed=0)
        cfg.task_schedule = lambda s: sched(s + a.step_offset)
        cfg.episode_runner, cfg.before_rollouts, cfg.after_rollouts = pod2_runner, None, None
    else:
        cfg.episode_runner, cfg.before_rollouts, cfg.after_rollouts = remote_runner, to_cpu, to_gpu
    probe = KLProbe(a.probe) if a.probe and Path(a.probe).exists() else None
    print(f"KL probe: {probe.positions} reply positions in {len(probe.seqs)} turns" if probe else "KL probe: off", flush=True)

    def run_probe(fn, *args):  # a probe failure must never stop training
        try:
            return fn(*args)
        except Exception as e:  # noqa: BLE001
            print(f"KL probe failed: {e!r}", flush=True)
            return None

    class Persist(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            try:
                import wandb
                url = wandb.run.url if wandb.run is not None else None
            except ImportError:
                url = None
            if url:
                (run / "wandb_url.txt").write_text(url + "\n")
                (PERSIST / "logs/grpo31b.wandb_url").write_text(url + "\n")
                print("wandb:", url, flush=True)
            if probe:
                t0 = time.time()
                run_probe(probe.start, model, bool(a.init_adapter))
                print(f"KL probe: base cached ({time.time() - t0:.0f} s)", flush=True)
            mirror(run)
            return control

        def on_step_end(self, args, state, control, **kw):
            k = state.global_step
            # only the trained adapter: with --beta > 0 TRL adds a frozen "ref" copy that vLLM must not get
            model.save_pretrained(str(run / "adapters" / f"step_{k:03d}"), selected_adapters=["default"])
            cfg.adapter = f"step_{k:03d}"
            if probe and probe.base is not None:  # before this step's log, so it lands on the same train_log line
                res = run_probe(probe.measure, model)
                for key, v in (res or {}).items():
                    trainer._metrics["train"][key].append(v)
                if res:
                    print(f"step {k} probe: " + ", ".join(f"{x.split('/')[1]} {v:.4g}" for x, v in res.items()), flush=True)
            mirror(run)
            hours, max_hours = (time.time() - t_start) / 3600, a.max_hours
            cap = PERSIST / "logs" / f"{run.name}.max_hours"   # a cap set after launch: echo 40 > that file
            try:
                max_hours = float(cap.read_text()) if cap.exists() else max_hours
            except ValueError:
                print(f"ignoring {cap}: not a number", flush=True)
            if hours >= max_hours:
                print(f"stopping after step {k}: {hours:.1f} h >= max hours {max_hours}", flush=True)
                control.should_training_stop = True
            return control

        def on_log(self, args, state, control, logs=None, **kw):
            with open(run / "train_log.jsonl", "a") as f:
                f.write(json.dumps({"step": state.global_step, "time": time.strftime("%H:%M:%S"), **(logs or {})},
                                   default=float) + "\n")
            return control

    g, k = a.episodes, a.turns
    args = GRPOConfig(
        output_dir=str(run / "trainer"), run_name=a.run_name, report_to=report_to,
        num_generations=g * k, per_device_train_batch_size=1, gradient_accumulation_steps=a.tasks_per_step * g * k,
        max_steps=a.max_steps, num_iterations=1,
        loss_type="dr_grpo", scale_rewards=False, beta=a.beta, epsilon=0.2, epsilon_high=0.28,
        learning_rate=a.lr, lr_scheduler_type="constant", warmup_steps=0,  # the real schedule: with_lr_schedule
        max_grad_norm=a.max_grad_norm,
        temperature=1.0, top_p=1.0,
        vllm_importance_sampling_mode=a.is_mode, vllm_importance_sampling_clip_max=a.is_clip_max,
        vllm_importance_sampling_clip_min=a.is_clip_min or None,
        reward_weights=reward_weights, mask_truncated_completions=False,
        max_completion_length=4096, gradient_checkpointing=not a.unsloth,  # Unsloth sets its own checkpointing
        gradient_checkpointing_kwargs={"use_reentrant": False}, bf16=True,
        logging_steps=1, save_strategy="no", remove_unused_columns=False, seed=0,
    )
    Trainer = with_lr_schedule(make_trainer_class(cfg), a.scheduler, a.warmup)
    trainer = Trainer(model=model, processing_class=tokenizer, reward_funcs=reward_funcs, args=args,
                      train_dataset=train_ds, rollout_func=make_rollout_func(cfg))
    trainer.add_callback(Persist())
    if a.trim_padding:
        # TRL pads every row of a batch to the longest prompt + the longest reply in it (prompts on the left, replies
        # on the right), then scores rows at that width: in the 1119c step-3 replay every row ran at 16,015 tokens.
        # Score each row alone, cut to its first..last unmasked column, and pad the log-probs back to the full reply
        # width. Pads are masked out of attention and loss, so only the arithmetic shrinks; positions now start at 0,
        # as they did when vLLM sampled the turn.
        import torch.nn.functional as F
        untrimmed = trainer._get_per_token_logps_and_entropies

        def trimmed(model, input_ids, attention_mask, logits_to_keep, batch_size=None, compute_entropy=False, **kw):
            if any(v is not None for k, v in kw.items() if k != "compute_aux_loss"):  # images, sampling masks: as TRL does
                return untrimmed(model, input_ids, attention_mask, logits_to_keep, batch_size, compute_entropy, **kw)
            width, p = input_ids.size(1), input_ids.size(1) - logits_to_keep
            lps, ents, auxs = [], [], []
            for i in range(input_ids.size(0)):
                nz = attention_mask[i].nonzero()
                s = min(int(nz[0]), p) if len(nz) else 0
                e = max(int(nz[-1]) + 1 if len(nz) else width, p + 1)
                lp, ent, aux = untrimmed(model, input_ids[i:i + 1, s:e], attention_mask[i:i + 1, s:e], e - p, 1,
                                         compute_entropy, **kw)
                lps.append(F.pad(lp, (0, width - e)))
                if ent is not None:
                    ents.append(F.pad(ent, (0, width - e)))
                if aux is not None:
                    auxs.append(aux)
            return (torch.cat(lps), torch.cat(ents) if ents else None, torch.stack(auxs).mean() if auxs else None)
        trainer._get_per_token_logps_and_entropies = trimmed
    if a.profile:
        passes = []
        orig = trainer._get_per_token_logps_and_entropies

        def timed(*args, **kw):
            torch.cuda.synchronize()
            t0 = time.time()
            res = orig(*args, **kw)
            torch.cuda.synchronize()
            ids = args[1] if len(args) > 1 else kw.get("input_ids")
            mask = args[2] if len(args) > 2 else kw.get("attention_mask")
            passes.append((torch.is_grad_enabled(), tuple(ids.shape), time.time() - t0, int(mask.sum())))
            return res
        trainer._get_per_token_logps_and_entropies = timed

        class Prof(TrainerCallback):
            def on_step_begin(self, args, state, control, **kw):
                self.t0 = time.time()

            def on_step_end(self, args, state, control, **kw):
                tot = time.time() - self.t0
                for grad in (False, True):
                    ps = [p for p in passes if p[0] == grad]
                    toks = sum(s[0] * s[1] for _, s, _, _ in ps)
                    real = sum(r for *_, r in ps)
                    sec = sum(x for _, _, x, _ in ps)
                    print(f"PROFILE {'train fwd (grad)' if grad else 'no-grad logp'}: {len(ps)} passes, {toks} tokens "
                          f"as passed in, {real} unmasked ({100 * real / max(toks, 1):.0f}%), {sec:.0f} s, "
                          f"{real / max(sec, 1e-9):.0f} real tok/s, shapes {sorted({s for _, s, _, _ in ps})[:6]}", flush=True)
                print(f"PROFILE step wall {tot:.0f} s (rest = backward + optimizer + overhead); peak GPU "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        trainer.add_callback(Prof())
    try:
        trainer.train()
    except AuditDone:
        print(f"audit only: rows written to {run / 'rows.jsonl'}; no update made", flush=True)
    finally:
        mirror(run)
        # leave the GPU serving: the last adapter if training got that far, else the base model
        trainer.model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        last = sorted((run / "adapters").glob("step_*"))[-1]
        subprocess.run(VLLM_CTL + ["start", f"{last.name}={last}"])
        (run / "DONE").write_text(f"{time.strftime('%FT%TZ', time.gmtime())} last adapter {last.name}\n")
        mirror(run)
        print("done; vLLM restarted with", last.name, flush=True)


if __name__ == "__main__":
    main()
