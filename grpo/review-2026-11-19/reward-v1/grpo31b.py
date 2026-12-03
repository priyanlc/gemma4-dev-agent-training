"""GRPO on Gemma 4 31B, headless, for a single-GPU RunPod pod (RTX PRO 6000 96 GB now; a larger GPU later).

Same algorithm and glue as the 12B Spark pilot (../pilot/grpo_pilot_spark.ipynb, grpo_pilot.py, episodes.py,
../rewards): Dr. GRPO, no KL, one gradient step per rollout batch, sequence-mask IS against the sampler's log-probs,
G episodes per task, K turns per episode as rows, LoRA r16 / alpha 8.  What differs on RunPod:

  * Rollouts run on the CPU node (harness, factory snapshots, subprocess sandboxes): this script rsyncs the step's
    bundle there, runs cpu_rollouts.sh over SSH and rsyncs the episodes back.
  * Trainer and sampler take turns on the GPU: before each rollout phase the policy moves to CPU RAM and vLLM is
    started with the current adapter (vllm_ctl.sh); after it vLLM is stopped and the policy moves back.
  * LR 2e-5 constant by default (wiki grpo-learning-rate.md: 1e-5 at alpha 8 is 2.5e-6 in the alpha-32 units behind
    the published LoRA LRs); the 1119b relaunch uses 4e-5 after the AE Studio 31B evidence. No warm-up: with
    warm-up the first step trains at LR 0.
  * Stops after --max-steps or --max-hours, whichever comes first; every step's adapter is kept.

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
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "pilot"), str(CODE / "rewards")]

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoTokenizer, CompressedTensorsConfig, TrainerCallback  # noqa: E402
from trl import GRPOConfig  # noqa: E402

from episodes import load_tasks  # noqa: E402
from kl_probe import KLProbe  # noqa: E402
from grpo_pilot import REWARD_FUNCS, REWARD_WEIGHTS, PilotConfig, make_rollout_func, make_trainer_class  # noqa: E402

MODEL_DIR = Path("/opt/policy/models/gemma-4-31b-it-qat-w4a16-ct")
LOCAL = Path("/opt/grpo")
PERSIST = Path("/workspace/grpo")
BASE_BUNDLE = PERSIST / "bundles/shell36-S1"
S1_SHA = "15dfe50d"
VLLM_CTL = ["bash", str(CODE / "runpod/vllm_ctl.sh")]
CPU = {"host": "root@CPU_NODE_HOST", "port": "43913", "key": "/root/.ssh/id_ed25519_cpunode", "work": "/workspace/gemma4"}
ROOTS = {"iter1": "data/factory/iter1", "iter3": "data/factory/iter3"}   # factory roots on the CPU node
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="grpo31b-" + time.strftime("%m%d-%H%M"))
    ap.add_argument("--train-ids", default=str(PERSIST / "ids/train31b.txt"))
    ap.add_argument("--tasks-per-step", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=8, help="G, episodes per task")
    ap.add_argument("--turns", type=int, default=2, help="K, turns per episode as rows")
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--max-hours", type=float, default=24.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=0,
                    help="linear warm-up steps; HF's schedule gives the first optimizer step LR 0 whenever this is > 0 "
                         "(grpo31b-pilot-1119 lost step 1 to it), and a fresh LoRA (B = 0) needs none")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-minutes", type=float, default=8.0)
    ap.add_argument("--smoke", action="store_true", help="1 task x 2 episodes, 1 step")
    ap.add_argument("--no-efficiency", action="store_true", help="efficiency reward 0 for all (runs before 1119)")
    ap.add_argument("--lora-targets", choices=sorted(LORA_TARGETS), default="mlp")
    ap.add_argument("--probe", default=str(PERSIST / "probe/probe31b.jsonl"),
                    help="fixed KL probe (kl_probe.py build); '' or a missing file disables it")
    a = ap.parse_args()
    if a.smoke:
        a.run_name, a.tasks_per_step, a.episodes, a.max_steps, a.concurrency, a.warmup = \
            "smoke-" + time.strftime("%m%d-%H%M"), 1, 2, 1, 2, 0

    run = LOCAL / "runs" / a.run_name
    (run / "adapters").mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(a), indent=1))
    t_start = time.time()

    sp = (BASE_BUNDLE / "prompts/system.md").read_bytes()
    assert hashlib.sha256(sp).hexdigest().startswith(S1_SHA), "base bundle is not S1"
    report_to = "wandb" if wandb_key_present() else "none"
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
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map="cuda", quantization_config=CompressedTensorsConfig(run_compressed=False))
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=8, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS[a.lora_targets]))
    model.print_trainable_parameters()
    print(f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated after load ({time.time() - t_start:.0f} s)", flush=True)

    cfg = PilotConfig(work=LOCAL, run=run, base_bundle=BASE_BUNDLE, factory_root=PERSIST / "data/factory/iter1",
                      episodes_per_task=a.episodes, turns_per_episode=a.turns, temperature=1.0,
                      max_minutes=a.max_minutes, concurrency=a.concurrency, efficiency=not a.no_efficiency)
    cfg.tasks = tasks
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
        rc = subprocess.run(ssh_cmd() + [f"bash {CPU['work']}/cpu_rollouts.sh {rout} {rbundle} {cfg.concurrency} "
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
        (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"rollouts {out.name}: {len(rows)} episodes, {sum(bool(r.get('resolved')) for r in rows)} resolved, "
              f"rc {rc}", flush=True)
        if not rows:
            raise RuntimeError(f"no episodes came back for {out.name} (rc {rc})")
        return rows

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
                run_probe(probe.start, model)
                print(f"KL probe: base cached ({time.time() - t0:.0f} s)", flush=True)
            mirror(run)
            return control

        def on_step_end(self, args, state, control, **kw):
            k = state.global_step
            model.save_pretrained(str(run / "adapters" / f"step_{k:03d}"))
            cfg.adapter = f"step_{k:03d}"
            if probe and probe.base is not None:  # before this step's log, so it lands on the same train_log line
                res = run_probe(probe.measure, model)
                for key, v in (res or {}).items():
                    trainer._metrics["train"][key].append(v)
                if res:
                    print(f"step {k} probe: " + ", ".join(f"{x.split('/')[1]} {v:.4g}" for x, v in res.items()), flush=True)
            mirror(run)
            hours = (time.time() - t_start) / 3600
            if hours >= a.max_hours:
                print(f"stopping after step {k}: {hours:.1f} h >= --max-hours {a.max_hours}", flush=True)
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
        loss_type="dr_grpo", scale_rewards=False, beta=0.0, epsilon=0.2, epsilon_high=0.28,
        learning_rate=a.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=a.warmup, max_grad_norm=1.0,
        temperature=1.0, top_p=1.0,
        vllm_importance_sampling_mode="sequence_mask", vllm_importance_sampling_clip_max=3.0,
        reward_weights=REWARD_WEIGHTS, mask_truncated_completions=False,
        max_completion_length=4096, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, bf16=True,
        logging_steps=1, save_strategy="no", remove_unused_columns=False, seed=0,
    )
    Trainer = make_trainer_class()
    trainer = Trainer(model=model, processing_class=tokenizer, reward_funcs=REWARD_FUNCS, args=args,
                      train_dataset=train_ds, rollout_func=make_rollout_func(cfg))
    trainer.add_callback(Persist())
    try:
        trainer.train()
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
