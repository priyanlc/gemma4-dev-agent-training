"""Write grpo_pilot_spark.ipynb (next to this file) from the cell sources below.

Layout follows the CoNLL GRPO notebook (github.com/priyanlc/llm-finetuning-grpo, IL_CoNLL_grpo_IL_v0.2): config,
prompt, dataset, model + LoRA, reward functions, GRPOConfig, GRPOTrainer, pre/post evaluation.  The heavy code is in
episodes.py and grpo_pilot.py.  Plan: https://claude.ai/artifact/D1sL59VdgCfU98XfwTL3NJ
Usage: python3 build_notebook.py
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
# GRPO pilot on the DGX Spark: Gemma 4 12B, slim prompt S1

Teach the agent the rules removed from the shell36 prompt (no test-file edits, no full-suite runs, no scratch files,
check after editing, ...) through rewards instead of instructions.  One sample is a whole agent episode in the
competition harness: up to 36 tool calls in an arm64 sandbox, sampled by vLLM from the W4A16 checkpoint with the
current LoRA, graded with the scorer's rules and scored by the detectors in `../rewards`.

Plan and gates: [GRPO Pilot Notebook Plan (Spark)](https://claude.ai/artifact/D1sL59VdgCfU98XfwTL3NJ).
Runs inside the `gemma4-grpo:trl1.18.1` container (see `start_jupyter.sh`), with vLLM in its own container.
""")

md("## 1. Versions")
code("""
import importlib, json, os, sys, time
from pathlib import Path

PINS = {"trl": "1.18.1", "transformers": "5.13.1", "peft": "0.21.3"}
for m in ["torch", "transformers", "peft", "trl", "accelerate", "datasets", "wandb", "compressed_tensors"]:
    v = getattr(importlib.import_module(m), "__version__", "?")
    print(f"{m:20s} {v}")
    assert m not in PINS or v == PINS[m], f"{m} {v} != pinned {PINS[m]}"
""")

md("## 2. Logins\nwandb reads its key from `WANDB_API_KEY` or from `~/.netrc` (written once by `wandb login`); nothing is typed into the notebook. The run URL is written to `<run>/wandb_url.txt` and `~/gemma4/logs/grpo-pilot.wandb_url` when training starts.")
code("""
import netrc
from urllib.parse import urlparse
def _wandb_key_present():
    # wandb >= 0.31 logs in to api.forge.coreweave.com by default (older versions: api.wandb.ai)
    if os.environ.get("WANDB_API_KEY"):
        return True
    hosts = {"api.wandb.ai", "api.forge.coreweave.com", urlparse(os.environ.get("WANDB_BASE_URL", "")).hostname}
    try:
        n = netrc.netrc()
    except (FileNotFoundError, netrc.NetrcParseError):
        return False
    return any(h and n.authenticators(h) for h in hosts)
REPORT_TO = "wandb" if _wandb_key_present() else "none"
os.environ.setdefault("WANDB_PROJECT", "gemma4-grpo-pilot")
print("reporting to", REPORT_TO)
""")

md("## 3. Hardware and services")
code("""
import torch, urllib.request
print(torch.cuda.get_device_name(0), f"{torch.cuda.mem_get_info()[0] / 2**30:.0f} GiB free of {torch.cuda.mem_get_info()[1] / 2**30:.0f}")
print(urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=10).read().decode()[:200])
""")

md("## 4. Config")
code("""
WORK = Path.home() / "gemma4"
PILOT = WORK / "grpo/pilot"                       # this folder on the Spark
sys.path.insert(0, str(PILOT))
RUN_NAME = "pilot-12b-s1-" + time.strftime("%m%d-%H%M")

MODEL_DIR = WORK / "models/gemma-4-12b-it-qat-w4a16-ct"
BASE_BUNDLE = WORK / "bundles/shell36-S1-12b"     # S1 prompt sha 15dfe50d, 36 calls
FACTORY = WORK / "data/factory/iter1"
TRAIN_IDS = WORK / "grpo/ids/train32.txt"         # picked from the step-2 baseline (reward spread between seeds)
HELDOUT_IDS = WORK / "grpo/ids/heldout24.txt"

TASKS_PER_STEP = 4
NUM_GENERATIONS = 8      # episodes per task: the GRPO group
TURNS_PER_EPISODE = 2    # K agent turns per episode become loss rows
MAX_STEPS = 10
MAX_MINUTES = 30         # wall cap loosened for the Spark; the 36-call cap binds
ROLLOUT_CONCURRENCY = 8  # episodes in flight; matches vLLM --max-num-seqs 8 (serve_vllm_12b.sh; 16 made the wall cap bind)
TEMPERATURE = 1.0

LORA_R, LORA_ALPHA = 16, 8
LEARNING_RATE = 1e-5
""")

md("## 5. Prompt\nThe slim S1 system prompt is fixed for the whole run. Everything it no longer says is taught by the rewards.")
code("""
import hashlib
sp = (BASE_BUNDLE / "prompts/system.md").read_bytes()
print(sp.decode()); print("sha256", hashlib.sha256(sp).hexdigest()[:16])
assert hashlib.sha256(sp).hexdigest().startswith("15dfe50d")
""")

md("## 6. Dataset\nEach row is a task id. TRL repeats it `NUM_GENERATIONS * TURNS_PER_EPISODE` times; the rollout function turns the repeats into 8 episodes x 2 turns.")
code("""
from datasets import Dataset
train_ids = TRAIN_IDS.read_text().split()
heldout_ids = HELDOUT_IDS.read_text().split()
assert not set(train_ids) & set(heldout_ids)
train_ds = Dataset.from_list([{"prompt": t} for t in train_ids])
print(len(train_ids), "train tasks;", len(heldout_ids), "held-out tasks")
""")

md("## 7. Model and LoRA\nThe W4A16 checkpoint dequantised to bf16 (the sampler serves the same weights in 4-bit). r16, alpha 8: a sub-unit scale, as the SFT rounds learned.")
code("""
from transformers import AutoModelForImageTextToText, AutoTokenizer, CompressedTensorsConfig
from peft import LoraConfig, get_peft_model

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_DIR, dtype=torch.bfloat16, device_map="cuda", quantization_config=CompressedTensorsConfig(run_compressed=False))
model = get_peft_model(model, LoraConfig(
    r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    target_modules=r".*language_model.*\\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
model.print_trainable_parameters()
print(f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated")
""")

md("## 8. Sampler helpers\nAdapters are hot-loaded into vLLM by name. Never send `prompt_logprobs` to the sampler.")
code("""
from grpo_pilot import PilotConfig, load_adapter, unload_adapter, step_bundle
RUN = WORK / "grpo/runs" / RUN_NAME
(RUN / "adapters").mkdir(parents=True, exist_ok=True)
cfg = PilotConfig(work=WORK, run=RUN, base_bundle=BASE_BUNDLE, factory_root=FACTORY,
                  episodes_per_task=NUM_GENERATIONS, turns_per_episode=TURNS_PER_EPISODE,
                  temperature=TEMPERATURE, max_minutes=MAX_MINUTES, concurrency=ROLLOUT_CONCURRENCY)

# step_000 = the untrained LoRA (B = 0): must load, and must leave greedy output unchanged
model.save_pretrained(str(RUN / "adapters/step_000"))
load_adapter(cfg, "step_000", RUN / "adapters/step_000")
cfg.adapter = "step_000"
print(urllib.request.urlopen("http://127.0.0.1:8000/v1/models").read().decode()[:400])
""")

md("## 9. Rollout function\nRuns 8 harness episodes per task at the current adapter, grades them, runs the detectors and returns 2 turns per episode as training rows.")
code("""
from grpo_pilot import make_rollout_func
rollout_func = make_rollout_func(cfg)
""")

md("""
## 10. Reward functions

| Function | Teaches | Weight |
|---|---|---|
| `reward_pass` | solve the task (hidden tests, scorer rules) | 1.0 |
| `reward_coverage` | edit every place the fix needs (share of gold hunks; 0 if harmful) | 0.3 |
| `reward_localisation` | find the right file before editing (first edit in a gold file; 0 if harmful) | 0.2 |
| `reward_early_edit` | commit to the fix early (first successful gold-file edit by call 12, linear to 0 at call 30; 0 if harmful) | 0.1 |
| `reward_costs` | the removed prompt rules: test files, full-suite runs, pip, outside /workspace, scratch files, failed edits, empty patch, no check after the last edit, repeat submits; capped at -0.3 | 1.0 |

`R = pass + 0.3 coverage + 0.2 localisation + 0.1 early_edit - min(0.3, costs)`: a passing episode always outscores
a failing one (best failure 0.6, worst pass 0.7).
Errored episodes return `None`, which TRL leaves out of the group baseline (advantage 0).
""")
code("""
from grpo_pilot import REWARD_FUNCS, REWARD_WEIGHTS
[f.__name__ for f in REWARD_FUNCS], REWARD_WEIGHTS
""")

md("## 11. Pre-training evaluation\nThe step-2 baseline already ran the plain 12B on the held-out tasks (2 seeds, bundle sampling). Load it rather than re-run.")
code("""
from evaluate_pilot import summarise
pre = summarise(WORK / "grpo/results/base-heldout24", cfg.tasks)
pre["table"]
""")

md("## 12. GRPOConfig\nDr. GRPO (no length normalisation, no std scaling), no KL, clip-higher, one gradient step per batch, and TRL's sequence-mask importance-sampling correction against the sampler's log-probs.")
code("""
from trl import GRPOConfig
args = GRPOConfig(
    output_dir=str(RUN / "trainer"), run_name=RUN_NAME, report_to=REPORT_TO,
    num_generations=NUM_GENERATIONS * TURNS_PER_EPISODE,
    per_device_train_batch_size=TURNS_PER_EPISODE,
    gradient_accumulation_steps=TASKS_PER_STEP * NUM_GENERATIONS,
    max_steps=MAX_STEPS, num_iterations=1,
    loss_type="dr_grpo", scale_rewards=False, beta=0.0, epsilon=0.2, epsilon_high=0.28,
    learning_rate=LEARNING_RATE, lr_scheduler_type="constant", warmup_steps=0, max_grad_norm=1.0,
    temperature=TEMPERATURE, top_p=1.0,
    vllm_importance_sampling_mode="sequence_mask", vllm_importance_sampling_clip_max=3.0,
    reward_weights=REWARD_WEIGHTS, mask_truncated_completions=False,
    max_completion_length=4096, gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False}, bf16=True,
    logging_steps=1, save_strategy="no", remove_unused_columns=False, seed=0,
)
""")

md("## 13. Trainer")
code("""
from grpo_pilot import make_trainer_class, AdapterSync
PilotGRPOTrainer = make_trainer_class()
trainer = PilotGRPOTrainer(model=model, processing_class=tokenizer, reward_funcs=REWARD_FUNCS, args=args,
                           train_dataset=train_ds, rollout_func=rollout_func)
trainer.add_callback(AdapterSync(cfg, model))
""")

md("## 14. Decoded-batch check\nBefore training: one small rollout, then check that the rows decode to the logged text, that the reply tokens are the only loss positions, and how far the trainer's log-probs sit from the sampler's.")
code("""
from evaluate_pilot import check_batch
check = check_batch(trainer, cfg, train_ids[:1])
check
""")

md("## 15. Train\nAbout 10 steps. Watch `reward`, `pilot/groups_with_spread`, the `pilot/share_*` cost shares and the importance-sampling ratios.")
code("""
trainer.train()
""")

md("## 16. Post-training evaluation\nSame held-out tasks and seeds as the baseline, with the final adapter.")
code("""
from evaluate_pilot import run_eval, compare
post_dir = run_eval(cfg, heldout_ids, seeds=[1, 2], name="post-heldout24")
post = summarise(post_dir, cfg.tasks)
compare(pre, post)
""")

md("## 17. Save\nThe adapter stays local (decision 18 Nov). It is served as W4A16 + adapter, never merged.")
code("""
final = RUN / "adapters" / cfg.adapter
print("final adapter:", final)
print(sorted(p.name for p in final.iterdir()))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = HERE / "grpo_pilot_spark.ipynb"
out.write_text(json.dumps(nb, indent=1) + "\n")
print("wrote", out.name, len(cells), "cells")
