# SFT round 3: training configuration (shell36-8min, run r3)

Training started 2026-11-17 01:08 UTC on the RunPod H200. This file records what was trained, on what data and with
which settings, so the run can be reproduced and the exam result read against it. Results go in a later section.

## Policy and rollouts

| Item | Value |
|---|---|
| Bundle | `shell36-8min`: one LlmAgent, tools `run_command` + `submit_patch`; `eval_config`: 8 min, 36 tool calls, 72 turns, 240 s command timeout |
| Base model | `gemma-4-31b-it-qat-w4a16-ct`, served by vLLM 0.19.1 on the H200 (scorer flags, gemma4 tool and reasoning parsers) |
| Rollout sampling | temperature 0.7, top_p 0.95 (bundle values otherwise: `max_output_tokens` 8192, `thinking_budget` 2048, `include_thoughts` true) |
| Rollout cap | 20 minutes per session, sandbox `subprocess` on the 32-vCPU CPU node |
| Runs | `results/full-shell36` (322 train tasks x seeds 1 2 = 644 sessions, 199 passing) and `results/pilot2-shell36` (100 pilot tasks x seeds 1 2 = 200 sessions, 56 passing) |
| Task pools | factory iter1 + iter3 **train** splits; issue >= 150 characters, 1-200 core `.py` lines changed (`pick_pilot.py`, `pick_full.py`) |
| Logging | `factory/rollout.py` (md5 `d7db4acf`) logs every model call with vLLM's exact `prompt_token_ids` and generated `token_ids` (`llm_calls.jsonl.gz`) |

## Data (`data/r3-final` on the CPU node)

Built by `factory/build_sft_ids.py` (md5 `efc4741f`) from the served token ids, so no chat template is re-rendered.

```
build_sft_ids.py --runs results/full-shell36/iter1 results/full-shell36/iter3 results/pilot2-shell36/iter1 results/pilot2-shell36/iter3 \
  --tokenizer tmp-served/tokenizer.json --out data/r3-final --pattern data/r3-pattern.jsonl \
  --regress results/full-shell36/regress.jsonl --regress results/pilot2-shell36/regress.jsonl --require-regress-check
```
Defaults in force: `--per-task 2 --max-calls 36 --thinking-budget 2048 --cutoff-margin 32 --max-len 16384 --max-tree-len 32768`.

| Filter or step | Effect |
|---|---|
| Passing sessions | 255 of 844 |
| Dropped: stray repro or scratch file in the patch | 17 |
| Dropped: regression (other test files fail with the agent's patch, `regress_check.py`) | 9 |
| Dropped: more than 36 tool calls | 8 |
| Dropped: regression check incomplete (gold run did not finish) | 2 |
| Cut after the first `submit_patch` (change 6) | 310 calls removed |
| Compaction summary calls (not trained) | 136 |
| Masked calls (length cut-off, thought at the budget, unclosed thought): context only | 63 |
| Per-task cap 2, ranked check-fail -> edit -> check-pass -> submit first, then fewest tool calls | 219 episodes kept, 131 tasks |
| Separate rows (reference layout) | 4,528 rows, 37.7M tokens, 1.15M labelled |
| **Tree rows (trained layout)** | **344 trees, 5.23M tokens**, `rows_tree.jsonl` sha256 `3ec245e70180bf68` |
| `check_rows.py` | 4,528 / 4,528 spans well formed; 11 empty thoughts; 0 stray markers; 12 rows over 16k tokens |

## Training

```
train_lora.py --sft /workspace/r3/data/final/rows_tree.jsonl --base /opt/policy/models/gemma-4-31b-it-qat-w4a16-ct \
  --out /workspace/r3/adapters/r3 --r 16 --alpha 8 --lr 1e-4 --epochs 2 --accum 4 \
  --max-len 32768 --eval-tasks 15 --eval-every 39 --save-every 20
```

| Setting | Value |
|---|---|
| Hardware | 1 x NVIDIA H200 (143 GB), driver 595.91.07 |
| Software | `/opt/policy/train-venv`: torch 2.9.1+cu128, transformers 5.13.1, peft 0.21.3, compressed-tensors 0.15.0.1, no torchao |
| Trainer | `factory/train_lora.py` md5 `23cd7089` (tree rows, `--eval-tasks`, `--eval-every`, per-epoch saves) |
| Base weights | the served W4A16 QAT checkpoint, dequantised to bf16 at load (`run_compressed=False`) |
| LoRA | r 16, alpha 8 (scale 0.5), dropout 0, all seven projections of the language model (`q k v o gate up down`), 122.4M trainable parameters; adapter weights float32 |
| Optimiser | AdamW, betas 0.9 / 0.999, weight decay 0, lr 1e-4, 3% linear warm-up, cosine decay to 0, gradient clip 1.0 |
| Batch | micro-batch 1 tree, 4 trees per optimiser step (about 50 replies per step) |
| Length | trees up to 32,768 tokens (largest 26.0k), none dropped |
| Steps | 152 in total: 75 per pass (302 trees / 4), so step 152 is one step into a third pass at lr 4.5e-8 (no effect) |
| Attention | SDPA default dispatch (efficient kernel), sliding window 1,024 |
| Loss | cross-entropy on reply tokens only (each branch's first token predicted from the last prompt token), final logit soft-capping as in the model, gradient checkpointing (non-reentrant) |
| Held back | 15 whole tasks (42 trees), never trained; loss before, every 39 steps, and after |
| Saved | `epoch1/` after pass 1; final adapter after pass 2; checkpoint every 20 steps |
| Smoke test | 1 step on the 4 largest trees (25.1k-26.0k tokens): passed |

Held-back tasks (`eval_tasks.txt`): Nicoretti__crc-153, adbar__simplemma-150, burnash__gspread-1377,
googlefonts__glyphsLib-1020, konradhalas__dacite-274, marshmallow-code__flask-smorest-561, mkdocs__mkdocs-3700,
projectmesa__mesa-2394, scipp__plopp-445, spdx__tools-python-746, stephenhillier__starlette_exporter-92,
tobymao__sqlglot-4093, tobymao__sqlglot-4263, wemake-services__wemake-python-styleguide-3233, wtbarnes__fiasco-316.

## Why trees with the default kernel

Each episode's prompts are exact prefixes of the next until a compaction, so one trunk per run of calls carries every
reply as a branch that sees only its own prompt (positions `start + j`, explicit full and sliding-window masks).
That is 7.2x fewer tokens than one row per call. Checks on 16-17 Nov (`tree_equiv.py`, `tree_diag*.py`):

- Losses of trees and separate rows agree (episode totals within 0.25%); a deliberately shifted mask is caught (loss off 136%).
- Gradients were judged by finite differences along each method's own direction (real slope vs the claimed norm),
  because bf16 rounding makes the loss jitter about 1% under tiny LoRA nudges and even exact methods disagree in cosine.
- On the H200 the default kernel gives the same quality in both layouts: a whole 12-call episode claims 275 (rows) and
  272 (tree) and delivers a real slope of about 100-110 in both. MATH and eager attention break at some lengths.
- On the DGX Spark (GB10) the default kernel with tree masks is broken (claimed 7,905, real slope about 27), so trees
  are not used there.

## Downstream (chained)

1. Install `epoch1` as `r3-e1` and the final adapter as `r3-e2` in `/opt/policy/adapters` and `/workspace/adapters`;
   serving config backed up to `/workspace/policy/env.bak-r3`; vLLM restarted with both adapters.
2. Gate A exam (`run-exam-r3.sh`, CPU node): base `shell36-8min` vs `r3-e1` vs `r3-e2`, side by side, on the factory
   **held-out** tasks (iter1: 75 tasks from 51 repos; iter3: 70 tasks from 42 repos; no repo shared with training),
   seeds 1 and 2, bundle sampling (temperature 0.2), 8-minute cap, concurrency 6 per arm; `results/exam-r3/`.
   Adopt an adapter only if it solves more tasks than the base on these paired outcomes without slowing tasks.

## Results

### Training (17 Nov, 01:08-09:41 UTC, 8.5 h)

Speed about 3.2 minutes per step (about 300 tokens/s on trees; the 580 tokens/s estimate came from short separate rows).
GPU 100%, about 125 GB in use, no errors.

| Step | Held-back loss (15 tasks, 42 trees) | Training loss (step, noisy at 4 trees) |
|---|---|---|
| 0 | 0.1116 | |
| 39 | 0.1010 | 0.099 (step 40) |
| 78 (just after pass 1) | 0.1010 | 0.096 (step 75) |
| 117 | 0.1013 | 0.091 (step 115) |
| 152 (end) | 0.1012 | 0.105 (step 150) |

All of the held-back gain (-9.4%) came in the first 39 steps; pass 2 lowered the training loss a little (mostly 0.085-0.10
against 0.095-0.12 in pass 1) without moving the held-back loss either way.

Adapters: `r3-e1` = `epoch1/` (saved at step 75), `r3-e2` = final adapter (step 152). Both 489,840,816 bytes, 0 keys
without the `language_model.` prefix. md5 of `adapter_model.safetensors`: r3-e1 `139fa7fe20d4ee7816f4abb10eeeaf4a`,
r3-e2 `97915f0a835700bacd25e87221799163`. vLLM on the H200 served both at 09:44; the relay copied them into the exam
bundles at 09:51; the exam started at 09:52.

### Spark screen of r3-e1 (disc40 x seeds 1 2)

Started 08:17 UTC on a LoRA-enabled Spark vLLM (`vllm-gemma4-r3e1`), paired against the 16 Nov `shell36-8min` screen
(64/80). Followed by a serving-speed benchmark (base server vs LoRA server without adapter vs `r3-e1`). Results to come.

### Exam

(to be filled in: base vs r3-e1 vs r3-e2 on the 145 held-out tasks x 2 seeds)
