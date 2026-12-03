# gemma4-dev-agent-training

Adapter training for a Gemma 4 31B coding agent (Kaggle Gemma 4 Developer Agent competition): rejection-sampled SFT
and GRPO with LoRA, the rollout and dataset tooling they use, and the RunPod scripts that ran them.

Split on 2026-12-01 from `autoresearch-agent-config`, now [`priyanlc/gemma4-dev-agent-prompt-tuning`](https://github.com/priyanlc/gemma4-dev-agent-prompt-tuning)
(the former `grpo` branch). Prompt and bundle tuning stays there. This public copy is a snapshot of the code as of
2026-12-03, without the development history.

## Layout

| Path | Contents |
|---|---|
| `grpo/` | GRPO trainer (`grpo/runpod/grpo31b.py`), reward, pilot, pools, held-out evaluation, reward reviews |
| `grpo/runpod/stages/` | The eight adapter stages as rerunnable units: recorded `args/<run>.args.json`, per-stage code copies, `launch_stage.py` (prints the trainer flags of one stage), README |
| `factory/` | Task conversion, soundness checks, rollouts, SFT dataset builders (`build_sft.py`, `build_sft_ids.py`), `train_lora.py`, regression checks, trace analysis |
| `runpod/` | Pod boot and vLLM serve scripts; `runpod/cpu-node/` sandbox-node run scripts |
| `program-train.md` | Operating contract of the training loop |
| `docs/sft-r3-training.md` | SFT round 3 training notes |

Adapter lineage: base → 1120b s24 → 1121a s10 → 1122a s07 → 1123a s11 → 1125a s16 → 1126a s07 → 1126b s01 → 1127a.
LoRA r16 alpha 8 on the MLP projections, Dr GRPO in TRL 1.18.1, beta 0.

## Host placeholders

The pods used for training no longer exist. Their addresses were replaced throughout this repository's history with
`CPU_NODE_HOST` (sandbox CPU node) and `GPU_POD_HOST` (training/serving GPU pod); set your own hosts there before
running. No keys or credentials are stored here.

## Branches

- `main`: the state of the former `grpo` branch.
- `fix/turn-end-target`: `train_lora.py` ends tool-call turns with `<|tool_response>`, not `<turn|>`.

## Licensing

Apache 2.0 (see `LICENSE` and `NOTICE`). Competition data, harness wheels and traces are not included.
