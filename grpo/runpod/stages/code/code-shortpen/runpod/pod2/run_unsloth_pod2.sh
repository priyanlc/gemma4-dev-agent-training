#!/bin/bash
# Pod 2 only: the same step-3 replay as run_profile_pod2.sh part A (1.2e-4, 1 task x 4 episodes, profiled), through
# Unsloth instead of plain TRL/PEFT, so step time and peak memory compare directly with the TRL profile.
#   D: --unsloth bf16  (16-bit LoRA on the dequantised checkpoint, the TRL trainer's weights)
#   E: --unsloth int4  (LoRA on the W4A16 checkpoint kept packed)
# Code: /workspace/grpo/code-unsloth (its own copy; vllm_ctl.sh logs to vllm-pod2.log). Venv: /opt/unsloth-venv.
set -u
C=/workspace/grpo/code-unsloth/runpod; R=/workspace/grpo/replay/1119c-step003
export PYTHONUNBUFFERED=1 TRL_EXPERIMENTAL_SILENCE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_DIR=/opt/grpo WANDB_MODE=disabled UNSLOTH_DISABLE_STATISTICS=1
# the --trim-padding test moved to the Spark (user, 20 Nov)
PY=/opt/unsloth-venv/bin/python
for mode in bf16 int4; do
  echo "=== $(date -u +%FT%TZ) unsloth $mode"
  $PY $C/grpo31b.py --replay $R --profile --tasks-per-step 1 --episodes 4 --lr 1.2e-4 --lora-targets mlp --unsloth $mode
  echo "unsloth $mode exit=$?"
  d=$(ls -dt /opt/grpo/runs/replay-* | head -1); echo "$d: $(ls $d/adapters/step_001 2>&1 | tr '\n' ' ')"; tail -1 $d/train_log.jsonl
  sleep 70
done
echo "=== $(date -u +%FT%TZ) end"
