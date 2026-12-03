#!/bin/bash
# End-to-end test of reward v3s (22 Nov) on pod 1 after 1121a is paused: one training step on the saved 1121a rollouts
# step009 (3 tasks x 8 episodes x 2 rows) from 1121a step_010, with 1122a's settings (row cap 18k). No vLLM, CPU node
# or probe (--replay). Code: the isolated copy /workspace/grpo/code-1122a. Log /workspace/grpo/logs/replay-v3s.log,
# flag /workspace/grpo/logs/replay-v3s.done with the exit code.
set -u
L=/workspace/grpo/logs
R=RTX6000-pilot-grpo31b-1121a
rm -f "$L/replay-v3s.done"
export PYTHONUNBUFFERED=1 TRL_EXPERIMENTAL_SILENCE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_DIR=/opt/grpo
nohup setsid bash -c "/opt/grpo/train-venv/bin/python /workspace/grpo/code-1122a/runpod/grpo31b.py \
  --replay /opt/grpo/runs/$R/rollouts/step009 --reward v3s --token-budget 15500 \
  --bundle shell36-S1-9min-t6144 --tasks-per-step 3 --episodes 8 --lr 2.5e-4 --warmup 0 --max-grad-norm 0.03 \
  --lora-targets mlp --trim-padding --init-adapter /workspace/grpo/runs/$R/adapters/step_010 \
  --is-mode sequence_truncate --is-clip-min 0.33 --max-row-tokens 18000 \
  >> $L/replay-v3s.log 2>&1; echo exit=\$? > $L/replay-v3s.done" </dev/null >/dev/null 2>&1 &
echo "started replay-v3s (log $L/replay-v3s.log)"
