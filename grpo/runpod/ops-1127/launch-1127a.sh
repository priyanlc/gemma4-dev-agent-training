#!/bin/bash
# 27 Nov 2026: launch run 1127a from 1126b step_001 with the thinking-free speed term (code-thinkfree,
# --speed-action-budget) and the short penalty on non-thinking tokens (user, 27 Nov). Runs on pod 1.
set -u
NEW=RTX6000-pilot-grpo31b-1127a; INIT=/workspace/grpo/runs/RTX6000-pilot-grpo31b-1126b/adapters/step_001
[ -e /opt/grpo/runs/$NEW ] && { echo "FAILED $NEW exists"; exit 1; }
[ -s $INIT/adapter_model.safetensors ] || { echo "FAILED no init adapter"; exit 1; }
[ "$(pgrep -fc 'grpo31b.py --rollout-pod2')" = 0 ] || { echo "FAILED a trainer is running"; exit 1; }
bash /workspace/grpo/code-thinkfree/runpod/pod2/run_grpo31b_2pod.sh --run-name $NEW \
  --bundle shell36-S1-9min-t6144 --train-ids /workspace/grpo/ids/train31b_next_drop21.txt --step-offset 0 \
  --reward v3s --speed-weight 0.10 --speed-knee 3500 --speed-floor 1000 1350 --speed-action-budget 5500 --short-penalty 0.05 \
  --flatten-all-fail --mask-capped --token-budget 15500 --max-row-tokens 18000 \
  --init-adapter $INIT \
  --tasks-per-step 12 --episodes 8 --lr 2.5e-4 --warmup 0 --scheduler constant --max-grad-norm 0.1 --lora-targets mlp \
  --is-mode sequence_truncate --is-clip-min 0.33 --concurrency 16 --max-minutes 18 \
  --cpu-script cpu_rollouts_pod2_1125.sh --trim-padding --profile --max-hours 1000 --max-steps 44
