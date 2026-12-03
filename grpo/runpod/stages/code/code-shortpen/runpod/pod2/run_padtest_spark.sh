#!/bin/bash
# Padding-fix test on the DGX Spark (user, 20 Nov): profile part A's replay (1119c step 3, 1 task x 4 episodes,
# LR 1.2e-4, MLP LoRA) twice on the same hardware: U = TRL as is, T = --trim-padding. Compare step time, peak memory,
# loss and grad_norm. Image gemma4-grpo:trl1.18.1 (same TRL/PEFT/transformers pins as the pod trainer); the pod paths
# are bind-mounted from ~/gemma4/padtest so grpo31b.py runs unchanged.
set -u
B=$HOME/gemma4/padtest
run() {
  name=$1; shift
  echo "=== $(date -u +%FT%TZ) $name"
  docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --name padtest-$name \
    -v $B/workspace-grpo:/workspace/grpo -v $B/opt-grpo:/opt/grpo \
    -v $HOME/gemma4/models/gemma-4-31b-it-qat-w4a16-ct:/opt/policy/models/gemma-4-31b-it-qat-w4a16-ct:ro \
    -e PYTHONUNBUFFERED=1 -e TRL_EXPERIMENTAL_SILENCE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e WANDB_MODE=disabled -e WANDB_DIR=/opt/grpo \
    gemma4-grpo:trl1.18.1 python /workspace/grpo/code/runpod/grpo31b.py --replay /workspace/grpo/replay/1119c-step003 \
    --profile --tasks-per-step 1 --episodes 4 --lr 1.2e-4 --lora-targets mlp "$@"
  echo "$name exit=$?"
  d=$(ls -dt $B/opt-grpo/runs/replay-* | head -1); echo "$d"; tail -1 $d/train_log.jsonl
  sleep 70  # replay run names have minute resolution
}
run U
run T --trim-padding
echo "=== $(date -u +%FT%TZ) end"
