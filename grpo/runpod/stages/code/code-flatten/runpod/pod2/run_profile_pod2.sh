#!/bin/bash
# Pod 2 only: replay the saved step-3 rollouts of RTX6000-pilot-grpo31b-1119c through one training step under timers.
#   A: the running pilot's settings (LR 1.2e-4, constant, clip 1.0, beta 0)
#   B: smoke of the Google configuration (3e-6, cosine, clip 0.5, beta 0.02): KL logged, no ref/ in the saved adapter
# Uses the isolated copy /workspace/grpo/code-profile (its vllm_ctl.sh logs to vllm-pod2.log); pod 1's code is untouched.
set -u
C=/workspace/grpo/code-profile/runpod; L=/workspace/grpo/logs; R=/workspace/grpo/replay/1119c-step003
export PYTHONUNBUFFERED=1 TRL_EXPERIMENTAL_SILENCE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_DIR=/opt/grpo WANDB_MODE=disabled
PY=/opt/grpo/train-venv/bin/python
echo "=== $(date -u +%FT%TZ) A: 1.2e-4"
$PY $C/grpo31b.py --replay $R --profile --tasks-per-step 1 --episodes 4 --lr 1.2e-4 --lora-targets mlp; echo "A exit=$?"
sleep 70  # replay run names have minute resolution
echo "=== $(date -u +%FT%TZ) B: google config"
$PY $C/grpo31b.py --replay $R --profile --tasks-per-step 1 --episodes 4 --lr 3e-6 --scheduler cosine --warmup 1 \
    --max-grad-norm 0.5 --beta 0.02 --lora-targets mlp; echo "B exit=$?"
for d in $(ls -dt /opt/grpo/runs/replay-* | head -2); do echo "$d: $(ls $d/adapters/step_001)"; tail -1 $d/train_log.jsonl; done
echo "=== $(date -u +%FT%TZ) C: fidelity of the 1119c step-4 adapter (log fidelity-1119c.log)"
OUT=/workspace/grpo/fidelity-1119c bash $C/run_fidelity.sh; echo "C exit=$?"
grep "^| " /workspace/grpo/fidelity-1119c/report.md
echo "=== $(date -u +%FT%TZ) end"
