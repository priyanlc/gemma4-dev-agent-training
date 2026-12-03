#!/bin/bash
# Launch grpo31b.py --rollout-pod2 on pod 1 (1122a plan) from the isolated code copy /workspace/grpo/code-1122a, so the
# shared /workspace/grpo/code and its log/flag stay as the single-pod runs left them.  Arguments pass through.
# Log /workspace/grpo/logs/grpo31b-2pod.log (appended), flag /workspace/grpo/logs/grpo31b-2pod.done with the exit code.
# Before launching, start pod 2's vLLM for training rollouts (on pod 2):
#   VLLM_ALLOW_RUNTIME_LORA_UPDATING=True VLLM_GENERATION_CONFIG=vllm bash /workspace/grpo/code-1122a/runpod/pod2/vllm_ctl_pod2.sh start
set -u
L=/workspace/grpo/logs; mkdir -p "$L"; rm -f "$L/grpo31b-2pod.done"
export PYTHONUNBUFFERED=1 TRL_EXPERIMENTAL_SILENCE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_DIR=/opt/grpo
nohup setsid bash -c "/opt/grpo/train-venv/bin/python /workspace/grpo/code-thinkfree/runpod/grpo31b.py --rollout-pod2 $* \
  >> $L/grpo31b-2pod.log 2>&1; echo exit=\$? > $L/grpo31b-2pod.done" </dev/null >/dev/null 2>&1 &
echo "started grpo31b --rollout-pod2 $*  (log $L/grpo31b-2pod.log)"
