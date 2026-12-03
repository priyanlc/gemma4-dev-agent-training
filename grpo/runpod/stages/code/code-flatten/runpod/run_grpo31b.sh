#!/bin/bash
# Launch grpo31b.py on the GPU pod in the background.  Arguments pass through (e.g. --smoke, --max-hours 24).
# Log /workspace/grpo/logs/grpo31b.log (appended), flag /workspace/grpo/logs/grpo31b.done with the exit code.
# The trainer venv lives on local disk: after a pod restart rebuild it with  bash /workspace/grpo/build-train-venv.sh
# and recreate the GPU->CPU SSH key (/root/.ssh/id_ed25519_cpunode, public key in the CPU node's authorized_keys).
set -u
L=/workspace/grpo/logs; mkdir -p "$L"; rm -f "$L/grpo31b.done"
# VLLM_GENERATION_CONFIG=vllm: /workspace/policy/serve.sh then starts vLLM with --generation-config vllm, so rollouts sample
# from the full distribution at T 1.0 / top_p 1.0 (without it vLLM silently adds the model's top_k 64). From the run after 1119b.
export VLLM_GENERATION_CONFIG=vllm PYTHONUNBUFFERED=1 TRL_EXPERIMENTAL_SILENCE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_DIR=/opt/grpo
nohup setsid bash -c "/opt/grpo/train-venv/bin/python /workspace/grpo/code/runpod/grpo31b.py $* >> $L/grpo31b.log 2>&1; \
  echo exit=\$? > $L/grpo31b.done" </dev/null >/dev/null 2>&1 &
echo "started grpo31b $*  (log $L/grpo31b.log)"
