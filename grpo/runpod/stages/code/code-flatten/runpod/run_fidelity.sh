#!/bin/bash
# vLLM-vs-PEFT LoRA fidelity test (lora_fidelity.py) on a GPU pod (>= 80 GB) with the shared network volume at
# /workspace.  Inputs were prepared on the 31B GRPO pod (19 Nov): /workspace/grpo/fidelity/{seqs.jsonl,
# adapters.json,adapters/}.  Needs /opt/policy/venv (vLLM 0.19.1, built by /workspace/policy/boot.sh) and
# /opt/grpo/train-venv (bash /workspace/grpo/build-train-venv.sh).  Stops any vLLM server first, leaves the GPU idle.
#   nohup setsid bash /workspace/grpo/code/runpod/run_fidelity.sh </dev/null >/dev/null 2>&1 &
#   -> log /workspace/grpo/logs/fidelity.log, report /workspace/grpo/fidelity/report.md, flag logs/fidelity.done
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-/workspace/grpo/fidelity}
MODEL=${MODEL:-/opt/policy/models/gemma-4-31b-it-qat-w4a16-ct}
[ -f "$MODEL/config.json" ] || MODEL=/workspace/models/gemma-4-31b-it-qat-w4a16-ct
LOG=/workspace/grpo/logs/fidelity.log
exec >>"$LOG" 2>&1
echo "=== $(date -u +%FT%TZ) fidelity on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), model $MODEL"
bash "$HERE/vllm_ctl.sh" stop
export VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /opt
/opt/policy/venv/bin/python "$HERE/lora_fidelity.py" vllm --out "$OUT" --model "$MODEL" || echo "vllm phase failed"
/opt/grpo/train-venv/bin/python "$HERE/lora_fidelity.py" peft --out "$OUT" --model "$MODEL" || echo "peft phase failed"
python3 "$HERE/lora_fidelity.py" report --out "$OUT"
date -u +%FT%TZ > /workspace/grpo/logs/fidelity.done
