#!/usr/bin/env bash
# Serve the QAT 31B through the scorer's vLLM with LoRA enabled; flags mirror adk_submission VllmServer.build_cmd.
set -euo pipefail
[ -f /workspace/policy/env ] && . /workspace/policy/env   # API_KEY, TP, LORA_MODULES... when the template did not set them
LOCAL=${POLICY_LOCAL:-/opt/policy}
VENV=${VENV:-$LOCAL/venv}
MODEL_ID=${MODEL_ID:-google/gemma-4-31b-it-qat-w4a16-ct}
ALIAS=${MODEL_ID##*/}
MODEL_DIR=${MODEL_LOCAL:-$LOCAL/models/$ALIAS}
[ -f "$MODEL_DIR/config.json" ] || MODEL_DIR=/workspace/models/$ALIAS
TP=${TP:-$(nvidia-smi -L | wc -l)}
export VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENGINE_READY_TIMEOUT_S=1200 \
       TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_DEBUG=WARN
ARGS=(--model "$MODEL_DIR" --served-model-name "$ALIAS" --host 0.0.0.0 --port "${PORT:-8000}"
      --max-model-len 32768 --dtype auto --gpu-memory-utilization "${GPU_MEM:-0.90}"
      --tensor-parallel-size "$TP" --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4
      --reasoning-config '{"reasoning_start_str": "<|channel>", "reasoning_end_str": "<channel|>"}'
      --enable-lora --max-loras "${MAX_LORAS:-2}" --max-lora-rank "${MAX_LORA_RANK:-32}"
      --max-num-seqs "${MAX_NUM_SEQS:-32}")
[ -n "${API_KEY:-}" ] && ARGS+=(--api-key "$API_KEY")
[ -n "${LORA_MODULES:-}" ] && ARGS+=(--lora-modules $LORA_MODULES)
echo "=== vllm ${ARGS[*]}" | tee -a /workspace/policy/logs/serve.log
exec "$VENV/bin/python" -m vllm.entrypoints.openai.api_server "${ARGS[@]}" 2>&1 | tee -a /workspace/policy/logs/serve.log
