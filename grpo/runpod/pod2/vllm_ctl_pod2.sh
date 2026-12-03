#!/bin/bash
# vLLM control for the 31B GRPO run on the GPU pod (trainer and sampler take turns on one GPU).
#   vllm_ctl.sh stop                     stop the server and wait until it has released the GPU
#   vllm_ctl.sh start [name=path ...]    serve the 31B (serve.sh, /workspace/policy/env) with only these LoRA modules
#   vllm_ctl.sh wait [name]              block until /health answers (fails after 15 min); with a name, also check
#                                        that /v1/models lists that LoRA
# Restarting costs ~1.5 min per step (weights from local disk, compile cache warm), which avoids vLLM's sleep mode:
# its /sleep and /wake_up endpoints need VLLM_SERVER_DEV_MODE, which would expose dev endpoints on the public port.
set -u
PAT="vllm.entrypoints.openai.api_serve[r]"
LOG=/workspace/grpo/logs/vllm-pod2.log
case "${1:-}" in
  stop)
    pkill -f "$PAT"; pkill -f "policy/serve.s[h]"; pkill -f "policy/boot.s[h]"
    # the engine child can outlive the API server (20 Nov: an orphaned VLLM::EngineCore kept 85 GiB after a stop)
    pkill -f "VLLM::EngineCor[e]"
    for _ in $(seq 120); do pgrep -f "$PAT" >/dev/null || break; sleep 2; done
    pgrep -f "$PAT" >/dev/null && { pkill -9 -f "$PAT"; sleep 5; }
    pgrep -f "VLLM::EngineCor[e]" >/dev/null && { sleep 10; pkill -9 -f "VLLM::EngineCor[e]"; sleep 5; }
    for _ in $(seq 60); do  # EngineCore children can hold the GPU a little longer
      used=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); [ "$used" -le 1 ] && break; sleep 2; done
    echo "vllm stopped" ;;
  start)
    shift
    # serve.sh sources /workspace/policy/env itself (API key, LORA_MODULES for the r3 adapters); the override wins
    export LORA_MODULES_OVERRIDE="$*"
    echo "=== $(date -u +%FT%TZ) start lora_modules=[$LORA_MODULES_OVERRIDE]" >> "$LOG"
    nohup setsid bash /workspace/policy/serve.sh >> "$LOG" 2>&1 </dev/null &
    echo "vllm starting" ;;
  wait)  # wait [name]: also require LoRA `name` in /v1/models
    for _ in $(seq 180); do curl -sf -m 5 http://127.0.0.1:8000/health >/dev/null && break; sleep 5; done
    curl -sf -m 5 http://127.0.0.1:8000/health >/dev/null || { echo "vllm did not come up"; tail -20 "$LOG"; exit 1; }
    if [ -n "${2:-}" ]; then
      API_KEY=$(set -a; . /workspace/policy/env; echo "${API_KEY:-}")
      curl -sf -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8000/v1/models | grep -qE "\"id\": ?\"$2\"" \
        || { echo "vllm is up but does not serve $2"; exit 1; }
    fi
    echo "vllm ready ${2:-}" ;;
  *) echo "usage: $0 stop | start [name=path ...] | wait"; exit 2 ;;
esac
