#!/bin/bash
# CPU-node side of the adapter hand-off for grpo31b.py --rollout-pod2 (1121a plan).
#   pod2_lora.sh load NAME PATH     load the LoRA at PATH (pod 2's view of /workspace) into pod 2's running vLLM as NAME
#   pod2_lora.sh unload NAME        drop it again
# Pod 2's vLLM must run with VLLM_ALLOW_RUNTIME_LORA_UPDATING=True. The endpoint and key come from
# gpu-endpoint-pod2.env; nothing here prints them. A load is checked against /v1/models.
set -u
cd /workspace/gemma4
. ./gpu-endpoint-pod2.env
ACT=$1; NAME=$2; LPATH=${3:-}
post() { curl -sS -m 300 -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $OPENAI_API_KEY" \
           -H "Content-Type: application/json" -d "$2" "$OPENAI_BASE_URL/$1"; }
case "$ACT" in
  load)
    # A file pod 1 has just written to the shared volume can be missing from pod 2's view for a moment
    # (smoke-1121-1810: HTTP 500 "doesn't contain tensors", the same load worked minutes later), so retry.
    for try in $(seq 1 18); do
      code=$(post load_lora_adapter "{\"lora_name\": \"$NAME\", \"lora_path\": \"$LPATH\"}")
      if curl -sf -m 30 -H "Authorization: Bearer $OPENAI_API_KEY" "$OPENAI_BASE_URL/models" | grep -q "\"$NAME\""; then
        echo "pod2 serves $NAME (HTTP $code, try $try)"; exit 0
      fi
      echo "pod2 load $NAME: HTTP $code on try $try, retrying in 10 s"; sleep 10
    done
    echo "pod2 load $NAME failed (HTTP $code)"; exit 1 ;;
  unload)
    code=$(post unload_lora_adapter "{\"lora_name\": \"$NAME\"}")
    echo "pod2 unloaded $NAME (HTTP $code)" ;;
  *) echo "usage: $0 load NAME PATH | unload NAME"; exit 2 ;;
esac
