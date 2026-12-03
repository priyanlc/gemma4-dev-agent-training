#!/bin/sh
# The 12B sampler for the GRPO pilot (vllm-gemma4-12b on 127.0.0.1:8000): W4A16 checkpoint, runtime LoRA loading from
# grpo/runs (mounted at /runs).  MAX_NUM_SEQS default 8.  16 was tried on 19 Nov: memory fit (KV 398k tokens), but
# per-sequence decode fell to ~7 tok/s and 7 of the first 17 episodes hit the 30-minute wall cap before the 36-call
# budget, so the wall clock rather than the call budget decided episodes.  Waits until /v1/models answers.
# --generation-config vllm (19 Nov): without it vLLM applies the model's generation_config top_k 64 / top_p 0.95 to requests
# that leave them unset, so rollouts would sample a narrower distribution than the trainer's log-probs assume.
set -e
SEQS=${MAX_NUM_SEQS:-8}
docker rm -f vllm-gemma4-12b 2>/dev/null || true
docker run -d --name vllm-gemma4-12b --gpus all --ipc host -p 127.0.0.1:8000:8000 \
  -e VLLM_USE_V2_MODEL_RUNNER=0 -e VLLM_NO_USAGE_STATS=1 -e VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 \
  -v "$HOME/gemma4/models:/models" -v "$HOME/gemma4/grpo/runs:/runs" \
  vllm-gemma4:0.27.1-tf5.13.1 \
  --model /models/gemma-4-12b-it-qat-w4a16-ct --served-model-name gemma-4-12b-it-qat-w4a16-ct \
  --hf-overrides '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}' \
  --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 --max-model-len 32768 --gpu-memory-utilization 0.30 \
  --max-num-seqs "$SEQS" --dtype bfloat16 --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
  --enable-lora --max-loras 2 --max-lora-rank 16 --generation-config vllm
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do
  docker ps -q --filter name=vllm-gemma4-12b | grep -q . || { docker logs vllm-gemma4-12b 2>&1 | tail -5; exit 1; }
  sleep 10
done
echo "vllm-gemma4-12b ready, max-num-seqs $SEQS"
