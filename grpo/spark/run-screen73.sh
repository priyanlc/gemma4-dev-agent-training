#!/bin/bash
# Screen of the 73 sound iter1 tasks never screened (user, 2026-11-20), to grow the 1121a training pool.
# Same protocol as the CPU-node S1-9min-t6144 screen (bundle shell36-S1-9min-t6144, seeds 1-4, T 1.0, top_p 1.0,
# no top_k: --generation-config vllm, rollout_pilot.py token logging) except: Spark vLLM 0.27.1 (~3x slower per stream
# than the pods), so the wall cap is 40 min instead of 13 to leave room for the 15,500-token pass budget; docker
# arm64 sandboxes instead of subprocess.  Container vllm-gemma4-screen is new; vllm-gemma4 is left stopped as it was.
# Run on the Spark:  nohup setsid bash ~/gemma4/screen-tools/run-screen73.sh </dev/null >/dev/null 2>&1 &
set -u
G=$HOME/gemma4
cd "$G"
exec >>"$G/logs/screen73.log" 2>&1
echo "=== $(date -u +%FT%TZ) starting vLLM (container vllm-gemma4-screen)"
docker run -d --name vllm-gemma4-screen --gpus all --ipc=host -e VLLM_USE_V2_MODEL_RUNNER=0 \
  -p 127.0.0.1:8000:8000 -v "$G/models:/models" vllm-gemma4:0.27.1-tf5.13.1 \
  --model /models/gemma-4-31b-it-qat-w4a16-ct --served-model-name gemma-4-31b-it-qat-w4a16-ct \
  --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 --max-model-len 32768 --gpu-memory-utilization 0.55 \
  --max-num-seqs 8 --dtype bfloat16 --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
  --generation-config vllm >/dev/null
for i in $(seq 1 90); do
  curl -sf http://127.0.0.1:8000/v1/models | grep -q gemma-4-31b-it-qat-w4a16-ct && break
  sleep 10
done
curl -sf http://127.0.0.1:8000/v1/models | grep -q gemma-4-31b-it-qat-w4a16-ct || { echo "vLLM not serving"; exit 1; }
echo "=== $(date -u +%FT%TZ) vLLM up; rollouts"
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=EMPTY
export KAGGLE_SANDBOX_DIR=$G/sandbox-local TMPDIR=$G/tmp
.venv/bin/python "$G/screen-tools/rollout_pilot.py" --root data/factory/iter1 \
    --ids data/factory/iter1/unscreened73_ids.txt --bundle bundles/shell36-S1-9min-t6144 \
    --out results/iter1/screen73-s19 --seeds 1 2 3 4 --temperature 1.0 --top-p 1.0 --max-time-minutes 40 \
    --concurrency 8 --image swebench-sandbox:arm64-st --sandbox docker
echo "=== $(date -u +%FT%TZ) rollouts exit $?"
date -u +%FT%TZ > "$G/logs/screen73.done"
