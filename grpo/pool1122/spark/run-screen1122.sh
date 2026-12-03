#!/bin/bash
# Difficulty screen of the new 453-task pool (iter4 28 + iter5 425 clean tasks, <=4 per repo, shuffled with seed 1122)
# with 1121a step_008 (user, 2026-11-22). Stage 1: seeds 1 2 per task. Same protocol as screen73 (bundle
# shell36-S1-9min-t6144, T 1.0, top_p 1.0, no top_k: --generation-config vllm, 40-min wall cap because the Spark is
# ~3x slower per stream than the pods, docker arm64-st sandboxes) plus the LoRA: bundle shell36-S1-9min-t6144-step008
# routes the agent to adapter step_008 (sha256 0ccb264d... = pod 1 runs/RTX6000-pilot-grpo31b-1121a/adapters/step_008).
# rollout_pilot.py orders jobs seed-major, so tasks run in chunks (40 iter5 first for the timing report, then iter4,
# then iter5 in 80s): every finished chunk has both seeds for each of its tasks. Re-running resumes from results.jsonl.
# Run on the Spark:  nohup setsid bash ~/gemma4/screen-tools/run-screen1122.sh </dev/null >/dev/null 2>&1 &
set -u
G=$HOME/gemma4
cd "$G"
exec >>"$G/logs/screen1122.log" 2>&1
C=$G/screen-tools/chunks1122
mkdir -p "$C"
head -n 40 data/factory/iter5/screen1122_ids.txt > "$C/c00-iter5.txt"
cp data/factory/iter4/screen1122_ids.txt "$C/c01-iter4.txt"
tail -n +41 data/factory/iter5/screen1122_ids.txt | split -l 80 -d -a 1 - "$C/c1"
for f in "$C"/c1?; do mv "$f" "$f-iter5.txt"; done

if ! curl -sf http://127.0.0.1:8000/v1/models | grep -q '"step_008"'; then
  echo "=== $(date -u +%FT%TZ) starting vLLM (container vllm-gemma4-screen1122, LoRA step_008)"
  docker run -d --name vllm-gemma4-screen1122 --gpus all --ipc=host -e VLLM_USE_V2_MODEL_RUNNER=0 \
    -p 127.0.0.1:8000:8000 -v "$G/models:/models" -v "$G/screen-tools/adapters:/adapters:ro" vllm-gemma4:0.27.1-tf5.13.1 \
    --model /models/gemma-4-31b-it-qat-w4a16-ct --served-model-name gemma-4-31b-it-qat-w4a16-ct \
    --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 --max-model-len 32768 --gpu-memory-utilization 0.55 \
    --max-num-seqs 8 --dtype bfloat16 --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
    --enable-lora --max-loras 1 --max-lora-rank 16 --lora-modules step_008=/adapters/step_008 \
    --generation-config vllm >/dev/null
  for i in $(seq 1 90); do
    curl -sf http://127.0.0.1:8000/v1/models | grep -q '"step_008"' && break
    sleep 10
  done
fi
curl -sf http://127.0.0.1:8000/v1/models | grep -q '"step_008"' || { echo "vLLM not serving step_008"; exit 1; }
echo "=== $(date -u +%FT%TZ) vLLM up with step_008; stage 1"
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=EMPTY
export KAGGLE_SANDBOX_DIR=$G/sandbox-local TMPDIR=$G/tmp
for f in "$C"/c*.txt; do
  root=${f##*-}; root=${root%.txt}
  echo "=== $(date -u +%FT%TZ) chunk $(basename "$f") ($(wc -l <"$f") tasks, root $root)"
  .venv/bin/python "$G/screen-tools/rollout_pilot.py" --root "data/factory/$root" --ids "$f" \
      --bundle bundles/shell36-S1-9min-t6144-step008 --out "results/factory/screen1122-$root" --seeds 1 2 \
      --temperature 1.0 --top-p 1.0 --max-time-minutes 40 --concurrency 8 --image swebench-sandbox:arm64-st \
      --sandbox docker
  echo "=== $(date -u +%FT%TZ) chunk $(basename "$f") exit $?"
done
date -u +%FT%TZ > "$G/logs/screen1122-stage1.done"
