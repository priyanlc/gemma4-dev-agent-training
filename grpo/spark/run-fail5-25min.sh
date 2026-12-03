#!/bin/bash
# Fail-5 test (user, 2026-11-20): shell36-S1-25min-t6144 on 5 never-solved iter1 tasks, seeds 1 and 2, on the Spark's
# own vLLM (31B W4A16, ~10 tok/s per stream) with a real 25-minute wall-clock cap, i.e. ~9 scorer minutes of tokens.
# Run on the Spark:  nohup setsid bash ~/gemma4/run-fail5-25min.sh </dev/null >/dev/null 2>&1 &
set -u
G=$HOME/gemma4
cd "$G"
exec >>"$G/logs/fail5-25min.log" 2>&1
echo "=== $(date -u +%FT%TZ) starting vLLM (container vllm-gemma4)"
docker start vllm-gemma4 >/dev/null
for i in $(seq 1 90); do
  curl -sf http://127.0.0.1:8000/v1/models | grep -q gemma-4-31b-it-qat-w4a16-ct && break
  sleep 10
done
curl -sf http://127.0.0.1:8000/v1/models | grep -q gemma-4-31b-it-qat-w4a16-ct || { echo "vLLM not serving"; exit 1; }
echo "=== $(date -u +%FT%TZ) vLLM up; rollouts"
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=EMPTY
export KAGGLE_SANDBOX_DIR=$G/sandbox-local TMPDIR=$G/tmp
.venv/bin/python "$HOME/gemma4-dev-agent-training/factory/rollout.py" --root data/factory/iter1 \
    --ids data/factory/iter1/fail5_ids.txt --bundle bundles/shell36-S1-25min-t6144 --out results/iter1/fail5-25min \
    --seeds 1 2 --max-time-minutes 25 --concurrency 5 --image swebench-sandbox:arm64-st
echo "=== $(date -u +%FT%TZ) rollouts exit $?"
date -u +%FT%TZ > "$G/logs/fail5-25min.done"
