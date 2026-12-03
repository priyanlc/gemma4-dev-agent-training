#!/bin/sh
# Step 2 of the slim-prompt GRPO plan: untrained prompt baseline on the 156 held-out pool tasks (repos never trained on).
# Arms: shell36-8min (full prompt, control), shell36-S1 (slim + edit template), shell36-S0 (slim, no template).
# Seeds 1 2, bundle sampling, 8-minute cap (bundle value); the three arms run side by side so load hits them alike.
# Served by vLLM 0.19.1 on an RTX PRO 6000 Blackwell (RunPod), reached through gpu-endpoint.env. KV cache 68,816 tokens (6.6 x 32k), so 3 per arm (9 sessions) instead of exam-r3 s 6.
cd /workspace/gemma4
. ./gpu-endpoint.env
export TMPDIR=/tmp/factory PIP_NO_CACHE_DIR=1
echo "[$(date -u +%H:%M)] step2 waiting" >> logs/queue.log
n=0
until curl -s -m 10 -H "Authorization: Bearer $OPENAI_API_KEY" $OPENAI_BASE_URL/models | grep -q "gemma-4-31b-it-qat-w4a16-ct"; do
  n=$((n+1)); [ $n -gt 90 ] && { echo "[$(date -u +%H:%M)] step2 gave up waiting for vLLM" >> logs/queue.log; exit 1; }; sleep 60
done
echo "[$(date -u +%H:%M)] step2 start" >> logs/queue.log
for pool in iter1 iter3; do
  for arm in 8min S1 S0; do
    .venv/bin/python factory/rollout.py --root data/factory/$pool --ids data/grpo-pool/heldout_$pool.txt --bundle bundles/shell36-$arm \
      --out results/step2/$arm-$pool --seeds 1 2 --max-time-minutes 8 --concurrency 3 --sandbox subprocess --tmp-dir /tmp/factory-step2-$arm \
      > logs/step2-$arm-$pool.log 2>&1 &
  done
  wait
done
echo "[$(date -u +%H:%M)] step2 done" >> logs/queue.log
touch logs/step2.done
