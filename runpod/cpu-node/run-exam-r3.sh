#!/bin/sh
# Gate A for SFT round 3: base shell36-8min vs r3-e1 vs r3-e2 on the held-out factory tasks (repos never trained on),
# seeds 1 2, bundle sampling (T 0.2), the bundle s 8-minute cap; the three arms run side by side so load hits them alike.
# Waits for the adapter files (copied into the bundles by the Mac relay) and for the H200 vLLM to serve r3-e2.
cd /workspace/gemma4
. ./gpu-endpoint.env
export TMPDIR=/tmp/factory PIP_NO_CACHE_DIR=1
echo "[$(date -u +%H:%M)] exam-r3 waiting" >> logs/queue.log
while [ ! -f logs/r3-adapters.copied ]; do sleep 60; done
n=0
until curl -s -m 10 -H "Authorization: Bearer $OPENAI_API_KEY" $OPENAI_BASE_URL/models | grep -q "\"r3-e2\""; do
  n=$((n+1)); [ $n -gt 90 ] && { echo "[$(date -u +%H:%M)] exam-r3 gave up waiting for vLLM" >> logs/queue.log; exit 1; }; sleep 60
done
echo "[$(date -u +%H:%M)] exam-r3 start" >> logs/queue.log
for pool in iter1 iter3; do
  for arm in 8min r3e1 r3e2; do
    .venv/bin/python factory/rollout.py --root data/factory/$pool --ids data/factory/$pool/heldout_ids.txt --bundle bundles/shell36-$arm \
      --out results/exam-r3/$arm-$pool --seeds 1 2 --max-time-minutes 8 --concurrency 6 --sandbox subprocess --tmp-dir /tmp/factory-exam-$arm \
      > logs/exam-r3-$arm-$pool.log 2>&1 &
  done
  wait
done
echo "[$(date -u +%H:%M)] exam-r3 done" >> logs/queue.log
touch logs/exam-r3.done
