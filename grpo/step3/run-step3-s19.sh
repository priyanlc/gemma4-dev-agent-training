#!/bin/sh
# Baseline screen of shell36-S1-9min-t6144 (the user's S1 prompt at 9 minutes, thinking 6144; the bundle of GRPO run
# RTX6000-pilot-grpo31b-1120b): the step-0 reference for that run, set up exactly as run-step3-s1f.sh (20 Nov).
# Same pool (data/step3/train-iter3.txt 242 + train-iter1.txt 136 tasks = 378 x 4 seeds = 1,512 episodes), 31B base
# served by the second RTX PRO 6000 pod with --generation-config vllm, T 1.0 / top_p 1.0, 13-min wall cap, subprocess
# sandboxes, concurrency 10 + 6. The 15,500-token pass budget is applied when scoring. Flag: logs/step3-s19.done
cd /workspace/gemma4
. ./gpu-endpoint-pod2.env
BUNDLE=bundles/shell36-S1-9min-t6144
OUT=results/step3-s1-9min-t6144
R="--bundle $BUNDLE --seeds 1 2 3 4 --temperature 1.0 --top-p 1.0 --max-time-minutes 13 --sandbox subprocess"
L=logs/queue.log
mkdir -p $OUT
echo "[$(date -u +%H:%M)] step3-s19 start ($BUNDLE)" >> $L
.venv/bin/python factory/rollout_pilot.py --root data/factory/iter3 --ids data/step3/train-iter3.txt --out $OUT/iter3 \
  $R --concurrency 10 --tmp-dir /tmp/step3s19-iter3 > logs/step3-s19-iter3.log 2>&1 &
.venv/bin/python factory/rollout_pilot.py --root data/factory/iter1 --ids data/step3/train-iter1.txt --out $OUT/iter1 \
  $R --concurrency 6 --tmp-dir /tmp/step3s19-iter1 > logs/step3-s19-iter1.log 2>&1 &
wait
echo "[$(date -u +%H:%M)] step3-s19 done" >> $L
touch logs/step3-s19.done
