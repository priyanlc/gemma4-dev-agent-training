#!/bin/sh
# Pod-1 endpoint copy of run-heldout.sh (2026-11-21, adapter eval beside the base). Held-out evaluation for the 1121a plan (user, 2026-11-20): one adapter (or the base model) on the factory's held-out
# tasks, 68 iter1 + 70 iter3 sound tasks that were never screened or trained on, 4 seeds each = 552 episodes.
# The bundle's own sampling (T 0.2, top_p 0.95, thinking 6144), 13-min wall cap and subprocess sandboxes as in the
# screens; the 15,500-token pass budget is applied when scoring. Pod 2's vLLM serves the model: started WITHOUT
# --generation-config vllm (the scorer keeps the model's top_k 64) and, for an adapter, with that LoRA module.
#   sh run-heldout.sh LABEL BUNDLE      e.g.  sh run-heldout.sh base bundles/shell36-S1-9min-t6144
# Output results/heldout/LABEL/{iter1,iter3}, flag logs/heldout-LABEL.done
cd /workspace/gemma4
. ./gpu-endpoint.env
LABEL=$1; BUNDLE=$2
OUT=results/heldout/$LABEL
R="--bundle $BUNDLE --seeds 1 2 3 4 --max-time-minutes 13 --sandbox subprocess"
L=logs/queue.log
mkdir -p $OUT
echo "[$(date -u +%H:%M)] heldout-$LABEL start ($BUNDLE)" >> $L
.venv/bin/python factory/rollout_pilot.py --root data/factory/iter3 --ids data/heldout/heldout-iter3.txt --out $OUT/iter3 \
  $R --concurrency 8 --tmp-dir /tmp/heldout-$LABEL-iter3 > logs/heldout-$LABEL-iter3.log 2>&1 &
.venv/bin/python factory/rollout_pilot.py --root data/factory/iter1 --ids data/heldout/heldout-iter1.txt --out $OUT/iter1 \
  $R --concurrency 8 --tmp-dir /tmp/heldout-$LABEL-iter1 > logs/heldout-$LABEL-iter1.log 2>&1 &
wait
echo "[$(date -u +%H:%M)] heldout-$LABEL done" >> $L
touch logs/heldout-$LABEL.done
