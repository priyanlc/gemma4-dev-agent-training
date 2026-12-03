#!/bin/sh
# Slim-prompt plan step 3: S1 rollouts on the training pool, 31B, 4 seeds, at the GRPO sampling (T 1.0, top_p 1.0),
# 8-minute cap, exact token ids + sampled-token log-probs logged (factory/rollout_pilot.py).
# Pool: gradeable factory tasks minus held-out (heldout_all.txt + step-2 eval) and every eval repository, sound only:
#   data/step3/train-iter3.txt  242 tasks (data/factory/iter3/sound_ids.txt)
#   data/step3/train-iter1.txt  136 tasks (data/factory/iter1/sound_ids.txt, checked 18 Nov 09:52; 1 of 137 unsound)
# The two pools run side by side at concurrency 8 each. CPU node runs subprocess sandboxes; GPU node serves
# (gpu-endpoint.env). Flag: logs/step3.done
cd /workspace/gemma4
. ./gpu-endpoint.env
BUNDLE=${BUNDLE:-bundles/shell36-S1}
R="--bundle $BUNDLE --seeds 1 2 3 4 --temperature 1.0 --top-p 1.0 --max-time-minutes 8 --sandbox subprocess --concurrency 8"
L=logs/queue.log
mkdir -p results/step3
echo "[$(date -u +%H:%M)] step3 start ($BUNDLE)" >> $L
.venv/bin/python factory/rollout_pilot.py --root data/factory/iter3 --ids data/step3/train-iter3.txt --out results/step3/iter3 \
  $R --tmp-dir /tmp/step3-iter3 > logs/step3-iter3.log 2>&1 &
.venv/bin/python factory/rollout_pilot.py --root data/factory/iter1 --ids data/step3/train-iter1.txt --out results/step3/iter1 \
  $R --tmp-dir /tmp/step3-iter1 > logs/step3-iter1.log 2>&1 &
wait
echo "[$(date -u +%H:%M)] step3 done" >> $L
touch logs/step3.done
