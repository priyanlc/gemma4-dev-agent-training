#!/bin/sh
# Step 3 repeated under the bundle to train with next: shell36-S1F-t6144 rollouts on the training pool, 31B base,
# 4 seeds, at the GRPO sampling (T 1.0, top_p 1.0), exact token ids + sampled-token log-probs (factory/rollout_pilot.py).
# Same pool as run-step3.sh: data/step3/train-iter3.txt (242 tasks) and train-iter1.txt (136 tasks) = 1,512 episodes.
# Differences from run-step3.sh (S1, 19 Nov):
#   - served by the second RTX PRO 6000 pod (gpu-endpoint-pod2.env; the pilot keeps gpu-endpoint.env), vLLM started
#     with --generation-config vllm, so no top_k 64 / top_p 0.95 model defaults
#   - wall cap 13 min as in the reward-v2 trainer default (local decode is slower than the scorer's); the pass budget
#     for a 9-minute bundle, 15,500 generated tokens, is applied when the training list is picked, not here
#   - concurrency 6 + 10 (in proportion to 544 and 968 episodes) so 16 sessions run until both pools finish
# CPU node runs subprocess sandboxes. Flag: logs/step3-s1f.done
cd /workspace/gemma4
. ./gpu-endpoint-pod2.env
BUNDLE=bundles/shell36-S1F-t6144
OUT=results/step3-s1f-t6144
R="--bundle $BUNDLE --seeds 1 2 3 4 --temperature 1.0 --top-p 1.0 --max-time-minutes 13 --sandbox subprocess"
L=logs/queue.log
mkdir -p $OUT
echo "[$(date -u +%H:%M)] step3-s1f start ($BUNDLE)" >> $L
.venv/bin/python factory/rollout_pilot.py --root data/factory/iter3 --ids data/step3/train-iter3.txt --out $OUT/iter3 \
  $R --concurrency 10 --tmp-dir /tmp/step3s1f-iter3 > logs/step3-s1f-iter3.log 2>&1 &
.venv/bin/python factory/rollout_pilot.py --root data/factory/iter1 --ids data/step3/train-iter1.txt --out $OUT/iter1 \
  $R --concurrency 6 --tmp-dir /tmp/step3s1f-iter1 > logs/step3-s1f-iter1.log 2>&1 &
wait
echo "[$(date -u +%H:%M)] step3-s1f done" >> $L
touch logs/step3-s1f.done
