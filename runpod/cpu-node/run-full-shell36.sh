#!/bin/sh
# SFT round 3 full rollouts: shell36-8min, T 0.7, 2 seeds on all 322 remaining cleaned training tasks (171 iter1 + 151 iter3, pilot tasks excluded; factory/pick_full.py).
# CPU node runs subprocess sandboxes; GPU node serves (gpu-endpoint.env). The two pools run side by side at concurrency 6 each.
cd /workspace/gemma4
. ./gpu-endpoint.env
R="--bundle bundles/shell36-8min --seeds 1 2 --temperature 0.7 --concurrency 6 --max-time-minutes 20 --sandbox subprocess --tmp-dir /tmp/factory"
.venv/bin/python factory/rollout.py --root data/factory/iter1 --ids data/full-iter1.txt --out results/full-shell36/iter1 $R > logs/full-shell36-iter1.log 2>&1 &
.venv/bin/python factory/rollout.py --root data/factory/iter3 --ids data/full-iter3.txt --out results/full-shell36/iter3 $R > logs/full-shell36-iter3.log 2>&1 &
wait
touch logs/full-shell36.done
