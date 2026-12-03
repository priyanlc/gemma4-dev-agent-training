#!/bin/sh
# Pilot re-run with llm_calls logging (compaction summaries), chained after run-full-shell36.sh.
# CPU node runs subprocess sandboxes; GPU node serves (gpu-endpoint.env). The two pools run side by side at concurrency 6 each.
cd /workspace/gemma4
while [ ! -f logs/full-shell36.done ]; do sleep 60; done
. ./gpu-endpoint.env
R="--bundle bundles/shell36-8min --seeds 1 2 --temperature 0.7 --concurrency 6 --max-time-minutes 20 --sandbox subprocess --tmp-dir /tmp/factory"
.venv/bin/python factory/rollout.py --root data/factory/iter1 --ids data/pilot-iter1.txt --out results/pilot2-shell36/iter1 $R > logs/pilot2-shell36-iter1.log 2>&1 &
.venv/bin/python factory/rollout.py --root data/factory/iter3 --ids data/pilot-iter3.txt --out results/pilot2-shell36/iter3 $R > logs/pilot2-shell36-iter3.log 2>&1 &
wait
touch logs/pilot2-shell36.done
