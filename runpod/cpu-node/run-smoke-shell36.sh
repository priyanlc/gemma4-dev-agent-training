#!/bin/sh
# Smoke test of the RunPod pair: CPU node runs the harness (subprocess sandboxes), GPU node serves the model.
cd /workspace/gemma4
. ./gpu-endpoint.env
.venv/bin/python factory/rollout.py --root data/factory/iter1 --ids data/smoke5-runpod.txt --bundle bundles/shell36-8min --out results/smoke5-shell36-runpod --seeds 1 --concurrency 5 --max-time-minutes 20 --sandbox subprocess --tmp-dir /tmp/factory > logs/smoke5-shell36-runpod.log 2>&1
touch logs/smoke5-shell36-runpod.done
