#!/bin/sh
# Regression check for SFT round 3: full run + pilot2, chained after pilot2 so it does not compete for CPU with the 20-min-capped rollouts.
cd /workspace/gemma4
while [ ! -f logs/pilot2-shell36.done ]; do sleep 60; done
.venv/bin/python factory/regress_check.py --run results/full-shell36/iter1 data/factory/iter1 --run results/full-shell36/iter3 data/factory/iter3 --sandbox subprocess --bundle bundles/shell36-8min --concurrency 16 --tmp-dir /tmp/factory-regress --out results/full-shell36/regress.jsonl > logs/regress-full.log 2>&1
.venv/bin/python factory/regress_check.py --run results/pilot2-shell36/iter1 data/factory/iter1 --run results/pilot2-shell36/iter3 data/factory/iter3 --sandbox subprocess --bundle bundles/shell36-8min --concurrency 16 --tmp-dir /tmp/factory-regress --out results/pilot2-shell36/regress.jsonl > logs/regress-pilot2.log 2>&1
touch logs/regress-r3.done
