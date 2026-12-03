cd /workspace/gemma4
.venv/bin/python factory/regress_check.py --run results/pilot-shell36/iter1 data/factory/iter1 --run results/pilot-shell36/iter3 data/factory/iter3 --sandbox subprocess --bundle bundles/shell36-8min --concurrency 8 --tmp-dir /tmp/factory-regress --out results/pilot-shell36/regress.jsonl > logs/regress-pilot.log 2>&1
touch logs/regress-pilot.done
