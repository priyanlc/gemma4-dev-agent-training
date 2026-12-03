cd /workspace/gemma4
.venv/bin/python factory/regress_check.py --run data/r3-sample/run-iter1 data/factory/iter1 --run data/r3-sample/run-iter3 data/factory/iter3 --sandbox subprocess --bundle bundles/shell36-8min --concurrency 4 --tmp-dir /tmp/factory-regress --out data/r3-sample/regress.jsonl > logs/regress-sample.log 2>&1
touch logs/regress-sample.done
