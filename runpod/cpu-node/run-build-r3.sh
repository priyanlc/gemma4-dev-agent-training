#!/bin/sh
# SFT round 3 final data: after the regression check, build rows from the full run + pilot2 (regression-checked passes only).
cd /workspace/gemma4
while [ ! -f logs/regress-r3.done ]; do sleep 60; done
.venv/bin/python factory/check_pattern.py results/pilot2-shell36/iter1 results/pilot2-shell36/iter3 --out data/r3-pilot2-pattern.jsonl > logs/build-r3.log 2>&1
cat data/r3-full-pattern.jsonl data/r3-pilot2-pattern.jsonl > data/r3-pattern.jsonl
.venv/bin/python factory/build_sft_ids.py --runs results/full-shell36/iter1 results/full-shell36/iter3 results/pilot2-shell36/iter1 results/pilot2-shell36/iter3 \
  --tokenizer tmp-served/tokenizer.json --out data/r3-final --pattern data/r3-pattern.jsonl \
  --regress results/full-shell36/regress.jsonl --regress results/pilot2-shell36/regress.jsonl --require-regress-check >> logs/build-r3.log 2>&1 || exit 1
.venv/bin/python factory/check_rows.py data/r3-final/rows.jsonl --tokenizer tmp-served/tokenizer.json > data/r3-final/check_rows.json 2>> logs/build-r3.log || exit 1
python3 -c "import json,sys; c=json.load(open(\"data/r3-final/check_rows.json\")); sys.exit(0 if c[\"spans_ok\"]==c[\"spans\"] else 1)" || { echo "check_rows failed" >> logs/build-r3.log; exit 1; }
touch data/r3-final/READY
