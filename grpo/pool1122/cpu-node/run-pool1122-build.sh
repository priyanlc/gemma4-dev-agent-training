#!/bin/sh
# x86 build of the 453-task new pool (22 Nov, user go): the clean, <=4-per-repo iter4 + iter5 tasks the Spark built and
# graded 3x on arm64. Same recipe as run-iter1-rebuild.sh: convert with python 3.12 wheels, then one gold/empty
# soundness pass in subprocess sandboxes (flakiness was already checked 3x on the Spark). Done flag logs/pool1122-build.done
# Run: nohup setsid sh /workspace/gemma4/run-pool1122-build.sh </dev/null >/dev/null 2>&1 &
set -e
cd /workspace/gemma4
R=data/factory/pool1122
export UV_CACHE_DIR=/tmp/uvc PIP_NO_CACHE_DIR=1 TMPDIR=/tmp/factory1122
mkdir -p /tmp/factory1122
echo "convert start $(date -u +%FT%TZ)" >> logs/pool1122-build.log
.venv/bin/python factory/convert_task.py --candidates $R/candidates.jsonl --out-dir $R --concurrency 16 \
  --python-version 3.12 --pip /usr/local/bin/pip > logs/pool1122-convert.log 2>&1
echo "sound start $(date -u +%FT%TZ)" >> logs/pool1122-build.log
.venv/bin/python factory/soundness_check.py --root $R --sandbox subprocess --bundle bundles/budget-fit --concurrency 16 \
  --tmp-dir /tmp/factory1122 --skip-empty-on-gold-fail > logs/pool1122-sound.log 2>&1
echo "POOL1122 BUILD DONE $(date -u +%FT%TZ): $(grep -c . $R/sound_ids.txt) sound" >> logs/pool1122-build.log
touch logs/pool1122-build.done
