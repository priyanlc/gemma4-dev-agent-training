#!/bin/sh
# Step 0 of the slim-prompt GRPO plan: rebuild all 300 iter1 envs with the current converter (pluggy fix) and grade gold/empty.
# Backup of the old wheels: archive/iter1-wheels-pre-rebuild (made 18 Nov 09:17 UTC).
set -e
cd /workspace/gemma4
export UV_CACHE_DIR=/tmp/uvc PIP_NO_CACHE_DIR=1 TMPDIR=/tmp/factory1
mkdir -p /tmp/factory1 /root/gitcache-moved/iter1
echo "convert start $(date -u)" >> logs/iter1-rebuild.log
.venv/bin/python factory/convert_task.py --candidates data/factory/iter1/candidates.jsonl --out-dir data/factory/iter1 --concurrency 16 --python-version 3.12 --pip /usr/local/bin/pip --only-file data/factory/iter1/rebuild_ids.txt --redo > logs/iter1-rebuild-convert.log 2>&1
echo "sound start $(date -u)" >> logs/iter1-rebuild.log
.venv/bin/python factory/soundness_check.py --root data/factory/iter1 --sandbox subprocess --bundle bundles/budget-fit --concurrency 12 --tmp-dir /tmp/factory1 --skip-empty-on-gold-fail > logs/iter1-rebuild-sound.log 2>&1
echo "ITER1 REBUILD DONE $(date -u)" >> logs/iter1-rebuild.log
touch logs/iter1-rebuild.done
