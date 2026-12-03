#!/bin/bash
# New-pool plan step 3 on the Spark (CPU only): convert the 373 fresh candidates (iter4), grade gold + empty,
# then re-grade the sound ones twice more to catch flaky tests. Done flag: logs/iter4.done
set -u
cd ~/gemma4
F=~/gemma4-dev-agent-training/factory
R=data/factory/iter4
export TMPDIR=~/gemma4/tmp KAGGLE_SANDBOX_DIR=~/gemma4/sandbox-local
echo "convert start $(date -u +%FT%TZ)"
.venv/bin/python $F/convert_task.py --candidates $R/candidates.jsonl --out-dir $R --concurrency 6
echo "convert done $(date -u +%FT%TZ)"
.venv/bin/python $F/soundness_check.py --root $R --image swebench-sandbox:arm64-st --sandbox-dir ~/gemma4/sandbox-local \
  --tmp-dir ~/gemma4/tmp/iter4-sound --concurrency 4 --skip-empty-on-gold-fail
echo "soundness pass 1 done $(date -u +%FT%TZ): $(grep -c . $R/sound_ids.txt) sound"
cp $R/sound_ids.txt $R/sound_ids_r1.txt   # passes 2-3 rewrite sound_ids.txt for their subset
for r in 2 3; do
  .venv/bin/python $F/soundness_check.py --root $R --image swebench-sandbox:arm64-st --sandbox-dir ~/gemma4/sandbox-local \
    --tmp-dir ~/gemma4/tmp/iter4-sound-r$r --concurrency 4 --only-file $R/sound_ids_r1.txt --out $R/soundness-r$r.jsonl
  echo "soundness pass $r done $(date -u +%FT%TZ)"
done
touch logs/iter4.done
