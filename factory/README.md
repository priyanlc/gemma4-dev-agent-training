# Task factory (LoRA plan v2, step 4)

Converts open SWE task sets into the competition harness's on-disk format and soundness-checks them with the
harness's own Container-B grader. Written 2026-11-11; first run on the Spark the same day (6/6 validation tasks
sound, ~25 s per task at concurrency 2 in `swebench-sandbox:arm64`).

| Script | In | Out |
|---|---|---|
| `select_candidates.py` | `nebius/SWE-rebench` filtered split (6,542 rows, CC BY 4.0) or the 165-task validation set (`data/task-soundness/`) | `candidates.jsonl`: harness fields + `env` {python, pins, install} + source/licence/gold size |
| `convert_task.py` | candidates | `snapshots/<id>.tgz` (shallow checkout, `./.git/` included like the public snapshots), `wheels/<id>/` (the pinned freeze as wheels for the sandbox interpreter; pins without a cp313 wheel relaxed to newest, repo self-pins dropped), `tasks.jsonl`, `convert_status.jsonl` |
| `soundness_check.py` | converted dir | `soundness.jsonl`, `sound_ids.txt`: gold resolves and empty does not, via `verify_task`; one child process per task with its own `TMPDIR` because the harness caches `sp_base.tar` by name |

Selection filters (rebench, 2026-11-11 run): year ≥ 2023, gold ≤ 60 changed lines and ≤ 3 files, statement ≥ 100
chars, FAIL_TO_PASS present, no apt `pre_install`, permissive licence, public repos excluded, dedupe by files
touched, ≤ 60 per repo, seeded sample. 6,542 → 777 candidates from 369 repos (drops: too_old 3,893,
apt_pre_install 943, patch_lines 447, patch_files 249, duplicate_files 147, licence 51, public_repo 25).

Run order on a sandbox host (Spark now, the x86 VM later; wheels are per host arch and must be rebuilt there):

```bash
cd ~/gemma4
.venv/bin/python ~/gemma4-dev-agent-training/factory/select_candidates.py --source rebench --n 800 --out data/factory/iter1/candidates.jsonl
.venv/bin/python ~/gemma4-dev-agent-training/factory/convert_task.py --candidates data/factory/iter1/candidates.jsonl --out-dir data/factory/iter1 --concurrency 6
KAGGLE_SANDBOX_DIR=$HOME/gemma4/sandbox-local .venv/bin/python ~/gemma4-dev-agent-training/factory/soundness_check.py --root data/factory/iter1 --image swebench-sandbox:arm64 --concurrency 4
```

On the x86 VM use `--image swebench-sandbox:latest` (built from `data/docker/Dockerfile.public`) and the stock
`data/sandbox/setup.py` as `KAGGLE_SANDBOX_DIR`; the per-task wheels dir already holds the exact environment, and
the harness injects every wheel under 16 MB into site-packages before `setup.py` runs, so the setup script's own
resolution has nothing left to do.

Known limits: the subprocess sandbox backend skips dependency installation entirely (`install_test_dependencies`
returns early for `SubprocessManager`), so this factory needs the Docker backend; tasks whose repository needs a
native build (pandas, dask core) will fail the gold control and drop out; the `pre_install` filter rejects every
task that needed `apt-get`, which is strict and can be relaxed once the yield on the rest is known.
