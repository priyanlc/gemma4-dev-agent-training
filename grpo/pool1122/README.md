# Task pool 1122: the training pool for GRPO run 1122a

Built 21-22 Nov 2026. Goal: enough fresh tasks that the policy solves *sometimes* (1-3 of 4 tries), because a group
where all 8 episodes pass or all fail gives GRPO no signal. Sources are SWE-rebench tasks only. Competition data is not
used, and neither are the 81 repositories of the factory held-out set.

## Steps

| Step | Where | Script | Output |
|---|---|---|---|
| 1. Gap check of the 1121a pool against the unused candidates | CPU node | `select/pool_gap.py` | iter1 has no unscreened non-held-out tasks left (`unscreened_left.txt`, `unscreened_train.txt`) |
| 2a. iter4 candidates: 373 unconverted iter1 candidates, held-out repos (`heldout_any.txt`, `heldout_repos.txt`) and sqlglot excluded, at most 6 per repo | Spark | `factory/select_candidates.py` | `data/factory/iter4/candidates.jsonl` |
| 2b. iter5 candidates: `select_candidates --source rebench --split test --since 2020 --max-per-repo 6`, excluding iter1/iter3/iter4, the public tasks, sqlglot and the held-out repos (1,264) | Spark | `factory/select_candidates.py` | `data/factory/iter5/candidates.jsonl` |
| 3. Convert, then grade gold and empty patches 3 times on arm64 (flaky tests) | Spark | `spark/run_iter4.sh`, `spark/run_iter5.sh` (`ctrl5.txt`: 5-task soundness control) | `sound_ids*.txt`, `soundness-r{2,3}.jsonl` |
| 4. Merge the three passes, drop flaky tasks and tasks whose gold run takes over 120 s, flag underspecified ones | Spark | `spark/merge_pool.py` | `pool_final.jsonl` per root |
| 5. Clean tasks, at most 4 per repo, shuffled with seed 1122: 453 tasks | Spark | (selection recorded in the id lists) | `select/iter4_screen1122_ids.txt` (28), `select/iter5_screen1122_ids.txt` (425) |
| 6. x86 rebuild with the scorer's Python 3.12 wheels, one gold/empty pass in subprocess sandboxes | CPU node | `cpu-node/run-pool1122-build.sh` | 424 sound of 453 |
| 7a. Difficulty screen with 1121a step_010: 4 tries per task, T 1.0, 30-min wall cap; odd/even tasks to the two pods' vLLM servers, 60-task chunks, the Spark's first 68 tasks last | CPU node + 2 GPU pods | `cpu-node/run-screen1122-pods.sh` | `results/screen1122/{A,B}/results.jsonl` |
| 7b. Extra evidence: 2 tries per task with step_008, 40-min cap | Spark | `spark/run-screen1122.sh`, `spark/chunks1122/` | `results/factory/screen1122-{iter4,iter5}/` |
| 8. Score: pass = resolved and at most 15,500 generated tokens up to the graded submit; keep tasks with 1-3 of 4 | CPU node | `cpu-node/screen1122_tally.py` | `results/screen1122/tally.json` |

The factory scripts (`convert_task.py`, `soundness_check.py`, `select_candidates.py`) were byte-identical on the
Spark, the CPU node and in this repo when the pool was built.

## The old pool's share

`../data/step3/train31b_1122a_old67.txt`: run 1121a's 77 tasks (`select/pool77.txt`) minus 10 that were never or
always solved, pooled over the 1120b and 1121a episodes (`../data/step3/train31b_1122a_pool77_rates.json`): 3 never,
2 always, 5 at or below 10% or at or above 90%. Run 1122a trains on these 67 plus the mixed tasks from step 8, capped
at 4 tasks per repo.
