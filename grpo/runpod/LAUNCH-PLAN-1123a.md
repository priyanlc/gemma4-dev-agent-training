# Launch plan: GRPO run 1123a

23 Nov 2026. Replaced 1122b at 12:20 UTC, before 1122b trained any update (see "Held-out tasks taken out"). User
decision 23 Nov ~12:10 UTC:
"add the 13 known rare tasks to the pool, also throw in some (20) never solved tasks in the pool (as the model
progresses in the RL run, it might learn to solve them)". Part of the 12-point goal (`PLAN-12-POINT-GOAL.md`).

## Changes from 1122b

- **Pool** `/workspace/grpo/ids/train31b_1123a.txt`, 199 tasks = 1122a's 164 + 15 + 20 (stats in
  `train31b_1123a_stats.json`; at most 4 per repository, no held-out repositories among the additions):
  - **15 known rarely-solved tasks:** pass rate above 0 and under 15% over 8 or more attempts, not held-out. There
    were 18 outside the pool, not 13 (5 of the 7 held-out rare tasks were already in the pool through the merge);
    3 are left out by the repository cap: wemake-services__wemake-python-styleguide-2897, tobymao__sqlglot-3855,
    tobymao__sqlglot-2658.
  - **10 never-solved tasks with partial progress:** failed attempts pass different shares of the hidden
    fail-to-pass tests, so the progress term (0.3) gives a signal before any pass: agronholm__smtpproto-2,
    matchms__matchms-759, scrapinghub__spidermon-397, streamlink__streamlink-5869, conan-io__conan-14795,
    macbre__sql-metadata-440, algorand__py-algorand-sdk-317, auth0__auth0-python-477,
    adafruit__Adafruit_CircuitPython_GPS-76, CleanCut__green-256.
  - **10 never-solved small fixes:** gold patch of 10 lines or fewer, one fail-to-pass test, the agent edits the
    gold file first in at least 75% of attempts (all cover the gold lines), 0 of 4 so far; the kind most likely to
    be rare rather than never: predicador37__pyjstat-31, gcaufield__MonkeyPack-25, patrickfuchs__buildH-80,
    googleapis__python-api-core-178, python-visualization__folium-1570, pre-commit__pre-commit-hooks-582,
    protolambda__remerkleable-2, chaostoolkit-incubator__chaostoolkit-aws-106, claudep__swiss-qr-bill-76,
    0b01001001__spectree-64.
  - Never-solved candidates were scored from stored attempts (`never_score.py`, 329 tasks, 2,084 attempts): one per
    repository, at most 25% of attempts capped, harmful or empty.
- **Wall cap 18 minutes from the first batch** (`--max-minutes 18`; 1122b got it by override from batch 2).
- **Init adapter:** 1122a `step_007`, the adapter 1122b started from. Adam moments restart.
- **Held-out tasks taken out** (user decision 23 Nov 12:25 UTC, "take them out"): the 34 held-out tasks merged for
  1122b are not in this pool (the 233-task list with them is kept as `train31b_1123a_with_heldout.txt`). 1122b's
  first batch held three of them (DKISTDC__dkist-453, benmoran56__esper-83, deepset-ai__haystack-8699), so 1122b was
  stopped before its first update and 1123a starts from `step_007`: no adapter in this lineage has trained on a
  held-out task, and the 138-task evaluation set with its base and 1120b numbers stays whole. Cost: 1122b's 50
  minutes of rollouts; the first 1123a update lands about when 1122b's second would have.
- Unchanged: Rule 1 (`--mask-capped`), speed weight 0.10, token budget 15,500, row cap 18k, LR 2.5e-4 constant,
  clip 0.1, 12 tasks x 8 episodes, IS sequence_truncate / clip-min 0.33, concurrency 16, 60 steps, no hour cap
  (`/workspace/grpo/logs/RTX6000-pilot-grpo31b-1123a.max_hours`; `.max_minutes` and `.mask_capped` also live).

## Cost to expect

About 1 task in 10 per batch is now a never-solved task (20 of 199) and about 1 in 9 a rare one (23 of 199). A
never-solved group trains nothing unless an attempt passes or the attempts differ in progress or empty patches; rare
groups had a pass and a fail 62% of the time in earlier runs.

## Code and hand-over

`/workspace/grpo/code-1123a` = `code-1122b` with the launcher pointing at it.
`/workspace/grpo/tmp-restart-1123a-now.sh` (log `logs/restart-1123a.log`) stops 1122b and its CPU-node episodes,
unloads `step_*` from pod 2 and launches:

```
bash /workspace/grpo/code-1123a/runpod/pod2/run_grpo31b_2pod.sh --run-name RTX6000-pilot-grpo31b-1123a \
  --bundle shell36-S1-9min-t6144 --train-ids /workspace/grpo/ids/train31b_1123a.txt \
  --reward v3s --speed-weight 0.10 --mask-capped --token-budget 15500 --max-row-tokens 18000 \
  --init-adapter /workspace/grpo/runs/RTX6000-pilot-grpo31b-1122a/adapters/step_007 \
  --tasks-per-step 12 --episodes 8 --lr 2.5e-4 --warmup 0 --scheduler constant --max-grad-norm 0.1 --lora-targets mlp \
  --is-mode sequence_truncate --is-clip-min 0.33 --concurrency 16 --max-minutes 18 \
  --trim-padding --profile --max-hours 1000 --max-steps 60
```

## Watch

- Per-task results of the 20 never-solved tasks as they come up: any in-budget pass, and progress spread.
- Share of groups with no reward spread (was 0-8% in 1122a); all-fail groups from the new tasks will raise it.
- Wall-cap share and masked share under the 18-minute cap; entropy probe (0.150 at 1122b's start).
