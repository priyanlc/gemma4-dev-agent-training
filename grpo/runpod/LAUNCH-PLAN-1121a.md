# Launch plan: 1121a, two-pod GRPO with 12 tasks per step (draft, 2026-11-20)

Goal: three times more tasks per update than 1120b at a similar step time, by moving rollouts to pod 2 and
overlapping them with training on pod 1. Everything else stays as in 1120b unless listed under decisions.

## Why

1120b trains on 4 tasks per update. The adapter grows but the probe barely moves, and the per-step solve rate swings
with whichever 4 tasks were drawn: the update is averaged over too few tasks. Pod 1 also spends each step serving its
own rollouts (~25-28 min), then 6-8 min restarting vLLM and moving the model, then ~18 min training.

Measured on 1120b, steps 1-6 (trimmed padding): per 64 rows, no-grad pass ~260 s, training forward ~265 s, backward
roughly twice the forward, so ~18 min of training compute; step wall 48-55 min.

## Shape

| | 1120b (now) | 1121a (proposed) |
|---|---|---|
| Tasks per update | 4 | **12** |
| Episodes per task (G) | 8 | 8 |
| Rows per update (K = 2 turns per episode) | 64 | 192 |
| Rollouts | pod 1, between training phases | **pod 2, one step ahead, during training** |
| Rollout concurrency (CPU node) | 16 | 32 (to be checked in the smoke) |
| Rollout phase, estimated | 25-28 min | ~40 min (96 episodes at ~10 min mean, plus the 13-min tail) |
| Training phase, estimated | ~18 min + 6-8 min overhead | ~54 min, no vLLM restarts or model moves |
| Step time | ~52 min | **~56 min** (the longer of the two phases) |
| Episodes per hour | ~37 | ~100 |
| Steps in 24 h | ~28 | ~25 |
| Task draws in 24 h | ~112 | ~300 |

Alternative with the same cost: 16 tasks x 6 episodes. More tasks per update, but smaller groups give more groups where
every episode gets the same reward.

## Off-policy lag

With rollouts one step ahead, step n trains on episodes sampled by adapter n-1 (as 1120b does) while pod 2 already
samples step n+1 with adapter n-1, so episodes are at most one update old. TRL's sequence-mask importance sampling
already reweights by the sampler's own log-probs (clip 3), which is the correction for exactly this. At kl_step
~3e-4 per update, the ratio should stay near 1. Watch `sampling/importance_sampling_ratio/mean`; 1120b runs 0.84-0.98.

## Task pool and held-out set

- **Training pool:** tasks with mixed results (at least one pass and one fail out of 4 under reward v2) in tonight's
  S1-9min-t6144 screen, unioned with the 76-task S1F list. Expected ~90-110 tasks, each drawn ~3 times in 24 h.
- **Held-out set:** the factory's own held-out lists, 68 iter1 + 70 iter3 = 138 sound tasks, never screened and never
  in any training pool. Used only for evaluation.
- Another 75 sound tasks were never screened. Optional: screen them on pod 2 later to grow the pool (~2.5 h).

## Unchanged from 1120b

Bundle shell36-S1-9min-t6144, reward v2 with the 15,500-token pass budget, Dr. GRPO, beta 0, one update per batch,
sequence-mask IS clip 3, LoRA r16 / alpha 8 MLP-only, `--trim-padding`, LR 2.5e-4 constant, `--warmup 0`, AdamW,
KL probe with alarms at kl_step 0.01 (watch) and 0.05 (act), 24 h cap.

## Code changes (isolated copy `/workspace/grpo/code-2pod`; 1120b's code is not touched)

1. **`--rollout-pod pod2`:** the trainer stays on the GPU; no `to_cpu`/`to_gpu` and no vLLM restarts on pod 1.
2. **Adapter hand-off:** after each step the adapter is mirrored to `/workspace` (shared by both pods) and loaded into
   pod 2's vLLM at runtime (`/v1/load_lora_adapter`; pod 2's vLLM restarted once with runtime LoRA updates enabled).
   The load call runs on the CPU node, which already holds pod 2's endpoint key. No new keys move.
3. **`cpu_rollouts.sh` endpoint argument:** pick `gpu-endpoint-pod2.env` instead of `gpu-endpoint.env`.
4. **Prefetch:** the rollout function draws its own tasks (seeded, without replacement within a pass over the pool),
   starts step n+1's rollouts in a background thread, and returns step n's.
5. **Logging:** policy lag per step, rollout and training phase times, and pod 2's adapter name per episode, so a
   mismatch fails loudly.

## Timeline (UTC)

| When | Pod 1 | Pod 2 | Me |
|---|---|---|---|
| now - 03:00 21 Nov | 1120b continues | baseline screen finishes | write and unit-test the code changes |
| ~03:00 - 04:00 | 1120b | free | score the screen with reward v2; build the pool |
| ~04:00 - 09:00 | 1120b | held-out eval: base model, 138 tasks x 4 seeds | |
| ~09:00 - 14:00 | 1120b | held-out eval: latest 1120b adapter, same tasks and seeds | |
| ~14:00 | 1120b stops at its 24 h cap | vLLM restarted with runtime LoRA | |
| ~14:00 - 15:00 | smoke: 2 steps, 2 tasks x 2 episodes, both pods | serves the smoke | check hand-off, lag, IS ratio, concurrency 32 on the CPU node |
| ~15:00 | **launch 1121a** (24 h, to ~15:00 22 Nov) | serves rollouts | |

## Decisions (user, 2026-11-20: all four recommendations accepted)

1. **Shape:** 12 tasks x 8 episodes.
2. **Starting adapter:** fresh, unless the held-out eval shows 1120b beats the base model; then resume from 1120b's
   last adapter.
3. **Held-out eval temperature:** 0.2 (the bundle's own sampling).
4. **1120b:** runs to its 24 h cap at ~14:00 on 21 Nov.

Added 2026-11-20: the 73 never-screened sound iter1 tasks are screened on the Spark (same bundle and sampling, 40-min
wall cap for the Spark's slower decode), ETA 10:00-14:00 on 21 Nov; their mixed tasks join the pool.

## Changes on 2026-11-21 (user decisions; these override the sections above where they differ)

- **1120b ended early.** It stopped after step 24 at 10:18 UTC, when its rollouts and the held-out eval together hit
  the CPU node's 128 GB memory cap. `step_024` is its final adapter. Keep the CPU node at 32 concurrent episodes or
  fewer.
- **Held-out eval.** Base model on pod 2 (`results/heldout/grpo-base`), `step_024` on pod 1
  (`results/heldout/grpo-1120b-s24`), scored by `heldout/compare_heldout.py` on the clock rule and on a token rule
  that does not depend on CPU load. Decision 2 above is unchanged.
- **Reward v2.1.** `extra_submits` and `broad_test_runs` are logged, not charged (`rewards/REWARD-DESIGN.md`,
  `review-2026-11-21/`). Deployed to `/workspace/grpo/code-2pod`.
- **Pool.** `/workspace/grpo/ids/train31b_1121a.txt`, 77 tasks (40 iter1, 37 iter3, 58 repositories), built by
  `step3/build_pool.py --lo 0.15 --hi 0.85 --max-per-repo 8` from the S1F screen, the S1-9min screen, the Spark
  73-task screen and 1120b's episodes. One pass is about 6.5 steps at 12 tasks a step. The uncapped 89-task list is
  `train31b_1121a_all89.txt`.
- **Gradient clipping: `--max-grad-norm 0.03`** (was 1.0). Dr. GRPO's fixed divisor puts normal gradient norms at
  0.002-0.009, so 1.0 never clipped and the spikes at steps 4, 8, 12 and 24 (0.0125, 0.082, 0.166, 0.188) passed
  through. With 192 rows a step instead of 64 the normal norm may be lower still: check the smoke test and the first
  steps, and revisit the threshold if clipping fires on ordinary steps.
- **Loss stays Dr. GRPO.** In TRL 1.18.1 DAPO weights tokens the same way and differs only in the per-step scale;
  GRPO and SAPO average within each sequence and bring the length bias back.

- **Reward v3, effective-submit boundary, stratified turn sampling, per-row log** (user decisions after the external
  review, `rewards/REWARD-REVIEW-RESPONSE.md`; summary in `rewards/REWARD-DESIGN.md` section 0). These are the
  defaults of `grpo31b.py` in `/workspace/grpo/code-2pod` (`--reward v3 --sampler stratified`); the previous copy is
  `/workspace/grpo/code-2pod-bak-1121`. On run 1120b's episodes: no pass label changes, an edit turn is trained in 91%
  of episodes (17% before).
- **Importance weights measured** (no-update replay on pod 2, `review-2026-11-21/audit_rows.py`): 1 row of 378
  masked, effective sample size 80% of the rows, but long turns are down-weighted (mean weight 0.77 for the longest
  third at step 23, 0.86 for edit rows). `--is-mode` and `--is-clip-min` exist; the default is unchanged
  (`sequence_mask`, clip 3.0, no floor). With pod 2 sampling one step behind, the log-probability gap per turn will
  be larger than in the replay: watch `pilot/is_ess_share` and `pilot/is_weight_edit_rows`.

Launch command (pod 1, after the smoke test; add `--init-adapter` only if the held-out eval favours `step_024`):

```
bash /workspace/grpo/code-2pod/runpod/pod2/run_grpo31b_2pod.sh --run-name RTX6000-pilot-grpo31b-1121a \
  --bundle shell36-S1-9min-t6144 --train-ids /workspace/grpo/ids/train31b_1121a.txt --token-budget 15500 \
  --tasks-per-step 12 --episodes 8 --lr 2.5e-4 --warmup 0 --max-grad-norm 0.03 --lora-targets mlp \
  --trim-padding --profile --max-hours 24 --max-steps 60
```
