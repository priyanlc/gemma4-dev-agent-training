# Launch plan: GRPO run 1122b

23 Nov 2026. Replaces 1122a (stopped after its next saved update) and the planned 1122a2 hand-over. User decisions
23 Nov ~11:00 UTC: merge the held-out pool, mask capped episodes (Rule 1), speed weight 0.10, restart after the
current update.

## Changes from 1122a

- **Pool** `/workspace/grpo/ids/train31b_1122b.txt`, 198 tasks: 1122a's 164 plus 34 held-out tasks with mixed
  outcomes (1-7 of 8 passes over the base and 1120b step_024 held-out evaluations, T 0.2), at most 4 per repository,
  old tasks first. Trimmed by the cap: idaholab__MontePy-723, idaholab__MontePy-398. Of the 138 held-out tasks, 67
  were never solved and 35 always solved; those stay out (no learning signal). Stats in `train31b_1122b_stats.json`.
- **Rule 1 masking** (`--mask-capped`, new in `code-1122b`): an episode the harness stopped on the 13-min wall clock
  or the 48-turn limit gets no verdict (all reward fields None, advantage 0, out of the group baseline) when its
  generated tokens to the effective submit (whole episode without one) are within `--token-budget` 15,500. Over the
  budget, without a budget or without a token count it stays a fail. Reason: rollouts decode ~18 tokens/s against
  ~29 on the scorer, so most wall-capped episodes were cut off by our server (DeepSWE compact filtering), while
  genuinely slow ones stay penalised (Nebius §5.2). On 1122a's 672 episodes: 121 timeouts + 11 turn-limit
  episodes masked (19.6%), 4 over-budget timeouts kept as fails. `episodes.capped_under_budget`, logged as
  `pilot/share_masked_capped`; `pilot/share_wall_clock_cap` is still measured before masking.
- **Speed weight 0.10** (`--speed-weight 0.10`; 1122a 0.15, 0.05 had been set for 1122a2).
- **Token-budget pass rule unchanged:** a pass over 15,500 tokens to the effective submit is a fail.
- **Init adapter:** 1122a's newest `step_k` (the update after which it was stopped). Adam moments restart.
- **No hour cap** (`--max-hours 1000`); write the user's cap to
  `/workspace/grpo/logs/RTX6000-pilot-grpo31b-1122b.max_hours` (hours since 1122b's start), no restart needed.
- Everything else as 1122a: LR 2.5e-4 constant, warmup 0, clip 0.1, MLP-only LoRA r16/α8, 12 tasks × 8 episodes,
  IS sequence_truncate / clip-min 0.33, concurrency 16, 13-min cap, row cap 18k, 60 steps.

## Code

`/workspace/grpo/code-1122b` = `code-1122a2` (`--step-offset`, `--speed-weight`, the max-hours file) plus Rule 1:
`pilot/episodes.py` (`capped_under_budget`, `rows_for_episode(..., mask_capped)`), `pilot/grpo_pilot.py`
(`PilotConfig.mask_capped`, episode log field, metric), `runpod/grpo31b.py` (`--mask-capped`), launcher
`runpod/pod2/run_grpo31b_2pod.sh` pointing at `code-1122b`. Tests: `pilot/test_episodes.py` 15 pass (new
`test_rule1_masks_capped_episodes_within_the_budget`). TRL 1.18 zeroes the advantage of rows whose rewards are all
None (`grpo_trainer.py` unscorable_mask), so an all-masked group trains nothing.

## Hand-over

`/workspace/grpo/tmp-restart-1122b.sh` (pod 1, log `logs/restart-1122b.log`): waits for 1122a's next `step k probe`
line and the mirrored `step_k` adapter, kills the 1122a trainer and its prefetched CPU-node episodes, unloads
`step_000`..`step_080` from pod 2, waits for a free GPU, then launches:

```
bash /workspace/grpo/code-1122b/runpod/pod2/run_grpo31b_2pod.sh --run-name RTX6000-pilot-grpo31b-1122b \
  --bundle shell36-S1-9min-t6144 --train-ids /workspace/grpo/ids/train31b_1122b.txt \
  --reward v3s --speed-weight 0.10 --mask-capped --token-budget 15500 --max-row-tokens 18000 \
  --init-adapter /workspace/grpo/runs/RTX6000-pilot-grpo31b-1122a/adapters/step_<k> \
  --tasks-per-step 12 --episodes 8 --lr 2.5e-4 --warmup 0 --scheduler constant --max-grad-norm 0.1 --lora-targets mlp \
  --is-mode sequence_truncate --is-clip-min 0.33 --concurrency 16 --max-minutes 13 \
  --trim-padding --profile --max-hours 1000 --max-steps 60
```

The 1122a2 watcher (`tmp-continue-1122a.sh`) was stopped before this; `code-1122a2` is kept but unused.

## Launched, and the 18-minute wall cap (23 Nov)

- **Launched 11:30 UTC** from 1122a `step_007` (1122a stopped after update 7); log `grpo31b-2pod.log` from line 843.
  Start probe: kl_base 0.0068, entropy 0.1501.
- **Wall cap 13 -> 18 minutes** (user decision 23 Nov 11:39 UTC, after the reward review in
  `notebooks/06-grpo/review-2026-11-23/`): `echo 18 > /workspace/grpo/logs/RTX6000-pilot-grpo31b-1122b.max_minutes`.
  `code-1122b/runpod/grpo31b.py` reads that file (and `<run>.mask_capped`, 0 or 1) at the start of every
  `pod2_runner` call (`live_overrides`, added before launch; defaults unchanged without the files). Batches 0 and 1
  were started at 13 min; batch 2 onwards runs at 18.
- **Why.** Tool time is negligible (5 s of a 612 s session) and pod 2 decodes 19.5 tok/s per stream against 35.1 on
  the scorer, so the 13-min cap hit at a median 427 Kaggle-equivalent seconds, 114 s short of 9 minutes (4 of 136
  capped episodes already over). At 18 min about 127 of 136 would reach the 15,500-token budget and get a verdict by
  the token rule; Rule 1 then masks only what is still cut off under budget. Rule 1 alone at 13 min drops 37% of the
  squared advantage and turns 13 of 68 mixed groups into all-pass groups.
- **Cost.** Episodes do not stop at the token budget, so capped ones run on towards 18 min: up to about +10% session
  time, about 6 minutes per update.
- **Review findings to remember:** the speed term separates a group's passes by 0.037 reward (1.8% of absolute
  advantage at 0.15, 1.2% at 0.10), so its weight barely matters and it is not the cause of the entropy fall; thinking
  per turn is up 39% from 1120b to 1122a on shared tasks with the pass rate flat.

## Evaluation

The held-out set is no longer held out. New evaluation set: Spark-screen (screen1122) tasks kept out of every pool,
plus the 104 held-out tasks not merged (67 never, 35 always solved, 2 trimmed) as a regression check.

## Watch

- `pilot/share_wall_clock_cap` against 1122a's 7-27%: masking removes most of the time-cap penalty.
- Tokens to submit, calls and turns per episode: act if they rise more than ~15% over 1122a.
- Entropy probe slope against 1122a's ~1.2% per update; grad norm against 0.1; `share_masked_capped` ≈ the
  under-budget capped share.
