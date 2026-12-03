# Launch plan: GRPO run 1125a

25 Nov 2026. Restart after run 1123a was stopped (attempts shortened from about update 13, solves fell from about
update 24) and after the external reward audit of the same day. Not launched until the user says go.

## Decisions (user, 25 Nov)

| | Decision |
|---|---|
| Start adapter | 1123a `step_011` (52 updates from base). Held-out, 138 tasks x 4 seeds against base: see "Evidence" |
| Turn limit | An attempt that hits the 48-turn limit gets the grader's verdict (was: no verdict under the token budget). Wall-clock timeouts under the budget still get none |
| Speed bonus | Weight 0.10, capped and floored: 0 at or under 4,000 tokens to submit, linear to full at 5,000, full to 10,000, linear to 0 at 15,500 |
| Scratch-file penalty | Not added (was approved 24 Nov, withdrawn after the audit); the `/tmp` prompt line is tested separately in the s21b L4 bundle |
| Learning rate | 2.5e-4 constant, unchanged |
| Stopping guard | Held-out check every 5 updates: one seed of the 138 held-out tasks at 16 concurrent attempts beside the training rollouts, nothing paused (see "Held-out check"); stop or roll back on a repeatable decline. Secondary alarms: median solve length under 5,000 tokens, thinking per turn falling, probe KL from base accelerating |
| 1121a `step_010` held-out evaluation | On hold |

## Changes from 1123a (code `/workspace/grpo/code-1125a` = `code-1123a` + `tmp-patch_1125a.py` + `tmp-patch_1125a_floor.py`)

- `rewards/reward.py`: `speed()` takes a knee and a floor (`WEIGHTS_V3S["speed_knee"]`, `["speed_floor"]`); without
  them it is the 1123a form.
- `pilot/episodes.py`: Rule 1 (`--mask-capped`) covers the wall clock only; reads `junit.xml` when the episode has one.
- `rewards/detectors.py`: test progress is read from the grader's per-test report when present. From text it is
  "unknown" unless the output is complete (final summary line, every counted failure named, enough passes counted);
  parametrised ids are told apart; task ids cut off inside `[param]` match by prefix; a failed parametrisation that
  no required id names puts its whole test in doubt (counted failed).
- `pilot/rollout_pilot.py` (CPU node: `factory/rollout_pilot_1125.py`, called by `cpu_rollouts_pod2_1125.sh`): saves
  the grader's JUnit XML as `junit.xml` for every graded attempt. The old driver and script are untouched.
- `runpod/grpo31b.py`: `--speed-knee`, `--speed-floor ZERO FULL`, `--cpu-script`.
- Tests: `rewards/test_rewards.py` 19, `pilot/test_episodes.py` 15 (run with `tmp-runtests.py`; the pod has no pytest).
- Replay of 1123a's 2,976 attempts through the new code (`tmp-replay_1125a.py`, before the floor was added): 128
  no-verdict attempts become fails, progress rises on 61 attempts (9 tasks) and falls on none, 20 fails have unknown
  progress; new and logged advantages correlate 0.96.

Unchanged: pool `ids/train31b_1123a.txt` (199 tasks, no held-out task), bundle `shell36-S1-9min-t6144`, 12 tasks x 8
attempts, token budget 15,500, 18-minute wall cap, row cap 18k, clip 0.1, IS `sequence_truncate` with clip-min 0.33,
MLP-only LoRA r16 / alpha 8, 2 turns per attempt (stratified), no KL term, no warm-up.

`--step-offset 11`: the seeded task schedule goes on where 1123a stood after update 11, so the first batches hold the
tasks 1123a drew for its batches 12, 13, ... (which `step_011` has not trained on in this pass).

## Command

Pod 2's vLLM must run with `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True VLLM_GENERATION_CONFIG=vllm` and no `step_*`
adapter loaded; pod 1's GPU must be free.

```
bash /workspace/grpo/code-1125a/runpod/pod2/run_grpo31b_2pod.sh --run-name RTX6000-pilot-grpo31b-1125a \
  --bundle shell36-S1-9min-t6144 --train-ids /workspace/grpo/ids/train31b_1123a.txt --step-offset 11 \
  --reward v3s --speed-weight 0.10 --speed-knee 10000 --speed-floor 4000 5000 \
  --mask-capped --token-budget 15500 --max-row-tokens 18000 \
  --init-adapter /workspace/grpo/runs/RTX6000-pilot-grpo31b-1123a/adapters/step_011 \
  --tasks-per-step 12 --episodes 8 --lr 2.5e-4 --warmup 0 --scheduler constant --max-grad-norm 0.1 --lora-targets mlp \
  --is-mode sequence_truncate --is-clip-min 0.33 --concurrency 16 --max-minutes 18 \
  --cpu-script cpu_rollouts_pod2_1125.sh --trim-padding --profile --max-hours 1000 --max-steps 60
```

## Smoke test before launch

Same command with `--run-name smoke-1125-HHMM --train-ids /workspace/grpo/ids/smoke_1122a.txt --tasks-per-step 2
--episodes 4 --max-steps 2 --max-hours 4` and no `--step-offset`. Checks:

1. Rollouts come back through `cpu_rollouts_pod2_1125.sh` with no driver errors.
2. `junit.xml` is saved beside `test_output.txt` for graded attempts, and the verdicts are unaffected.
3. Reward terms in `episodes.jsonl`: `r_speed` follows the capped and floored shape for the passes; a turn-capped
   attempt (if one occurs) has a verdict.
4. An update trains (finite loss and gradient norm), `step_001` is saved and loaded on pod 2.
5. The probe reports KL and entropy.

## Watch during the run

- Median tokens to submit of the solves, and the share at or under 4,000 and over 10,000 (start: 2% and 24%).
- Thinking characters per turn (about 800 to 1,000 at `step_011`).
- Share of groups with no reward spread; turn-limit share (4.5% in 1123a, now fails).
- Probe KL from base (0.021 at `step_011`; the decline began near 0.06) and entropy (0.155).

## Held-out check (user decisions 25 Nov: one seed, no pause, no validation run)

After updates 5, 10, 15, ...: on the CPU node, `bash run-tripwire.sh RTX6000-pilot-grpo31b-1125a step_005` (then
`step_010`, ...). It copies that step's bundle, adds `top_k: 64` (the training server runs with
`--generation-config vllm`, which drops the model's default top_k 64 that the stored held-out results were sampled
with), loads the adapter on pod 2 under its own name (`ho_1125a_step_005`), and runs seed 1 of the 138 held-out
tasks at 8 + 8 concurrent attempts beside the run's 16 training attempts (CPU-node total 32). Nothing is paused or
restarted. Results `results/heldout/grpo-1125a-s05-seed1`; compare with `grpo-base` and `grpo-1123a-s11` on the same
(task, seed) pairs (`stage-screen/compare_heldout.py`), reading the **token rule**: the GPU is shared, so the clock
rule is not comparable, and the training batch running at the time gets more 18-minute no-verdict attempts.
One seed is a tripwire: it shows a drop of about 8 points or more, not a change of 2 to 3. On a bad check, run all
four seeds on that adapter before rolling back.

## Open points

- The tripwire has not been run at full size; the first check will show how long it takes and how much it slows the
  training batch beside it.
- Public Kaggle scores of the two adapter submissions (0.13 and 0.15) are below the same agent without an adapter
  (0.18, 0.20). An adapter from this run should be judged on the L4 kernel as well as on held-out tasks before it
  takes a submission slot.
