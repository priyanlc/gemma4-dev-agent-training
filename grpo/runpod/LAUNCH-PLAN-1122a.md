# Launch plan: GRPO run 1122a

Draft, 22 Nov 2026. Launch only after the pod screen ends, the 1122a task list is written and the user says go.

## Changes from 1121a

- **Pool.** The 67 kept tasks of the 1121a pool plus the mixed tasks (1-3 of 4 in-budget passes) of the 1122 screen,
  at most 4 tasks per repository: `/workspace/grpo/ids/train31b_1122a.txt`, 164 tasks (63 old + 101 new, 134
  repositories; screen stopped early at user request). 4 old tasks share a repository with the held-out set
  (instructlab__sdg, planetlabs__planet-client-python, spdx__tools-python; 10 held-out tasks): kept by user decision;
  report held-out results also on the 128 tasks outside those repositories.
- **Reward v3s** (`--reward v3s --token-budget 15500`): v3 plus 0.15 x pass x (1 - tokens_to_submit / 15500).
- **Row cap** `--max-row-tokens 18000`.
- **Init adapter** 1121a `step_010`.
- **Gradient clip `--max-grad-norm 0.1`** (was 0.03; user decision 22 Nov). In 1121a's first 6 steps the gradient
  norm was 0.003-0.016 on four steps and 0.141 / 0.158 at steps 2-3, so 0.03 cut those two steps about 5x. At 0.1
  ordinary steps are untouched and spike steps are cut about 1.5x. Adam normalises the step size, so this changes how
  much a spike step counts more than how far a step moves. Learning rate (2.5e-4), LoRA alpha (8) and the constant LR schedule (`--scheduler constant`, the default; user
  decision 22 Nov, cosine left for a later run) are unchanged.
- **Launcher fix.** `code-1122a/runpod/pod2/run_grpo31b_2pod.sh` pointed at `code-2pod/runpod/grpo31b.py` and would have
  launched 1121a's code; it now points at `code-1122a` (backup `run_grpo31b_2pod.sh.bak-1122-1940`).

## Before launch

1. DONE 22 Nov 23:10: `pool1122` added to `ROOTS` in `code-1122a/runpod/grpo31b.py` (backup `.bak-1122-2320`; the CPU-node
   rollout spec is built from ROOTS); `/workspace/grpo/data/factory/pool1122/tasks.jsonl` copied; all 164 ids load.
   1121a's sampling flags (IS clamp, concurrency 16, 13-min cap) are now explicit in the command. Pod 2: 1121a's
   step_009/step_010 unloaded (the new run reuses those names).
2. Stop pod 1's vLLM (screen server); start pod 2's training vLLM from `code-1122a/runpod/pod2/vllm_ctl_pod2.sh`.
3. Smoke test `smoke-1122-2313` (log `grpo31b-2pod.log` from line 564): 3 steps x 2 tasks (juju__python-libjuju-582
   from pool1122, cherrypy__cherrypy-1992 from the old pool) x 4 episodes, same flags. After it: unload its adapters
   from pod 2 before the launch.

## Command (pod 1)

```
bash /workspace/grpo/code-1122a/runpod/pod2/run_grpo31b_2pod.sh --run-name RTX6000-pilot-grpo31b-1122a \
  --bundle shell36-S1-9min-t6144 --train-ids /workspace/grpo/ids/train31b_1122a.txt \
  --reward v3s --token-budget 15500 --max-row-tokens 18000 \
  --init-adapter /workspace/grpo/runs/RTX6000-pilot-grpo31b-1121a/adapters/step_010 \
  --tasks-per-step 12 --episodes 8 --lr 2.5e-4 --warmup 0 --scheduler constant --max-grad-norm 0.1 --lora-targets mlp \
  --is-mode sequence_truncate --is-clip-min 0.33 --concurrency 16 --max-minutes 13 \
  --trim-padding --profile --max-hours 24 --max-steps 60
```

## Watch

`grad_norm` per step against 0.1, `probe/kl_step` (1121a: about 0.0004) and `probe/entropy` (about 0.16). Stop at the
first sharp entropy fall.

## Continuation 1122a2 (23 Nov)

- **Why.** The user asked to train past the 24 h cap (new cap to follow). The running process reads `--max-hours` once,
  so a second run picks up when 1122a stops on its cap (~23:50 UTC 23 Nov, after about update 16).
- **Speed weight 0.05** (`--speed-weight 0.05`, was 0.15; user decision 23 Nov). In 1122a the entropy probe fell every
  update, 0.162 -> 0.153 over updates 1-5 (about 1.2% per update), faster than 1121a (flat, 0.161-0.166) and 1120b
  (0.1525 -> 0.149 over 15 updates). The speed bonus rewards the shortest pass, the likely cause. Passes must still fit
  the 15,500-token budget. If entropy still falls about 1%/update in 1122a2, the next lever is a lower LR or a small beta.
- **Code** `code-1122a2` = `code-1122a` plus three options: `--step-offset` (step s samples the tasks of step s + offset
  of the seeded pool passes, so the passes continue where 1122a stopped), `--speed-weight` (sets
  `reward.WEIGHTS_V3S["speed"]`, read by both the trainer weights and the logged total reward; tested
  `[1.0, 0.3, 0.2, 0.05]`), and an hour cap re-read after every update from
  `/workspace/grpo/logs/RTX6000-pilot-grpo31b-1122a2.max_hours` (hours since 1122a2's start; write the user's cap
  there, no restart). Its launcher `code-1122a2/runpod/pod2/run_grpo31b_2pod.sh` points at `code-1122a2`.
- **Hand-over** by `/workspace/grpo/tmp-continue-1122a.sh` (pod 1, log `logs/continue-1122a.log`). Only on a clean
  hour-cap stop (`exit=0` and a "stopping after step k" line): stop the CPU-node episodes 1122a had prefetched, unload
  `step_000`..`step_080` from pod 2's vLLM (1122a2 reuses the names), wait for a free GPU, then launch. A crash or OOM
  is handled by hand.
- **Costs.** About 1-1.5 h (the prefetched batch is lost and the first batch cannot overlap training). Adam's moments
  restart (they are never saved). 1122a's first updates after the same restart ran about 30% above the settled
  `kl_step`.
- **Command** (k = 1122a's last update):

```
bash /workspace/grpo/code-1122a2/runpod/pod2/run_grpo31b_2pod.sh --run-name RTX6000-pilot-grpo31b-1122a2 \
  --bundle shell36-S1-9min-t6144 --train-ids /workspace/grpo/ids/train31b_1122a.txt \
  --reward v3s --speed-weight 0.05 --token-budget 15500 --max-row-tokens 18000 \
  --init-adapter /workspace/grpo/runs/RTX6000-pilot-grpo31b-1122a/adapters/step_<k> --step-offset <k> \
  --tasks-per-step 12 --episodes 8 --lr 2.5e-4 --warmup 0 --scheduler constant --max-grad-norm 0.1 --lora-targets mlp \
  --is-mode sequence_truncate --is-clip-min 0.33 --concurrency 16 --max-minutes 13 \
  --trim-padding --profile --max-hours 1000 --max-steps <60 - k>
```

- **Adapters** in `/workspace/grpo/runs/RTX6000-pilot-grpo31b-1122a2/adapters/`; its `step_000` is 1122a's `step_<k>`,
  so 1122a2 `step_N` = 1122a update k + N.
- **Watch** the entropy probe against 1122a's slope; flag below about 0.14, or more than 0.005 lost in one update.
