# Training stages of the GRPO adapter

The adapter is the end of a chain of eight runs. Each run starts from an adapter saved by the run before it. This
folder holds what is needed to rerun each one: the arguments the run recorded (`args/<run>.args.json`), the code
copy it ran from (`code/<name>/`, as on pod 1 under `/workspace/grpo/<name>`), and `launch_stage.py`, which turns the
recorded arguments back into trainer flags.

| Stage | Run | Starts from | Updates kept | Pool | Code copy | Launcher |
|---|---|---|---|---|---|---|
| 1 | 1120b | base model | 24 | `train31b_s1f.txt` (76) | `code/code-1120b` (on the pod: `code`) | `runpod/run_grpo31b.sh` (one pod trains and serves in turns) |
| 2 | 1121a | 1120b `step_024` | 10 | `train31b_1121a.txt` (77) | `code/code-2pod` | `runpod/pod2/run_grpo31b_2pod.sh` |
| 3 | 1122a | 1121a `step_010` | 7 | `train31b_1122a.txt` (164) | `code/code-1122a` | same |
| 4 | 1123a | 1122a `step_007` | 11 (30 were run) | `train31b_1123a.txt` (199) | `code/code-1123a` | same |
| 5 | 1125a | 1123a `step_011` | 16 | `train31b_1123a.txt` (199) | `code/code-1125a` | same |
| 6 | 1126a | 1125a `step_016` | 7 | `train31b_1126a.txt` (224) | `code/code-shortpen` | same |
| 7 | 1126b | 1126a `step_007` | 1 (6 were run) | `train31b_next_drop21.txt` (203) | `code/code-flatten` | same |
| 8 | 1127a | 1126b `step_001` | to be chosen | `train31b_next_drop21.txt` (203) | the repository's `grpo/` | same |

The pool files are in `gemma4-dev-agent-tasks/pools/`. The code copies exclude backups, notebooks and plans. The mapping
of run to code copy is by the copies' names and dates on the pod; `launch_stage.py` confirms that every recorded
argument of a run is a flag of its code copy.

## Rerun one stage

1. Machines as in `gemma4-dev-agent-infra`; tasks and rollout scripts as in `gemma4-dev-agent-tasks`.
2. Copy the stage's code copy to pod 1 at its original path, for example `code/code-1123a` to `/workspace/grpo/code-1123a`
   (stage 1: `/workspace/grpo/code`). Each copy's launcher starts the trainer from that path.
3. Make sure the starting adapter and the pool file exist at the paths in the stage's `args.json`.
4. Print the flags, with the number of updates to keep, and pass them to the stage's launcher:

       bash /workspace/grpo/code-1123a/runpod/pod2/run_grpo31b_2pod.sh $(python3 launch_stage.py 1123a --max-steps 11)

   From stage 2 on the launcher adds `--rollout-pod2` itself. The adapter after update N is `adapters/step_00N`.

## Decisions made by hand between stages

These were judgement calls during training and are part of the method.

- **Where each stage ends.** A run was stopped, and the next one started from an earlier or the last saved step, when
  its batches showed a problem: 1123a was continued from `step_011` because later steps shortened solves and then lost
  them; 1126b was continued from `step_001` after thinking per turn fell 15-30% below the same-task reference.
- **Stop rules** (checked each batch by `../ops-1127/stoprules.py`): median solve tokens under 5,000 in two batches
  (suspended on 26 Nov); same-task solve rate more than 8 points below the other batches over four batches; three
  updates in a row moving the KL from the base model by 0.008 or more; thinking over +15% with ten or more over-budget
  passes for three batches.
- **Out-of-memory restarts.** After a GPU out-of-memory crash the run was restarted with a lower `--max-row-tokens`.
- **Pool changes.** Tasks never or always solved were dropped and screened tasks added between stages; the lists are
  the record.

## What a rerun will not give

The same adapter bit for bit: episodes are sampled at temperature 1.0 through a vLLM server, so every update depends
on new samples. The original runs' adapters, arguments and logs are kept as the record of what was trained.
