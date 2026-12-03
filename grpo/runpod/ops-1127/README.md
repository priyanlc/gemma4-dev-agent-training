# Run scripts, 26-27 Nov 2026 (runs 1126a, 1126b, 1127a)

Copies of what ran on pod 1 under `/workspace/grpo/` (there named `tmp-<file>`). The code in `grpo/pilot`, `grpo/rewards`
and `grpo/runpod/grpo31b.py` is the pod's `code-thinkfree`, which is the 1125a code with the three patches applied in order.

| File | What it is |
|---|---|
| `patch_shortpen.py` | 1126a: `--short-penalty`, 0.05 taken from a pass at or under the speed floor |
| `patch_flatten.py` | 1126b: `--flatten-all-fail`, a task with no pass among its episodes gives no signal |
| `patch_nothink.py` | 1127a: `--speed-action-budget`, the speed term and short penalty count non-thinking tokens only |
| `restart-v2.sh` | stop 1125a after `step_016`, launch 1126a |
| `restart-flatten.sh` | stop 1126a after `step_007`, launch 1126b |
| `stop-1126b.sh` | stop 1126b after `step_006` |
| `launch-1127a.sh` | launch 1127a from 1126b `step_001` |
| `stoprules.py` | the four stop rules, as read for 1127a |
| `ids/train31b_1126a.txt` | 1126a pool, 224 tasks |
| `ids/train31b_next_drop21.txt` | 1126b and 1127a pool, 203 tasks (`next_dropped21.txt` removed) |
| `ids/train31b_next_swap21.txt` | unused alternative, 224 tasks (`next_added21.txt` added) |

`grpo/review-2026-11-27/` holds the analysis behind 1127a: per-turn thinking of 5,878 stored attempts
(`think_extract.py`, `think_analyse.py`) and the non-thinking token thresholds (`think_thresholds.py`).

Not in the repository: `cpu_rollouts_pod2_1125.sh` and `factory/rollout_pilot_1125.py`, which live on the CPU node.
