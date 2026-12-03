# 06-grpo: slim prompt + GRPO alignment

Plan: [Slim Prompt + GRPO Alignment Plan](https://claude.ai/artifact/RruuLyj2XwDYQ2piVQLRMT) (Claude Doc, 2026-11-18).

| Path | What |
|---|---|
| `rewards/detectors.py` | One detector per removed prompt rule, over a session (tool calls, final patch, hidden-test output) and the task (gold patch, FAIL_TO_PASS). `load_trace_calls` reads harness ATIF traces. No model calls |
| `rewards/reward.py` | `R = pass + 0.3 coverage + 0.2 localisation + 0.1 early_edit - min(0.3, costs)`; early_edit = first successful gold-file edit by call 12, linear to 0 at call 30; shaping zeroed when the patch breaks the build or regresses |
| reward v2 (2026-11-19) | From the review of 1,608 logged episodes (`review-2026-11-19/`, https://claude.ai/artifact/9pH7rC6iPfYyqTqPyrc3Zv): localisation on the first edit of existing source (`first_source_edit_in_gold_file`), test-file costs removed, `failed_edits` only when the edit itself errors (`edit_failed`), `extra_submits` only without an edit in between, `pip list/show` not outside, scratch 0.05. Pass label: rollouts run with a 13-minute wall cap and a 14,000-token budget to the first submit (`grpo31b.py --max-minutes --token-budget`, `episodes.episode_rewards(token_budget=)`). Efficiency term off by default. v1 code: `review-2026-11-19/reward-v1/` |
| `rewards/test_rewards.py` | Unit tests: `.venv/bin/python notebooks/06-grpo/rewards/test_rewards.py` |
| `rewards/frequency.py` | Step 1 (behaviour frequency) and step 5 (does the reward point toward passing) over the logged RunPod sessions in `backups/runpod-2026-11-17/cpu/results` |
| `data/ungradeable_tasks.json` | 116 factory tasks whose grader cannot run (pluggy missing etc.); excluded |
| `data/sessions_detected.jsonl` | Detector output per session (1,536 sessions) |
| `data/frequency.json` | Frequency table and validation counts |

Caveats:
- The logged sessions all ran with the full shell36 prompt, so rules the prompt enforced (full-suite runs, pip, looking outside /workspace) are rare here. Their real frequency under the slim prompt comes from step 2.
- `patch.diff` is the harness's submitted diff, which already strips test and config files, so "test file in final patch" reads 0. In rollouts, take the unstripped working-tree diff or use `test_file_writes`.
