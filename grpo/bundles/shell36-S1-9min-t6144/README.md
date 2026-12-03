# shell36-S1-9min-t6144

Bundle for the next GRPO run (user, 2026-11-20): the S1 prompt with the budget line changed to 9 minutes, and the
S1F-t6144 settings for everything else. Created from the user's prompt text; not submitted.

| File | sha256 | Same as |
|---|---|---|
| agent.yaml | 4afa6b46 | shell36-S1, S1F-t6144 (run_command + submit_patch) |
| configs/sampling.yaml | 8356e7a5 | S1F-t6144: T 0.2, top_p 0.95, max_output_tokens 8192, thinking_budget 6144, include_thoughts |
| eval_config.yaml | ded01400 | S1F-t6144: 9 min, 36 tool calls, 48 turns, 240 s command timeout |
| prompts/system.md | d08ec95f | shell36-S1 (15dfe50d) with "8 minutes" -> "9 minutes"; none of the S1F additions |

Validated with `validate_bundle.py` (OK, 4 files, 1,061 bytes). For GRPO, rollouts sample at T 1.0 / top_p 1.0 and
count a pass within the 15,500-token budget used for 9-minute bundles.
