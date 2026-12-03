# shell36-S1-25min-t6144

Test bundle (user, 2026-11-20): shell36-S1-9min-t6144 with the time budget raised from 9 to 25 minutes, in both the
eval config and the prompt's budget line. Everything else is unchanged. For a Spark test on 5 consistently failed
tasks (`fail5_ids.txt`); not for submission (a 25-minute cap does not fit the scorer's 12-hour wall).

| File | sha256 | Same as |
|---|---|---|
| agent.yaml | 4afa6b46 | shell36-S1-9min-t6144 (run_command + submit_patch) |
| configs/sampling.yaml | 8356e7a5 | shell36-S1-9min-t6144: T 0.2, top_p 0.95, max_output_tokens 8192, thinking_budget 6144, include_thoughts |
| eval_config.yaml | bec0d52e | 9-min bundle with max_time_minutes 9 -> 25; still 36 tool calls, 48 turns, 240 s command timeout |
| prompts/system.md | ab14ad90 | 9-min bundle (d08ec95f) with "36 tool calls and 9 minutes" -> "36 tool calls and 25 minutes" |

Validated with `validate_bundle.py` (OK, 4 files, 1,063 bytes).

## fail5_ids.txt

Five iter1 factory tasks, five different repos, sound (gold passes, empty patch fails) and never resolved in any run:
S1 (step 3), S1F-t6144 and S1-9min-t6144 screens on the CPU node, plus earlier Spark rollouts (T2.33 seeds, and for
three of them the 80-call / 60-minute explore pilot).

| Task | Attempts, resolved | Mean seconds / calls (9-min screens) | Gold fix |
|---|---|---|---|
| tobymao__sqlglot-1470 | 14, 0 (incl. explore pilot) | 458 s / 34.7 calls | 2 files, 17 lines |
| ipython__ipykernel-1271 | 12, 0 | 430 s / 10.7 calls | 2 files, 30 lines |
| jpadilla__pyjwt-846 | 12, 0 | 458 s / 21.9 calls | 3 files, 19 lines |
| streamlink__streamlink-6455 | 13, 0 (incl. explore pilot) | 388 s / 20.4 calls | 2 files, 19 lines |
| amjith__fuzzyfinder-19 | 14, 0 (incl. explore pilot) | 223 s / 15.9 calls | 1 file, 22 lines |

## Result (Spark, 2026-11-20 18:47-19:30 UTC, local vLLM ~10 tok/s, seeds 1-2, T 0.2)

0 of 10 resolved. 9 of 10 episodes submitted before the 25-minute cap (sqlglot-1470 seed 2 hit the 48-turn cap with
no patch). Every failure is the same failing test with the same error as in all 9-minute screen episodes:

| Task | Why it fails | Fixable from the issue text? |
|---|---|---|
| amjith__fuzzyfinder-19 | correct fix, but named `case_sensitive` (the issue's word); hidden test calls `ignore_case=False` | no (name not in issue) |
| ipython__ipykernel-1271 | correct idea, keyword named `initial_ppid`; hidden test calls `ParentPollerUnix(parent_pid=...)` | no (name not in issue) |
| jpadilla__pyjwt-846 | fixes the reported error message; hidden test checks an unrelated `iat`-as-string bug fixed in the same PR | no |
| streamlink__streamlink-6455 | implements the issue's `--retry-max=-1`; maintainers chose `--retry-streams=0 --retry-max=0` instead | no |
| tobymao__sqlglot-1470 | parser fix right, never checks round-trip `.sql()`; generator adds parentheses | yes (a real agent miss) |
