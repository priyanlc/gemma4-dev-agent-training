# GRPO reward design (v3)

How one agent episode becomes one training number in the Gemma 4 31B GRPO runs.
Written 21 Nov 2026 against the code in this folder. Where this file and the code disagree, the code is right.

| | |
|---|---|
| Code | `rewards/detectors.py`, `rewards/reward.py`, `pilot/episodes.py`, `pilot/grpo_pilot.py` |
| Tests | `rewards/test_rewards.py` (13), `pilot/test_episodes.py` (13) |
| Version | **v3**, for run 1121a (section 0). Run 1120b trained on v2. Sections 1 to 5 describe v2.1; v3 still computes and logs every v2.1 term. |
| Evidence | `review-2026-11-19/` (v1 to v2), `review-2026-11-21/` (v2 to v2.1) |

## 0. Reward v3 at a glance

v3 follows an external review of v2.1 and an audit of 2,280 episodes (`REWARD-REVIEW-RESPONSE.md`). It is the
default: `grpo31b.py --reward v3 --sampler stratified`. `--reward v2 --sampler uniform` reproduces the older setup.

```
R = pass + (1 − pass) × 0.3 × progress − 0.2 × empty_patch
```

| Term | Value | Definition |
|---|---|---|
| pass | 0 or 1 | Resolved by the grader, with at most 15,500 generated tokens up to the effective submit |
| progress | 0 to 1 | Share of the task's fail-to-pass tests that pass, for an episode that did not pass. 0 when the test output cannot be read, the build broke, or another test regressed |
| empty_patch | 0 or 1 | The final patch changes no source |

A pass scores 1.0 wherever the fix is. The best fail scores 0.30, and only an episode that resolved over the token
budget reaches it.

**What changed from v2.1, and why**

| Change | Reason (run 1120b and the screen) |
|---|---|
| Coverage, localisation and early edit are logged, not rewarded | Among failures they barely tracked test progress; failures on never-solved tasks collected more of them (0.265) than failures on solvable ones (0.228); one pass in seven fixed the bug away from the gold hunks and was paid less |
| Habit costs are logged, not charged, except the empty patch | No habit moved in 24 steps; none is scored by the competition |
| Partial credit is verified test progress | It is what the grader measures. It exists on tasks with two or more fail-to-pass tests, 38% of run 1120b's tasks |
| **Effective submit** is the terminal boundary | The harness grades the last submit. The boundary is the first submit after the last edit that a submit captured. Tokens are counted to it and no later turn is trained. A resubmission with no edit in between does not move it |
| **Stratified turn sampling** | Of the K = 2 trained turns, the first is an edit turn when the episode has one (else another action turn), the second is uniform from the rest. An edit turn is trained in 91% of episodes; uniform sampling managed 17%. The rows are not re-weighted, so the edit decision deliberately gets about as much weight as all the reading together |
| Regression detection reads `SUBFAILED` lines and test ids with spaces | The old pattern missed 11% of regressing episodes |
| A grading failure on the infrastructure gives no verdict | One episode whose evaluation hit a full disk had been scored as a fail |
| Every trained row is logged to `rows.jsonl` | Kind of turn, tokens, summed log-probability gap, importance weight, advantage. TRL reports only the batch minimum, mean and maximum |

On run 1120b's 766 episodes v3 changes no pass label, carries 93% of its signal in pass, and tracks a pass-only
reward at 0.989 inside mixed groups.

Per step, v3 adds these metrics: `pilot/mean_r_*` (every term, rewarded or not), `pilot/rows_edit_share`,
`pilot/late_fix_share`, `pilot/is_masked_share`, `pilot/is_low_share`, `pilot/is_ess_share`, `pilot/is_tokens_kept`
and `pilot/is_weight_edit_rows`.

## 1. What the reward is for

The agent fixes a bug in a Python repository through shell commands and ends by calling `submit_patch`. The
competition scores one thing: do the hidden tests pass. The reward therefore has one primary term, **pass**, and
everything else is deliberately smaller.

The other terms exist for two reasons:

1. **Partial credit when nobody passes.** GRPO learns from differences inside a group of episodes on the same task.
   If all 8 episodes fail, pass gives no difference to learn from. Coverage, localisation and early edit say which
   failures were closer.
2. **Rules the prompt no longer states.** The slim prompt (bundle `shell36-S1-9min-t6144`) dropped a list of
   "never do X" rules to save tokens. Each dropped rule became a detector, and the ones that matter became costs,
   so the habit is trained instead of prompted.

## 2. The formula

```
R = pass
  + 0.3 × coverage
  + 0.2 × localisation
  + 0.1 × early_edit
  − min(0.3, sum of costs)
  + 0.1 × efficiency        (off unless the run is started with --efficiency)
```

| Term | Range of the weighted term | Asks |
|---|---|---|
| pass | 0 or 1 | Did the hidden tests pass, within the token budget? |
| coverage | 0 to 0.3 | How much of the gold fix's code did the patch touch? |
| localisation | 0 or 0.2 | Was the first real source edit in a file the gold fix changes? |
| early_edit | 0 to 0.1 | How early did the agent first edit a gold file? |
| costs | −0.3 to 0 | Which unwanted habits showed up? |
| efficiency | −0.05 to +0.05 | Among the passes of one task, who needed the least work? |

**A pass always outranks a fail.** The best possible fail scores 0.3 + 0.2 + 0.1 = **0.60**. The worst possible pass
scores 1 − 0.3 = **0.70**, or 0.65 with the efficiency term on. `test_pass_always_beats_fail` checks this.

## 3. From episode to reward

```
episode directory  s<seed>/<task>/
  traces/trace_<task>.json    every tool call and its output
  patch.diff                  the final patch
  test_output.txt             hidden-test output from the grader
  llm_calls.jsonl.gz          every model call with token ids and log-probs
  + its row in results.jsonl  resolved, error, seconds
        │
        ▼  detectors.detect(session, task)          plain counts and flags, no model calls
        ▼  episodes.episode_rewards(...)            unweighted fields: r_pass, r_coverage, r_localisation,
        │                                           r_early, r_cost, r_eff, plus costs, watched, effort
        ▼  grpo_pilot.reward_*  ×  REWARD_WEIGHTS   TRL sums six reward functions with weights
        │                                           [1.0, 0.3, 0.2, 0.1, 1.0, 0.1]
        ▼  advantage = reward − mean reward of the task's group
```

The detectors need the task's gold patch and its fail-to-pass test ids, so the reward can only be computed on
training tasks, never at inference.

## 4. The terms in detail

### 4.1 pass

`r_pass = 1` when the grader marked the episode resolved **and** the agent stayed inside the token budget.

- **Resolved** is the harness verdict: the agent's patch is applied in a fresh container, test and config files the
  agent touched are reset, the hidden test patch is applied, and the required tests must all pass.
- **Token budget** (`--token-budget`, 15,500 in the 31B runs): generated tokens up to and including the first
  `submit_patch`, or the whole episode if it never submits. The competition limits wall-clock time, but training
  rollouts decode at a different speed from the scorer, so a wall-clock limit would mean something different in
  training. 15,500 is 9 minutes at about 29 generated tokens per second of *session* time: the median measured on
  the Kaggle L4×4 run, with tool and prompt-processing time included. Pure decoding there is about 35 tokens per
  second (`review-2026-11-21/kaggle_time.py`).
- An episode that resolves over budget gets `r_pass = 0` and keeps its bonuses and costs, like any fail.
- An episode that errored (no verdict) gets no reward at all. See section 6.

### 4.2 coverage (weight 0.3)

Share of the gold fix's hunks that the agent's patch touches.

- Gold hunks counted: hunks outside test and docs files that change more than imports, comments or brackets. If
  that leaves nothing, any non-test gold hunk counts.
- Agent hunks counted: hunks in source files of the final patch. Test files and scratch files are excluded.
- A gold hunk is "touched" when an agent hunk is in the same file and within 3 lines of it.
- `coverage = touched gold hunks / gold hunks`, so a one-hunk fix scores 0 or 1 and a four-hunk fix moves in
  quarters.

### 4.3 localisation (weight 0.2)

1 when the first edit of **source that already existed** lands in a file the gold fix changes.

- "Already existed" means a gold file, or a file the final patch modifies without creating.
- Files the agent creates are skipped: repro scripts, new test files, anything new. Writing `repro.py` first does
  not forfeit the term. In v1 it did, and 7% of episodes wrote a repro first and passed as often as the rest.
- Test and config files are never counted as the first source edit.

### 4.4 early_edit (weight 0.1)

Based on the tool-call number `c` of the first **successful** edit of a gold file.

```
early_edit = 1                    if c ≤ 12
           = (30 − c) / 18        if 12 < c < 30
           = 0                    if c ≥ 30, or the agent never edited a gold file
```

It targets one failure seen on Kaggle hardware: exploring until the call cap and submitting nothing, or a late wrong
fix. A failed edit does not count as the first edit.

### 4.5 The harm rule

Coverage, localisation and early edit are all set to 0 when the patch does damage:

- **broke_build**: the patch changes source, the hidden-test output shows a syntax, import or collection error, and
  no test passed.
- **regressions**: a test outside the task's fail-to-pass list is reported failed or errored.

Costs still apply. In the base-model screen this fired on 12% of failing episodes, almost all of it regressions.

### 4.6 Costs

Each cost is a habit the slim prompt stopped forbidding. Their sum is capped at 0.3.

| Cost | Charge | Fires when |
|---|---|---|
| `empty_patch` | 0.20 once | The final patch has no source hunk (nothing, or only tests and scratch files). |
| `oversized` | 0.10 once | The patch changes more than 3 times the gold fix's lines, and more than 20. |
| `pip_installs` | 0.10 once | Any command runs `pip install`. |
| `outside_calls` | 0.05 each | A command touches a path outside the workspace (`/usr`, `/opt`, `site-packages`, …) or changes the environment with pip. `pip list` and `pip show` are free. |
| `scratch_files` | 0.05 once | The final patch contains a file the agent created that is not part of a fix: new, not a gold file, and at the repo root, or named like a repro or debug script, or not a Python file. |
| `no_check_after_edit` | 0.05 once | The agent edited and ran nothing after its last edit: no test, no script, no `python -c`. |
| `failed_edits` | 0.02 each | An edit command whose own edit failed: a traceback in the edit script, a shell or `sed` error, or a non-zero exit with nothing else in the command. A test that fails after a successful write does not count. |

Charges are once per episode ("once") or per occurrence ("each").

### 4.7 Watched, not charged

Still detected and logged as `pilot/share_*`, but free since v2.1:

| Behaviour | Detected as | Why it is free |
|---|---|---|
| `extra_submits` | A `submit_patch` with no edit since the previous submit. | Charged on 37% of passing and 26% of failing episodes in run 1120b. |
| `broad_test_runs` | A pytest, unittest or tox run that names no test file or node id. | Charged on 17% of passing and 10% of failing screen episodes. |

Both were penalising something passing episodes do more often. Removed earlier, in v2: charges for writing test
files (86% were tests added to an existing test file, more common in passes, and the scorer resets test files
anyway).

### 4.8 efficiency (weight 0.1, off by default)

Rewards the cheaper of several passes on the same task. It needs the whole group, so it is filled in after all 8
episodes are scored.

```
work = agent turns to the first submit + generated tokens to the first submit / 250
z    = (work − mean work of the task's passes) / their standard deviation
efficiency = 0.5 − sigmoid(z)        for a pass,   in (−0.5, +0.5)
           = 0                       for a fail, so giving up early earns nothing
           = 0 for everyone          when the task has fewer than two passes, or their work is identical
```

Example: three passes with work 20, 30 and 40 get +0.273, 0 and −0.273, which is ±0.027 after the 0.1 weight.

Run 1120b did not pass `--efficiency`, so the term was 0 throughout. Replayed on that run's episodes it would have
carried 0.1% of the training signal.

## 5. What the detectors count as what

The definitions that decide the terms above. All of them read shell commands, because the training bundle gives the
agent only `run_command` and `submit_patch`.

| Concept | Definition |
|---|---|
| Edit | A command that writes a file: a Python heredoc or `python -c` that calls `write_text`, `open(..., "w")` or `.write(`, or `sed -i`, `cat >`, `tee`, `git apply`, `patch -p`, or a redirect into a source or config file. Writes to `/tmp` and `/dev` are ignored. |
| Edit target | The file paths pulled out of that command, best effort: `Path("x")` and `open("x", "w")` in the script, the last file argument of `sed -i`, the target of `>`. |
| Check | A command that runs code: any test run, `python script.py`, `python -c`, `python -m something`, or a heredoc that does not write files. |
| Test run | A `pytest`, `python -m pytest`, `python -m unittest` or `tox` invocation. It is **targeted** when it names a `.py` file or a `::` node id, otherwise **broad**. |
| Protected file | What the grader strips or resets: `test_*.py`, `*_test.py`, any `.py` under `tests/`, `conftest.py`, `pytest.ini`, `pyproject.toml`, `tox.ini`, `setup.cfg`, `.pth` files. Same rule as the harness. |
| Source file of the patch | A file in the final patch that is neither protected nor scratch. |
| Gold file | A non-protected file changed by the gold patch. |
| Call number | 1-based position among the agent's tool calls. |

## 6. How training uses the reward

Settings of the 31B runs (`runpod/grpo31b.py`):

- **Group.** One step draws some tasks (4 in run 1120b, 12 planned for 1121a) and runs **G = 8** episodes of each,
  with seeds `1000 × (step + 1) + 1..8`, sampling at temperature 1.0 and top-p 1.0. The 8 episodes of a task are one
  group.
- **Rows.** An episode has about 30 agent turns and is not one token sequence, because earlier thoughts are dropped
  from the history. Each trained row is one turn. **K = 2** turns in total are sampled per episode, uniformly from a
  pool made of the turns up to and including the first `submit_patch` plus one random later turn. Both rows carry
  the whole episode's reward.
- **Advantage.** `advantage = R − mean R of the group`. Dr GRPO loss with `scale_rewards=False`: the advantage is
  not divided by the group's standard deviation. A group whose rewards are close together therefore produces small
  advantages and a small gradient.
- **Errored episodes.** Their reward fields are `None`. They are left out of the group mean and get advantage 0.
  The same applies to an episode with no usable turn.
- **Off-policy correction.** vLLM samples the turns and the trainer re-scores them. The per-token log-prob ratio
  between the two is applied as an importance weight (`sequence_mask`, clipped at 3.0). PPO-style clipping uses
  0.2 below and 0.28 above. No KL term (`beta = 0`).

### Worked examples

Computed with `reward.score`:

| Episode | pass | coverage | localisation | early_edit | costs | **R** |
|---|---|---|---|---|---|---|
| A. Clean pass: gold file edited at call 3, checked, one submit | 1 | 0.30 | 0.20 | 0.10 | 0 | **1.60** |
| B. Messy pass: gold edit at call 21, scratch file left, no check after the last edit, three extra submits | 1 | 0.30 | 0.20 | 0.05 | −0.10 | **1.45** |
| C. Near miss: half the gold hunks touched, gold edit at call 15, two failed edits | 0 | 0.15 | 0.20 | 0.083 | −0.04 | **0.39** |
| D. Wrong file, oversized patch | 0 | 0 | 0 | 0 | −0.10 | **−0.10** |
| E. Empty patch, scratch file left | 0 | 0 | 0 | 0 | −0.25 | **−0.25** |
| F. Right place but breaks two other tests, no check | 0 | 0 (harm) | 0 (harm) | 0 (harm) | −0.05 | **−0.05** |

In B the extra submits cost nothing under v2.1. In F the patch covers the whole gold fix, but the harm rule removes
all three bonuses.

A group made of A, B, C, C, D, E, E, F has mean reward 0.398, so the advantages are:

| A | B | C | C | D | E | E | F |
|---|---|---|---|---|---|---|---|
| +1.20 | +1.05 | −0.01 | −0.01 | −0.50 | −0.65 | −0.65 | −0.45 |

The two passes are pushed up hard. Among the fails, the near misses are left almost alone and the empty patches are
pushed down most.

## 7. What is logged

Per episode, in the run's `episodes.jsonl`: the six unweighted fields, `costs` (charged terms and amounts),
`watched` (uncharged counts), `effort` (turns and tokens to the first submit, tokens and thought characters per
turn), `first_gold_edit_call`, `over_budget`.

Per step, in `train_log.jsonl` and wandb:

| Metric | Meaning |
|---|---|
| `rewards/reward_*/mean`, `/std` | Each unweighted term over the step's rows |
| `reward`, `reward_std` | Weighted total |
| `pilot/pass_rate`, `pilot/pass_rate_in_budget` | Harness verdict, and what the reward counts |
| `pilot/passes_over_token_budget` | Resolved episodes that lost the pass to the budget |
| `pilot/share_<habit>` | Share of episodes showing each charged or watched habit |
| `pilot/gen_tokens_per_turn`, `pilot/thought_chars_per_turn` | Length guard |
| `pilot/groups_with_spread` | Share of groups whose rewards differ at all |
| `frac_reward_zero_std` | TRL's own count of groups with no spread |

## 8. What the evidence says so far

From 766 training episodes of run 1120b and 1,512 base-model screen episodes (`review-2026-11-21/`).

- **Pass carries the signal.** 72.7% of the summed squared advantages come from pass, 19.8% from the three bonuses,
  7.5% from costs. Where a group has both passes and fails, the advantage correlates 0.96 with a pass-only
  advantage.
- **The bonuses agree with pass.** In mixed groups, passes score higher on coverage in 52 groups and lower in 2;
  localisation 44 against 2; early edit 51 against 15.
- **Groups without a split are nearly dead weight.** All-pass and all-fail groups were 24% of episodes and 1.5% of
  the signal. Which tasks go into the pool matters more than the weights (`step3/build_pool.py`).
- **No habit moved.** On 20 tasks seen twice, the cost penalty went from −0.085 to −0.085 and every flag was flat.
- **Thinking got longer.** On the same 20 tasks, thinking per turn rose 23% and tokens to the first submit rose by
  about 900. No term resists this below the 15,500-token cut-off.
- **Weights are not the lever.** Dropping costs, switching efficiency on or adding an episode-level length cost
  each leave the advantage essentially unchanged.

## 9. Known limits

1. **Credit assignment.** The reward is per episode, but only 2 of about 30 turns are trained, picked at random. A
   turn charged for a scratch file is usually not the turn that wrote it. This is the likeliest reason the costs
   changed nothing.
2. **No effective length pressure.** The token budget is a cliff at 15,500 and caught 5 episodes in 24 steps.
   Efficiency is off, and too small to matter when on.
3. **Bonuses need the gold patch.** A correct fix in a different place from the gold fix gets pass but no coverage
   or localisation. Pass dominates, so the cost is small.
4. **Detectors read shell text.** Edit targets are found by pattern. An unusual way of writing a file can be missed,
   which would hide a localisation hit or a failed edit. The 19 Nov review fixed the cases found in 1,608 episodes.
5. **Tools.** Detection of gold edits assumes the shell-only bundle. A bundle with `edit_file` or `write_file` would
   need those calls' targets read as well.

## 10. Open design question

Each trained row is one turn, so a term can be charged to the turn that earned it: a length cost on that turn's own
tokens, a scratch-file cost on the turn that wrote the file, and sampling that favours such turns. That replaces
episode-level habit costs with turn-level ones. It is a change to `episodes.rows_for_episode` and to the detectors,
which would have to report call indices. Decision pending the held-out comparison of the base model against the
run 1120b adapter.

A critical review of this design, and the response with the changes proposed for the next run:
`REWARD-REVIEW-RESPONSE.md`.

## 11. Version history

| Version | Date | Change |
|---|---|---|
| v1 | before 19 Nov 2026 | The same formula and weights, with eleven costs, including two for touching test files and `scratch_files` at 0.10. Code kept in `review-2026-11-19/reward-v1`. |
| v2 | 19 Nov 2026 | After a review of 1,608 episodes: localisation judged on the first edit of existing source; test-file costs removed; `failed_edits` counts only errors from the edit itself; `extra_submits` counts only a submit with no edit since the last; `outside_calls` ignores `pip list` and `pip show`; `scratch_files` 0.10 to 0.05. The pass label gained its token budget. |
| v2.1 | 21 Nov 2026 | `extra_submits` and `broad_test_runs` logged, not charged. |
| v3 | 21 Nov 2026 | Section 0: pass, verified test progress, empty patch; effective-submit boundary; stratified turn sampling; corrected regression detection; per-row log. |

## 12. Checking a change

```
python rewards/test_rewards.py        # 13 tests
python pilot/test_episodes.py         # 8 tests, needs Python 3.10 or later
python -I review-2026-11-21/rw_eval.py  RUN/episodes.jsonl SCREEN/scored_v2.jsonl     # signal shares, term validity
python -I review-2026-11-21/rw_sim.py   RUN/episodes.jsonl                            # replay variants on real episodes (add yours to VARIANTS)
```

Before changing a weight or a cost, replay the variant with `rw_sim.py` and check three things: the best fail still
scores below the worst pass, the advantage still tracks pass in mixed groups, and the new term carries enough of
the signal to matter.
