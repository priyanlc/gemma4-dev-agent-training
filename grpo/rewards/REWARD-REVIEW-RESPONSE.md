# Response to the critical review of reward v2.1, and a plan for the next run

21 Nov 2026. Review: `~/Downloads/GRPO-Reward-Design-v2.1-Critical-Review.md`. Reviewed document:
`rewards/REWARD-DESIGN.md`.

The reviewer saw only the design document. This response checks each finding against the code, the installed TRL
source, 2,280 logged episodes and the saved Kaggle L4×4 run, then adds criticisms the review could not have made.

## 1. Summary

**The review's central judgement is right.** The reward recognises a good episode; the weak link is how that
judgement reaches the decisions that caused it. The data supports the reviewer's two critical issues, refutes three
of their smaller ones, and turns up one problem neither of us had seen.

| | Finding | Status after checking |
|---|---|---|
| 1 | Token budget counts to the first submit, the grader scores the last | **Real in the code, not exploited.** 4 of 398 passes used a later submit. Fix is cheap. |
| 2 | Only 2 of about 30 turns are trained | **Real and worse than stated.** An edit turn is trained in 16% of episodes. |
| 3 | Gold-patch bonuses are not verified progress | **Supported.** Among failures they barely track test progress, and they are higher on tasks that are never solved. |
| 4 | Importance-sampling mask may discard useful rows | **Supported, and growing.** Rows were zeroed in 8 of 24 steps, 7 of them in the last 11. Not logged per row. |
| 5 | Token budget leaves 5.5 s for tools | **Refuted.** 29 tokens/s is tokens per session second on Kaggle, tools included. My document was ambiguous. |
| 6 | Agent-caused failures may be excluded as errors | **Refuted.** The 2 excluded episodes of 768 were a full disk and a harness crash. Timeouts and turn caps are scored as fails. |
| 7 | Efficiency term is undefined at zero spread | **Refuted** (handled in code). Their second point stands: with two passes it rewards rank only. |
| 8 | `early_edit` may teach premature editing | **Not supported by the data,** but the term is worth 2% of the signal and can go. |

**What I would change before the next run, in order:**

1. Define one terminal boundary, the submit that captured the final patch, and use it for both the token budget and
   the training pool.
2. Log every trained row (length, kind of turn, importance weight, masked or not), and measure the masking on one
   saved step before launching.
3. Sample turns by kind, so the decision that fixed the bug is trained in most episodes instead of one in six.
4. Simplify the reward to verified outcomes: pass, verified test progress for failures, and a charge for an empty
   patch. Gold-proximity bonuses and habit costs become logged diagnostics.
5. Decide on a length term after the held-out comparison, and if one is added, make it absolute, not relative to
   the group.

Section 5 has the detail and section 6 the decisions that are yours.

## 2. How this was checked

| Source | Used for |
|---|---|
| Harness source (`swegemma/tools/execution.py`, `harness/agent_runner.py`) | Which submit is graded, when a session ends |
| TRL 1.18.1 source on the training pod (`grpo_trainer.py`) | Loss, importance-sampling mask |
| 768 training episodes of run 1120b and 1,512 base-model screen episodes, re-read from traces and model-call logs (`review-2026-11-21/audit_extract.py`) | Submit boundary, turn kinds, per-turn surprisal, fail-to-pass test progress |
| Kaggle L4×4 run of the S1 bundle, 58 public tasks, per-step timestamps (`results/kaggle-shell36-S1`) | Tokens against wall-clock time |
| Replay of reward variants on the training episodes (`audit_sim.py`) | What each proposed reward would have done |

"Signal share" is a term's share of the summed squared advantages, as in the design document.

## 3. The review's findings, one by one

### 3.1 Critical issue A: the first-submit boundary

**The reviewer is right about the code.** The harness says so in its own docstring: "The agent can submit multiple
times; only the final submission is evaluated." The session ends only when the agent replies without a tool call
after a submit. Our pass label counts generated tokens to the *first* submit.

**It has not been exploited.**

| | Training (766) | Screen (1,512) |
|---|---|---|
| Episodes with 2 or more submits | 33.4% | 29.4% |
| Patch edited between the first and last submit | 22 (2.9%) | 43 (2.8%) |
| Resolved episodes that relied on a later submit | 4 of 398 | 0 of 519 |
| Resolved and over 15,500 tokens, counted to first / last submit | 5 / 7 | 2 / 4 |
| Tokens generated after the first submit | 5.5% of all | 5.2% of all |

- The four late-fix passes used 8,175, 5,622, 12,693 and 11,004 tokens to their last submit, all inside the budget.
- There is no trend toward early submitting: episodes that edit past their first submit went from 3.7% in steps
  0-5 to 1.7% in steps 18-23.
- Most repeat submits are exact resubmissions with no edit in between.

**Action.** Use the *effective submit*: the first submit after the last successful edit, which is the one whose
patch is graded. Count tokens to it. Train only turns up to and including it. On run 1120b this changes no pass
label, so it costs nothing and closes the hole.

### 3.2 Critical issue B: 2 turns of 30

**Supported, with one correction.** The sampler draws K = 2 turns in total from a pool of the turns up to the first
submit plus one later turn. It is not two plus a third. The substance holds.

| Kind of turn (before the first submit) | Share of turns | Share of tokens | Mean tokens |
|---|---|---|---|
| Read (grep, sed, cat) | 72.4% | 56.0% | 225 |
| Check (run a script or `python -c`) | 14.5% | 21.7% | 434 |
| Edit | 7.6% | 17.8% | 679 |
| Submit | 3.1% | 3.2% | 297 |
| Test run | 2.1% | 1.1% | 146 |

- An episode has 29.7 turns before its first submit and 2.3 edit turns.
- With uniform sampling, **an edit turn is trained in 16.0% of episodes**, and any action turn (edit, check, test,
  submit) in 49.0%. In half the episodes both trained turns are reading.
- The information is concentrated. Measured as surprisal (minus the summed log-probability of a turn's sampled
  tokens), the top fifth of turns hold 66% of an episode's total.
- 3.4% of trained rows are turns after the first submit. They inherit the episode's reward, as the reviewer says.
  In most episodes that turn is the closing text reply. In the third of episodes that resubmit it can be a
  redundant submit, and passing episodes resubmit more often than failing ones (37% against 26%), so the row can
  reinforce resubmitting.

**Action.** Stratified sampling, section 5.3. Training every turn is not affordable: each turn is its own sequence
of up to 16,000 tokens, and 64 rows already take about 18 minutes.

### 3.3 Gold-patch proximity is not verified progress

**Supported.** I computed the reviewer's proposed measure, the share of fail-to-pass tests that pass, from the
hidden-test output of every failing episode.

| Check | Training | Screen |
|---|---|---|
| Tasks with 2 or more fail-to-pass tests | 38% | 47% |
| Failing episodes with some test progress | 19.6% | 17.9% |
| Mean test progress of fails with coverage 0 / partial / full (tasks with 2+ tests) | 0.34 / 0.15 / 0.41 | 0.14 / 0.18 / 0.21 |
| Share of those fails with any test progress, coverage 0 / partial / full | 42% / 29% / 70% | 20% / 40% / 40% |
| Inside one task's fails: bonus and progress move together / opposite | 5 / 4 groups | 18 / 9 groups |
| Fails collecting 0.5 or more of gold bonus | 18% of fails | 22% of fails |
| ... of those, share with zero test progress (2+ tests) | 30% | 58% |
| Passes with coverage 0 (the fix is somewhere else than gold) | 15.8% | 11.4% |

- Among failures, gold proximity is weakly related to test progress in the screen and shows no clear relation in
  training. More than half of the screen's high-bonus failures made no test progress at all.
- **Failing episodes on never-solved tasks collect more gold bonus (0.265) than failing episodes on tasks that are
  sometimes solved (0.228).** The bonus does not say a failure was close. This matches the 20 Nov finding that
  never-solved tasks fail on hidden-test details after editing the right place.
- The false negative is real too: one pass in seven in training, and one in nine in the screen, fixes the bug away
  from the gold hunks and gets up to 0.3 less than a gold-like pass.
- The reviewer's worked example happens, in milder form. In the 12 all-fail training groups, the best failing
  episode received an advantage of +0.19 on average and +0.57 at most; 3 groups gave more than +0.3.
- No resolved episode was flagged with a regression, so pre-existing test failures are not tripping the harm rule.
- **A measurement caveat that is also a bug.** The harm rule finds regressions by matching `FAILED` lines in the
  test output. That pattern misses pytest's `SUBFAILED` lines and test ids that contain spaces. My first pass at
  test progress reused it and read 83 failing episodes as "every fail-to-pass test passes". With a corrected
  parser the numbers above are consistent with the grader on all 2,278 scored episodes. The production detector
  misses 22 of 205 regressing episodes (11%).

**How much it matters.** Little, in the current mix: all-fail groups carry 1.2% of the signal. The bonuses mostly
act as an amplifier of pass inside mixed groups (section 3.8). That argues for removing them, since they add risk
without adding direction.

**Limit of the alternative.** Test progress is only informative on tasks with two or more fail-to-pass tests. On
the rest it is 0 for every failure.

### 3.4 `early_edit`

**The reviewer's worry is not borne out.** They asked for a test with the task held fixed; here it is.

| First gold-file edit | Pass rate, training | Pass rate, screen |
|---|---|---|
| By call 12 | 68.3% | 50.0% |
| Call 13-20 | 59.1% | 41.4% |
| Call 21-29 | 59.9% | 32.6% |
| Call 30 or later | 45.5% | 21.7% |
| Never | 12.2% | 3.4% |

- Inside a group, passing episodes edit the gold file 2.7 calls earlier than failing ones (95% interval 1.2 to
  4.3); in the screen 3.1 calls (1.5 to 4.8).
- Early editors do not make more failed edits (screen: 0.17 per episode against 0.18-0.21 later).
- The term only pays for an edit of a gold file, so blind early editing does not earn it.

This is association, not cause: an agent that finds the bug quickly edits early. The term carries 2.2% of the signal
and moved no behaviour. I would drop it for simplicity, not because it does harm.

### 3.5 The token budget and execution time

**Refuted, and the fault is my wording.** The design document said "the scorer's roughly 29 tokens per second",
which reads like a decode speed. It is the effective rate: generated tokens divided by the whole session's seconds.

Measured on the Kaggle L4×4 run (58 sessions, 2,073 agent steps):

| Quantity | Value |
|---|---|
| Generated tokens per session second | median 29.3 (quartiles 27.4 and 31.0) |
| Pure decode speed (per-step fit) | 35.1 tokens/s |
| Tools and prompt processing per step | mean 1.3 s, median 0.1 s |
| Share of step time spent generating | 83% |
| Error of "tokens / 29" in predicting seconds to first submit | 25 s mean absolute |
| Error of a turns-plus-tokens model | 24 s mean absolute |

- 540 s × 29.3 = 15,800 tokens, so 15,500 sits just inside a 9-minute session for a typical episode.
- A calibrated time model would call 1 training pass over 540 s where the token rule calls 5 over budget. The
  token rule is slightly the stricter of the two.
- The budget binds on about 1% of passes either way.

**What remains true.** Tool time has a long tail (the per-step fit explains 59% of the variance), the hidden tasks
are other repositories with other test suites, and Kaggle sandboxes have 2 vCPUs. A token budget is a proxy. I would
keep 15,500 and record the derivation correctly.

### 3.6 The efficiency term

- **Zero spread:** handled. `efficiency_terms` returns 0 for everyone when the standard deviation is below 1e-9.
  The document did not say so.
- **Rank only with two passes:** correct. Two passes always standardise to ±1, so work of 100 against 101 scores
  the same as 100 against 200. 7 of the 96 training groups had exactly two passes.
- The term was off in run 1120b and would have carried 0.1% of the signal.

I agree with the recommendation: if efficiency is rewarded, use an absolute, bounded measure with no division by
the group's spread. In replay, `0.15 × (1 − tokens / 15,500)` on passes carries about 5% of the signal, fifty times
the old term.

### 3.7 Behavioural costs

**Agreed, with one disagreement.**

- No cost changed a habit in 24 steps. None of them is scored by the competition. All are detected by pattern
  matching on shell text.
- I would stop charging all of them except `empty_patch`, and keep logging them.
- **Disagreement:** "enforce it in the sandbox instead". We do not control the scorer's sandbox. Enforcing a rule
  only in training would teach the agent an environment it will not meet. Logging without charging is the
  consistent choice.

### 3.8 Signal shares, cross terms and a gradient audit

**The cross terms, as asked.** The 72.7 / 19.8 / 7.5 split gives each term its own squared advantage plus half of
every cross term it is part of.

| | Share of summed squared advantage |
|---|---|
| Pass, own | 57.3% |
| Bonuses, own | 7.4% |
| Costs, own | 1.8% |
| Pass × bonuses | 21.1% |
| Pass × costs | 8.9% |
| Bonuses × costs | 3.6% |

All three cross terms are positive: bonuses and costs mostly push the same way as pass.

**On the gradient audit.** With clipping inactive (it fired on 0% of tokens in every step), the loss is linear in
each row's advantage. So the update is exactly the sum of a pass gradient, a bonus gradient and a cost gradient
computed on the same rows. The reviewer is right that their *norms* depend on the per-row gradients, which the
scalar shares do not see. An audit costs about two extra backward passes on one step, roughly 25 minutes of GPU. I
would run it only if the bonuses are kept; under the simplified reward there is nearly nothing left to decompose.

### 3.9 Group sampling

Agreed, and already done after the 21 Nov evaluation. The pool for the next run keeps tasks whose pooled solve rate
is between 15% and 85%, with at most 8 tasks per repository: 77 tasks, 93% expected mixed groups by the same
binomial formula the reviewer uses. I did not keep an allocation of very hard or mastered tasks: without a working
partial-credit or efficiency signal they produce almost no gradient.

### 3.10 Errored episodes

**Refuted.**

| Outcome | Training episodes | Treatment |
|---|---|---|
| Session timeout (13 min) | 45 | Scored as a fail |
| Turn budget exhausted | 38 | Scored as a fail |
| Tool-call budget exhausted (1), ended without a submit (1) | 2 | Scored as a fail |
| Disk full on the rollout node | 1 | Excluded |
| Harness worker crash | 1 | Excluded |

Agent-caused failures are counted. One opposite error exists: a screen episode whose *evaluation* failed on a full
disk was scored as a fail. That should be excluded, and the rollout script should check free disk space.

### 3.11 The importance-sampling correction

**The reviewer's suspicion is supported, and this is the finding I had missed.**

What the TRL code does in `sequence_mask` mode:

- It sums the per-token log-probability difference between trainer and sampler over the whole turn and
  exponentiates it. That is one weight per row.
- A row whose weight exceeds 3.0 is set to 0. There is no lower bound, so a small weight stays small.
- The sum grows with the length of the turn. A 679-token edit turn reaches the 3.0 limit at an average difference of
  0.0016 per token.

What the 24 steps of run 1120b show (only the minimum, mean and maximum per step were logged):

| | Steps |
|---|---|
| Steps where at least one row had weight exactly 0 (masked) | 8 of 24 |
| ... of those, in steps 14 to 24 | 7 |
| Steps where some row had weight under 0.1 | 13 of 24 |
| Largest surviving weight | up to 2.96, just under the limit |

Masking became more frequent as the adapter grew. The serving engine applies about 98.7% of an MLP adapter, so the
gap between trainer and sampler should widen with the adapter's size. If the long turns are the ones being zeroed,
the edit turns are the first to go. **That is a hypothesis; the per-row data to test it was never logged.**

**Action.** Log per row, and replay one late step before launching (section 5.2).

### 3.12 The proposed v3 formula

`R = S(1 + 0.15E) + (1 − S)(0.15Q) − 0.05I`, replayed on the 766 training episodes with the effective-submit rule:

| Reward | Pass share of signal | Correlation with pass-only (mixed groups) | Best fail vs worst pass | Largest advantage to a fail in an all-fail group |
|---|---|---|---|---|
| v2.1 as deployed | 72.3% | 0.961 | 0.60 vs 0.88 | 0.57 |
| Reviewer's v3 | 93.2% | 0.998 | 0.15 vs 1.00 | 0.04 |
| Pass + 0.3 Q on fails − 0.2 empty patch | 93.3% | 0.989 | 0.30 vs 1.00 | 0.17 |
| The same + 0.15 E on passes | 88.1% | 0.990 | 0.30 vs 1.00 | 0.17 |

I agree with its shape. Two adjustments: a larger charge for an empty patch (it can never pass, while any attempt
can), and E held back until the held-out comparison says length is a problem (section 5.5).

### 3.13 The test list and the three-variant experiment

- **Tests:** agreed. Section 5.6 lists the ones I would add.
- **Three 24-hour variants:** sound design, not affordable. One run occupies both GPUs for a day and the deadline is
  2 December. Section 6 proposes how to stage it.

## 4. Criticisms the review did not raise

1. **The trained post-submit turn can teach resubmitting.** Section 3.2. The pool deliberately includes one turn
   after the first submit. In the third of episodes that resubmit, that turn can be a redundant submit, and in a
   passing episode it gets the pass advantage.
2. **Long turns are probably under-trained by the importance mask,** and the decisive turns are the long ones (edit
   679 tokens, check 434, read 225). Section 3.11.
3. **Rows are not weighted by what they stand for.** Two turns represent an episode of 20 turns and one of 40 alike,
   so long episodes are under-weighted. Failing episodes are longer (31.4 turns against 28.2).
4. **Passes are ranked by resemblance to the gold patch.** Inside a group of passes, coverage and localisation
   favour the gold-like fix over an equally correct one elsewhere.
5. **The reward has a cliff and no slope for length.** Nothing changes between 2,000 and 15,499 tokens, then the
   pass disappears. Thinking per turn grew 23% on tasks seen twice.
6. **Every habit cost depends on pattern matching over shell text,** so each carries detector error on top of a
   weak signal. The harm rule's regression detector is a measured case: it misses 11% of regressing episodes
   (section 3.3).
7. **An infrastructure failure was scored as an agent failure** (one screen episode), and two full-disk events hit
   the rollout node. This is an operational risk for a 24-hour run.
8. **The design document had three errors** that misled the reviewer: the meaning of 29 tokens/s, the description of
   the two-turn sampler, and the missing zero-spread rule. Corrected in `REWARD-DESIGN.md`.

Outside the reward but worth stating: training samples at temperature 1.0, and the agent is judged at 0.2 with
top-k 64. A pass earned through exploration at 1.0 teaches something only if it shifts the 0.2 behaviour. The
held-out eval at 0.2 is the only measure of that.

## 5. Proposed design for the next run

### 5.1 One terminal boundary

- **Effective submit** = the first `submit_patch` after the last successful edit. An episode that never submits ends
  at its last turn.
- Pass counts when the episode is resolved and the tokens generated up to the effective submit are within 15,500.
- The training pool is the turns up to and including the effective submit. Nothing after it is trained.
- Change: `episodes.episode_effort`, `episodes.turn_pool`. Pass labels of run 1120b: none change.

### 5.2 See what is trained

- Log per trained row: episode, turn index, kind, tokens, importance weight, masked or not, advantage. Per step:
  effective sample size and the share of trained tokens lost to masking.
- **Before launching:** replay one late step of run 1120b (step 23, adapter `step_023`) through the trainer without
  an update and read the weights by turn length and kind. About 15 minutes on pod 2, which is idle now.
- Depending on the result: keep `sequence_mask`; or switch to `sequence_truncate` with a lower bound, which clips a
  weight instead of zeroing the row; or move to token-level weights.

### 5.3 Train the decisions that matter

Keep K = 2 rows per episode (the compute is fixed), but choose them by kind:

- Row 1: an edit turn, if the episode has one; otherwise another action turn (check, test, submit).
- Row 2: uniform from the remaining turns.

| | Uniform (now) | Stratified |
|---|---|---|
| Episodes with an edit turn trained | 16.0% | 89.7% |
| Episodes with any action turn trained | 49.0% | 99.9% |

**This changes the objective, and should be said plainly.** Unweighted, it gives the edit decision at least as much
weight as all the reading decisions together. The alternative is to weight each row by the number of turns it
stands for, which keeps the original objective and returns most of the weight to reading. I recommend the
unweighted version as a deliberate choice: the reward is about the patch, and the edit turn is where the patch is
decided.

### 5.4 Reward v3

```
R = pass + (1 − pass) × 0.3 × Q − 0.2 × empty_patch
```

| Term | Definition |
|---|---|
| pass | Resolved, and within 15,500 tokens at the effective submit |
| Q | Share of the task's fail-to-pass tests that pass. 0 if the tests could not run, the build broke, or another test regressed |
| empty_patch | The final patch has no source change |

- The harm rule's regression detector is replaced by the corrected parser.
- Removed from the reward, kept in the logs: coverage, localisation, early edit, and the costs for scratch files,
  failed edits, no check after edit, oversized patches, pip installs and calls outside the workspace.
- A pass is worth 1.0 wherever the fix is. The best fail is 0.30.
- In replay it tracks pass-only at 0.989, cuts the largest advantage handed to a failing episode from 0.57 to 0.17,
  and leaves 1 sign conflict in 582 episodes where v2.1 has 17. The only failures that reach 0.30 are episodes
  that resolved over the token budget.
- Cost: 47 of run 1120b's 76 tasks have a single fail-to-pass test. On such tasks failures differ only by the
  empty-patch charge. The pool rule (93% expected mixed groups) is what covers that.
- Q is read from the hidden-test output with the corrected parser, and set to 0 whenever the parse and the test
  summary disagree. The cleaner source is the grader's JUnit file, which the rollout script does not keep today.

### 5.5 Length

Wait for the held-out comparison of the base model against the step-24 adapter (about 15:35 UTC today).

- If the adapter generates more tokens or hits the time cap more often at the judged settings, add
  `+ 0.15 × pass × (1 − tokens / 15,500)`. About 5% of the signal in replay.
- If not, leave it out. Shorter thinking is a real risk: a public ablation of a similar agent fell from 48 solves
  to 23 with thinking disabled.
- Either way keep the guard that stops a run if thinking per turn falls below half the base model's.

### 5.6 Tests to add

| Test | Expected |
|---|---|
| Submit, edit, submit again | Tokens and trained turns run to the second submit |
| Submit, then resubmit with no edit | Boundary stays at the first submit; later turns are not trained |
| Fix in a file the gold patch does not touch | Reward 1.0 |
| Edit beside every gold hunk, tests still fail | Reward 0 |
| Two of four fail-to-pass tests pass, nothing else breaks | Reward 0.15 |
| Two of four pass and another test regresses | Reward 0 |
| Evaluation fails on the infrastructure | Excluded, not scored as a fail |
| Test output with a `SUBFAILED` line, or a failing id that contains spaces | Counted as a failed test |
| Stratified sampler on an episode with no edit turn | Falls back to another action turn |

### 5.7 Effort

| Step | Work | GPU |
|---|---|---|
| 5.1 boundary, 5.6 tests | about 1 hour | none |
| 5.2 row logging | about 1.5 hours | checked in the smoke test |
| 5.2 replay of one step | about 30 minutes | 15 minutes on pod 2 |
| 5.3 sampler | about 1 hour | none |
| 5.4 reward v3, with the corrected test-output parser | about 2 hours, including re-scoring the logged episodes as a check | none |

About half a day of work in total. The next run would start this evening (UTC) instead of mid-afternoon.

## 6. Decisions

1. **Replay one step on pod 2 now** to measure the importance-sampling mask? It stops pod 2's idle server.
2. **Bundle or stage?** The reviewer advises testing better sampling before changing the reward. My recommendation
   is to make all of section 5 in the next run. The replay shows v2.1 and v3 produce nearly the same advantages in
   mixed groups (0.961 and 0.989 against pass-only), so changing the reward adds little confusion, and the run is
   judged against the base model on held-out tasks, not against run 1120b. The cost is that a gain cannot be
   credited to one change.
3. **Sampler weighting:** unweighted (recommended, changes the objective) or weighted by turns represented.
4. **Q weight:** 0.3 (recommended) or the reviewer's 0.15.

## 7. Not doing

- **Training every turn of an episode.** About 15 times the training time per step.
- **Turn-level rewards now.** The reviewer's order is right: fix which turns are trained first.
- **Changing the loss.** Dr. GRPO already weights every token equally, and the reviewer agrees it should stay.
- **A three-variant ablation at 24 hours each.** Not before 2 December.

## 8. Reproduce

```
# on the rollout node, from /workspace/gemma4
python3 stage-screen/audit_extract.py results/audit-2026-11-21.jsonl

# locally
python -I review-2026-11-21/audit_analyse.py review-2026-11-21/audit-2026-11-21.jsonl.gz
python -I review-2026-11-21/audit_sim.py     review-2026-11-21/audit-2026-11-21.jsonl.gz
python -I review-2026-11-21/kaggle_time.py   results/kaggle-shell36-S1 /tmp/kaggle_time.json
```
