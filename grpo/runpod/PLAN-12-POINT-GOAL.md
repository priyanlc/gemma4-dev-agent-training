# Plan: toward a 12-point local lead

Draft 23 Nov 2026, 12:05 UTC. Status 12:25 UTC: decision 1 taken (merge undone, run 1123a from 1122a `step_007`, pool 199
with 15 rare and 20 never-solved tasks, see `LAUNCH-PLAN-1123a.md`). Decisions 2 and 3: **on hold, user said to take no
action on the wider screen**; stages S1 and S2 are not started.

Goal (user, 23 Nov): a GRPO adapter that beats the base bundle (shell36-S1-9min-t6144, no adapter) by 12+ points on
tasks it never trained on, 4 seeds, paired, T 0.2.

## 1. Where the points have to come from

Held-out 138 tasks x 4 seeds, clock rule, tasks grouped by the base's own 4 seeds:

| Bucket | Tasks | Base | 1120b step_024 | Gain so far | Ceiling |
|---|---|---|---|---|---|
| Never solved by the base | 72 (52%) | 0.00 | 0.03 | +1.4 | +52 |
| Sometimes solved | 26 (19%) | 0.55 | 0.63 | +1.6 | +8.5 |
| Always solved | 40 (29%) | 1.00 | 0.95 | -1.4 | 0 |

+12 needs about: sometimes-solved 0.55 -> 0.85 (+6), 12% of never-solved attempts passing (+6), nothing lost on
always-solved. The training pool holds only sometimes-solved tasks, so today's training can reach about +6 at best.
This plan adds signal for the never-solved bucket by finding tasks that are solved rarely rather than never.

## 2. Measurement comes first

The 1122b merge moved 34 of the held-out set's sometimes-solved tasks into training. What is left untrained (104
tasks) has almost no sometimes-solved tasks, so the +6 from that bucket can no longer be measured there, and there is
no other representative untrained set: of 1,015 sound tasks, 47 have never been run and 18 of those share a
repository with the training pool.

- **Option A (recommended): un-merge.** Restart 1122b on the 164-task pool, everything else unchanged (Rule 1,
  18-minute cap, speed 0.10). Keeps the 138-task set with its base numbers (552 episodes already run) and the 1120b
  comparison; each new adapter then needs one evaluation run. 1122b's first batch contains held-out tasks
  (DKISTDC__dkist-453, benmoran56__esper-83); update 1 trains on them at about 13:25 UTC. Restart from 1122a
  `step_007` if decided before that, otherwise from the newest update and drop the few held-out tasks it trained on
  from the evaluation set. The screen below adds more tasks to the pool than the merge did.
- **Option B: keep the merge and build a fresh evaluation set** (new factory batch from repositories disjoint from
  every pool, then a base run and an adapter run on it). First lead number about 1.5-2 days later than option A, and
  no continuity with the 1120b result.

Evaluation runs go to the Spark once its screen ends (about 09:00 UTC 24 Nov; about 27 h per 552 episodes). Every
result is reported in the three buckets above, under the token rule and the clock rule.

## 3. The wider screen

Inventory of the 1,015 sound tasks (all rollout evidence on the CPU node, 11,716 episodes;
`notebooks/06-grpo/review-2026-11-23/evidence_tally.py`):

| Group | Tasks | What we know | Expected yield |
|---|---|---|---|
| In the 1122b pool | 198 | | |
| Half-screened (1-3 attempts) | 61 | 28 already have a pass; 4 are in the pool | about 20 mixed tasks |
| Never run | 47 | 33 repositories | about 13 mixed tasks |
| Known rare: under 15% of 8+ attempts | 33 | 13 in the pool, 7 held-out | 13 to add, no compute |
| Never solved in 4 attempts | 143 | 137 from pool1122 | about 39 have a true rate of 5% or more |
| Never solved in 12+ attempts | 257 | | about 31 at 5% or more; too expensive to find |

Yield estimates use a beta-binomial fit (a 0.20, b 0.22) to the 4-seed screen of pool1122 (138 / 31 / 32 / 33 / 126
tasks with 0-4 passes; fitted 140 / 35 / 28 / 34 / 123).

What existing data says about rare tasks (`rare_tasks.py`, 378 step-3 tasks x 12 base attempts at T 1.0: 192 never,
28 rare at 1-2 of 12, 62 mixed, 27 often, 69 always):

- Rare tasks look like mixed tasks, not like never-solved ones: median gold patch 10 lines and one fail-to-pass test
  (never-solved: 19 lines, 58% with two or more tests).
- Their passes come late: median 10,500 tokens and 32 of 36 calls (mixed 8,400 / 30, always 4,700 / 19), and 28% of
  them are a different fix from the gold patch. Their fails used all 36 calls 44% of the time.
- Nearly every attempt at a rare task writes a different patch (median 7-8 distinct in 8).
- In training, 39 groups of 8 on rare tasks: 62% had a pass and a fail (mixed tasks 89%), 38% all failed. Pass rate
  in training 15% against 13% for the base: no gain yet. Mixed tasks in training: 51% against 50%.

Stages:

- **S0, no GPU (hours).** Add the 13 known rare tasks to the next pool. Order stage S2 by task size, not by
  near-miss signals: on the 378 step-3 tasks (12 base attempts each) failed attempts edit the gold file first equally
  often on never-solved, rare and mixed tasks (74% / 72% / 71%, gold-line coverage 0.37-0.40), so near-misses do not
  predict a rare task; a gold patch of 10 lines or fewer does (about 22% of such never-or-rare tasks are rare, against
  8% of larger ones), and so does a single fail-to-pass test (19% against 8%). Also score the 143 never-in-4 tasks'
  attempts for hidden-test progress, to list tasks whose failed attempts differ in progress: the progress term (0.3)
  gives those a signal with no pass at all.
- **S1, about 340 episodes (3-5 h).** Bring the 61 half-screened tasks to 4 seeds and run the 47 never-run tasks at 4
  seeds. Expected about 30 new mixed tasks.
- **S2, about 1,400 episodes (14-20 h).** Re-screen the 143 never-in-4 tasks in rounds of 4 new seeds, up to 12 more,
  near-misses first; a task leaves the screen at its first in-budget pass. Expected about 40 rarely-solved tasks
  (12 more attempts find a pass on 28% of them).
- **Not now.** The 257 never-in-12 tasks: about 3,000 episodes for about 40 tasks, most with rates under 10%. If the
  never-solved bucket still does not move, these are the target for assisted attempts (rollouts started from part of
  a known-good solution; vault pages on prefix sampling, POPE, BREAD, Scaf-GRPO).

Protocol: adapter 1122a `step_007` (the policy 1122b started from), bundle shell36-S1-9min-t6144, T 1.0, top_p 1.0,
18-minute wall cap, pass counted within 15,500 tokens, new seeds (5 and up), subprocess sandboxes on the CPU node at
16 concurrent (32 with training; 48 concurrent crashed the node on 21 Nov, 64 filled its disk on 22 Nov).

GPU for the screen:

- **Share pod 2 (default, no new spend).** Pod 2 then serves 32 streams instead of 16; training rollouts slow down
  by an estimated 25% while the screen runs (about a day). Not measured at this mix.
- **A third GPU pod for about a day.** No slowdown of training. Needs the user to create the pod and to allow the
  endpoint key to be shared with it; about an hour of set-up.

Pool after the screen: every task with an in-budget pass rate between 1 in 16 and 85% over its T 1.0 evidence, at
most 4 per repository, held-out tasks excluded under option A. Expected size about 250 (164 + 13 + about 30 + about
40). Rarely-solved tasks give a mixed group less often (a 10% task: 57% of groups of 8), so they are capped at a
quarter of the pool at first. A new pool needs a restart from the newest adapter (about an hour, optimizer averages
reset), so the additions are batched: one restart after S1, one after S2.

## 4. Milestones

| When (UTC) | What |
|---|---|
| 23 Nov | Decisions; S0; S1 starts |
| 24 Nov morning | S1 done, pool v2 restart; Spark evaluation 1 starts (newest 1122b adapter) |
| 25 Nov | S2 done, pool v3 restart; evaluation 1 result in three buckets |
| 26-27 Nov | Evaluation 2; if the never-solved bucket is under +2, start assisted attempts on the never-in-12 tasks |
| 28 Nov on | L4 timing check and submission candidates (final submission 2 Dec 23:59 UTC) |

## 5. Decisions needed

1. Un-merge the held-out tasks (option A) or keep the merge and build a new evaluation set (option B)?
2. Screen on pod 2 alongside training, or on a third GPU pod?
3. Go for S0 and S1 now?
