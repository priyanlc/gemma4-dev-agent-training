# Autoresearch: adapter training on the H200 (draft, 2026-11-11)

> Companion to `program.md` (bundle tuning). This file is the operational contract for the training loop that
> takes over after iteration 1's first manual round. Same discipline: one change per round, pre-registered
> prediction, a results row with guards, STATUS, kill rules. The human decided on 2026-11-11 that this loop owns
> training from that point.

## Active mode: one adapter variant per round, evaluated as a bundle

The agent edits the trainer's arguments and the data builder's filters (`factory/train_lora.py`,
`factory/build_sft.py` flags), never the bundle prompt or the harness. Every round produces one adapter under
`adapters/<round>/`, serves it from the H200 next to the base, and screens it on the held-out tasks against the
base reference. Rollout data (`results/iter1/roll-*`) is read-only input; new rollouts are a separate, human-ordered
step (expert iteration).

### Preconditions (the human handles these; confirm, do not fix)

| Precondition | Verify | Expected |
|---|---|---|
| H200 pod reachable | `ssh gpu nvidia-smi -L` | one H200 |
| CPU pod reachable, nothing running | `pgrep -f "factory/[r]ollout.py"` | empty |
| base reference exists | `results/iter1/heldout-base-{val,iter1}/results.jsonl` complete, seeds 1 2 | 224 graded sessions |
| noise floor measured | `results/iter1/heldout-base-s34-*` complete | base seeds 3 4 vs seeds 1 2 delta recorded in `docs/noise-heldout.md` |
| training data built | `data/iter1/sft/{sft.jsonl,pairs.jsonl,report.json}` | report counts match the rollout totals |
| train venv | `/opt/policy/train-venv/bin/python -c "import peft, trl"` | imports |

### Pre-flight (every round; STOP on any failure)

```bash
/opt/policy/train-venv/bin/python /workspace/factory/train_lora.py --sft <sft> --base <base> --out /tmp/dry --dry-run
```
Expect `special_ok: true` and row counts equal to the last round's unless the data changed on purpose.

## Goal

An adapter bundle that beats the prompt-only base on the held-out tasks by more than the noise floor on both
seeds, without the cost guards failing, then passes the sound111 confirm. Pick 1 for the competition is the first
adapter that KEEPs on sound111; pick 2 stays the best prompt-only bundle.

## Metric

Held-out paired screen: resolves on the 112 held-out tasks (37 validation + 75 SWE-rebench) × seeds 1 2, the
adapter bundle vs the base bundle on the same seeds and the same sampling (the bundle's, temperature 0.2).

| Verdict | Rule |
|---|---|
| PASS | delta ≥ noise margin (set from the base-vs-base run; expected about +8 of 224) AND not negative on either seed AND guards hold |
| REGRESS | delta ≤ −margin |
| CLOSE | otherwise |

Guards: p50 completion tokens ≤ base +10 %; at-cap share ≤ base +0.10; repeated identical calls in ≤ 5 % of
sessions; decode slowdown ≤ 1.4× (session seconds per token); ctx errors 0.

Cheap gates before the screen (minutes, stop the round if any fails): trainer report `keys_without_language_model_prefix == 0`,
`module_pairs == 410`, `adapter_bytes < 1 GiB`, `eval_loss_after < eval_loss_before`; smoke-load on 3 held-out
tasks: adapter listed in `/v1/models`, tool calls parse, no session with > 3 identical calls.

## Known baselines

Filled in by the first manual round: base held-out resolves per seed, p50 tokens, at-cap share; noise floor from
base seeds 3 4; the iter1 adapter's row.

## What you can modify (one axis per round, in this order unless a result says otherwise)

| Round | Axis | Values | Mechanism to predict |
|---|---|---|---|
| T3.1 | scale (alpha/r) | 0.25 vs 0.5 | lower drift on the W4A16 base; expect fewer loops, smaller gain |
| T3.2 | episodes per task | 1 vs 2 | less duplication, fewer rows |
| T3.3 | SFT + DPO | pairs on vs off | pairs ≥ 50 only; expect fewer failed edit_file calls |
| T3.4 | rank | 16 vs 32 | capacity vs KV cache (max_lora_rank) |
| T3.5 | thoughts in targets | kept vs dropped | deployment keeps thinking on; dropping risks a style mismatch |
| T3.6 | epochs / LR | 1, 2, 3 / 5e-5, 1e-4, 2e-4 | eval loss curve decides |
| T3.7 | filter strictness | max calls 24 vs 18; repeats 3 vs 1 | shorter, cleaner episodes |

Tier 3 (human order only): re-roll the pool with the best adapter (expert iteration round 2), new task sources,
the all-in adapter trained on the public tasks (pick 2 only, after a KEEP).

## Constraints

- Training and serving share one GPU: a round is serial (stop vLLM → train → restart with the adapter → screen).
  Never leave vLLM stopped at the end of a round.
- Never train on the 114 sound public tasks or the held-out ids. `build_sft.py` reads only the rollout dirs it is given.
- One pending adapter at a time on the H200 (`max_loras 2`: the base plus one adapter; a second adapter only for an
  explicit A/B the row names).
- Do not change the bundle prompt, tools or sampling: those belong to `program.md`.
- Every row reproducible: trainer args, data file hashes and the factory commit go in `train_report.json`.

## Logging & Reporting

Same three files as `program.md`: `results-train.tsv` (one row per round: round id, adapter path, axis, value,
rows, tokens, eval loss before/after, minutes, held-out resolves per seed, delta vs base, p50, at_cap, repeats,
verdict, note), `STATUS.md` (append-only, newest at top), `FRICTION.md`. Pre-register the row with the prediction
before training starts; fill the result after the screen; never edit a closed row.

## Operational realities (RunPod)

- The H200's `/workspace` is an S3-backed FUSE volume: no chmod/chown, no temp-file renames; write adapters to
  `/opt/policy/adapters/<round>` and copy to `/workspace/adapters/<round>` afterwards for persistence.
- vLLM lifecycle: `bash /workspace/policy/train-night.sh <sft.jsonl>` is the reference sequence (stop, smoke, train,
  copy, add `LORA_MODULES` to `/workspace/policy/env`, relaunch `boot.sh`); status in `/workspace/factory/night.status`.
- The CPU pod runs the screens: `./run-heldout.sh base|adapter` and `run-heldout-s34.sh` for the noise floor; results
  under `results/iter1/heldout-*`; sync every finished results dir to the Mac.
- `pkill -f` patterns must not appear elsewhere in the same command line (bracket trick: `rollou[t].py`), or the
  shell kills itself.
