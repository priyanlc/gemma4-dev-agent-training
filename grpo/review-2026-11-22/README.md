# Review of run 1121a and the held-out self-check, 22 Nov 2026

- `analyse.py`: reward v3 on 1121a steps 0-6 (signal decomposition, term validity, turn credit, IS weights). Reads
  `episodes.jsonl`, `rows.jsonl` and `train_log.jsonl` from the working directory (the episode and row dumps are
  gzipped beside it locally and not committed); `analysis.json` is its output. The within-group length evidence behind
  the v3s speed bonus comes from this review: passes are not longer per turn than non-timeout fails (-14 +- 92
  tokens/turn), passes use 2.5 fewer calls, all-pass groups vary about 2x in tokens to submit.
- `selfcheck_heldout.py`: does the agent's own final check predict the hidden tests? Run on the CPU node over the
  21 Nov held-out evaluation (138 tasks x 4 tries, base and 1120b step_024). Result: among episodes not stopped by a
  cap, a passing own check gives 55% / 55% hidden pass, a failing one 53% / 63%, no check after the last edit
  32% / 30%. Best-of-4 pickers: random 39.3 / 40.9, skip capped 42.8 / 44.2, + self-check 44.5 / 44.7, oracle
  47.8 / 49.3. Queued as the B1 discriminating-check reward for after 1122a.
