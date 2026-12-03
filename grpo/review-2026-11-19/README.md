# Reward review, 2026-11-19

Inputs and scripts behind the GRPO Reward Review artifact (https://claude.ai/artifact/9pH7rC6iPfYyqTqPyrc3Zv).

| File | What |
|---|---|
| `episodes.jsonl.gz` | 1,614 episodes (step 3: 1,512; 31B pilot: 96; smoke: 6), one JSON per line: result row, `det` (detectors.detect), `rw` (reward.score), compact `calls` with detector flags, `patch`, hidden-test summary, F2P/P2P failure counts, gold info, per-turn sizes and log-prob sums |
| `extract.py` | Built the dataset on the RunPod CPU node from `results/step3` and `results/grpo31b` (needs `rewards/` beside it) |
| `lib.py` | Loader and helpers (`S3`, `PILOT`, `groups`, `boot`) |
| `v2.py` | Scratch prototype used for the artifact's numbers; superseded by the real code |
| `build_page.py` | Generates the artifact page (charts drawn from the measured numbers) |
| `train31b.txt` | The 76 training task ids |

Reward v2 was implemented on 2026-11-19 after the user's go (`rewards/`, `pilot/episodes.py`, `pilot/grpo_pilot.py`, `runpod/grpo31b.py`); `reward-v1/` holds the code as it was (the running pilot RTX6000-pilot-grpo31b-1119b uses v1). `episodes-v2.jsonl.gz` is the same 1,614 episodes re-scored with the v2 code.

| Check on the 1,608 analysed episodes | v1 | v2 code |
|---|---|---|
| Lowest pass / highest fail | 0.83 / 0.60 | 0.90 / 0.60 |
| Passes with the localisation bonus | 92.8% | 97.4% (73 gained, 0 lost) |
| Reward lost by a passing repro-first run vs gold-first | −0.30 | −0.08 |
| Edit calls flagged as failed | 436 | 251 |
| Mean cost per episode | 0.119 | 0.086 |
| Cost gap, a task's fails minus its passes | 0.065 | 0.073 |
| Within-group pairs whose order changes | | 7.3% |
| Passes over the 14,000-token budget | | 2 of 542 |
