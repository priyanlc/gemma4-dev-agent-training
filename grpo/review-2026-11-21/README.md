# Reward v2 re-evaluation, 21 Nov 2026

Reward v2 (`rewards/reward.py`) checked against run RTX6000-pilot-grpo31b-1120b (24 steps, 766 scored episodes in 96
groups of 8, `episodes-1120b.jsonl.gz`) and the S1-9min screen (1,512 base-policy episodes, 378 tasks x 4 seeds,
`results/step3-s1-9min-t6144/scored_v2.jsonl` on the CPU node).

    python -I rw_eval.py  episodes.jsonl scored_v2.jsonl                      # signal shares, term validity, revisits
    python -I rw_eval2.py episodes.jsonl scored_v2.jsonl train31b_s1f.txt train31b_s19_mixed.txt   # tokens, pool, harm rule
    python -I rw_sim.py   episodes.jsonl                                      # reward variants replayed on the episodes
    python3 stage-screen/heldout_effort.py results/heldout/A results/heldout/B   # on the CPU node: paired thinking length

"Signal share" = share of the summed squared advantages (reward minus the group mean; Dr GRPO, no std scaling).

| Finding | Number |
|---|---|
| Signal carried by pass / coverage+localisation+early / costs | 72.7% / 19.8% / 7.5% |
| Advantage vs pass-only advantage in mixed groups | corr 0.961; sign differs in 16 of 582 episodes |
| Groups where pass does not vary (12 all-fail, 11 all-pass of 96) | 24% of episodes, 1.5% of the signal |
| 20 tasks drawn twice (steps apart: median 11): pass | 0.475 -> 0.519, change +0.044, 95% CI [-0.056, +0.144] |
| ... cost | -0.085 -> -0.085, CI [-0.015, +0.015]; no cost flag moved |
| ... thought chars per turn | 696 -> 856 (+23%), CI [+100, +220], 18 of 20 tasks up |
| ... tokens to first submit | 8,322 -> 9,226, CI [+304, +1,548] |
| extra_submits charged on passes / fails | 37.4% / 26.3% (screen 32.3% / 25.8%) |
| broad_test_runs charged on passes / fails | 9.9% / 7.2% (screen 17.0% / 9.6%) |
| no_check_after_edit charged on passes / fails | 18.3% / 33.8% (screen 13.7% / 26.8%) |
| Efficiency term (off in 1120b) replayed at weight 0.1 | 0.1% of the signal |
| Episode-level verbosity cost replayed at weight 0.1 / 0.2 | 0.5% / 1.3% of the signal |
| Pool: training groups that came out mixed, tasks mixed in both screens / in S1F only | 85% / 54% |
