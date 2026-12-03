"""Unit tests for episodes.py turn selection. Run: .venv/bin/python notebooks/06-grpo/pilot/test_episodes.py"""
import gzip
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from episodes import agent_turns, apply_efficiency, episode_effort, episode_rewards, rows_for_episode, total_reward, turn_pool  # noqa: E402
from reward import WEIGHTS, efficiency_terms  # noqa: E402


def write_calls(d: Path, tools: list[str | None], n_tokens: int = 2):
    """One logged call per entry: a tool name, or None for a compaction summary call (no tools offered)."""
    with gzip.open(d / "llm_calls.jsonl.gz", "wt") as f:
        for name in tools:
            r = {"tools_sha": "x" if name else None, "prompt_token_ids": [1, 2], "token_ids": [3] * n_tokens,
                 "logprobs": [-0.1] * n_tokens, "finish_reason": "tool_calls",
                 "reply": {"tool_calls": [{"function": {"name": name}}], "reasoning_content": "abcd"} if name else {}}
            f.write(json.dumps(r) + "\n")


def test_submit_loop_is_capped():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write_calls(d, ["run_command"] * 5 + [None] + ["submit_patch"] * 40)
        turns = agent_turns(d)
        assert len(turns) == 45 and [t["submit"] for t in turns].count(True) == 40
        pool = turn_pool(turns, random.Random(0))
        assert len(pool) == 7  # 5 work turns, the first submit, one turn from the loop
        assert [t["call"] for t in pool[:6]] == [0, 1, 2, 3, 4, 6]
        assert pool[6]["call"] > 6


def test_no_submit_or_submit_last_keeps_all():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write_calls(d, ["run_command"] * 8)
        assert len(turn_pool(agent_turns(d), random.Random(0))) == 8
        write_calls(d, ["run_command"] * 8 + ["submit_patch"])
        assert len(turn_pool(agent_turns(d), random.Random(0))) == 9


def test_work_after_submit_still_sampled_once():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write_calls(d, ["run_command", "submit_patch", "run_command", "run_command", "submit_patch"])
        pool = turn_pool(agent_turns(d), random.Random(1))
        assert len(pool) == 3 and pool[1]["submit"]


def test_effort_counts_to_first_submit():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write_calls(d, ["run_command"] * 3 + [None] + ["submit_patch"] * 4, n_tokens=125)
        e = episode_effort(d)
        assert e["turns_to_submit"] == 4 and e["tokens_to_submit"] == 500  # compaction call skipped
        assert e["work"] == 4 + 500 / WEIGHTS["efficiency_tokens_per_turn"]
        assert e["gen_tokens_per_turn"] == 125 and e["thought_chars_per_turn"] == 4
        write_calls(d, ["run_command"] * 6)  # never submitted: the whole episode
        assert episode_effort(d)["turns_to_submit"] == 6
        assert episode_effort(Path(tmp) / "missing") is None


def test_efficiency_terms_only_rank_passes():
    work, passed = [10, 20, 30, 5, 99, None], [1.0, 1.0, 1.0, 0.0, None, 1.0]
    out = efficiency_terms(work, passed)
    assert out[0] > 0 > out[2] and abs(out[1]) < 1e-9          # cheaper pass gains, dearer pass loses
    assert out[3] == 0.0 and out[4] is None and out[5] == 0.0  # failure, errored, pass with unknown work
    assert all(abs(x) < 0.5 for x in out if x is not None)
    assert efficiency_terms([10, 20], [1.0, 0.0]) == [0.0, 0.0]   # one pass: no comparison
    assert efficiency_terms([10, 10], [1.0, 1.0]) == [0.0, 0.0]   # no spread


def test_worst_pass_beats_best_fail():
    worst_pass = {"r_pass": 1.0, "r_coverage": 0, "r_localisation": 0, "r_early": 0,
                  "r_cost": -WEIGHTS["cost_cap"], "r_eff": -0.5}
    best_fail = {"r_pass": 0.0, "r_coverage": 1, "r_localisation": 1, "r_early": 1, "r_cost": 0, "r_eff": 0.0}
    assert total_reward(worst_pass) > total_reward(best_fail)
    assert total_reward({k: v for k, v in best_fail.items() if k != "r_eff"}) == total_reward(best_fail)


def test_token_budget_voids_a_late_pass():
    """A pass counts only if the tokens generated up to the first submit fit the budget (scorer-speed time limit)."""
    task = {"instance_id": "t1", "patch": "", "FAIL_TO_PASS": []}
    res = {"instance_id": "t1", "seed": 1, "resolved": True}
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write_calls(d, ["run_command"] * 9 + ["submit_patch"] + ["submit_patch"] * 5, n_tokens=1000)  # 10,000 to the first submit
        assert episode_rewards(d, res, task)["r_pass"] == 1.0                      # no budget: wall clock decides
        ok = episode_rewards(d, res, task, token_budget=14000)
        assert ok["r_pass"] == 1.0 and not ok["over_budget"]                       # later submits do not count
        late = episode_rewards(d, res, task, token_budget=9000)
        assert late["r_pass"] == 0.0 and late["over_budget"] and late["effort"]["tokens_to_submit"] == 10000
        assert total_reward(late) < total_reward(ok)
        assert episode_rewards(d, dict(res, resolved=False), task, token_budget=9000)["over_budget"]  # flag only; r_pass 0 anyway
        rows, rw = rows_for_episode(d, res, task, 2, random.Random(0), token_budget=9000)
        assert len(rows) == 2 and all(r["r_pass"] == 0.0 for r in rows) and rw["over_budget"]


def test_apply_efficiency_fills_scorable_rows_only():
    rws = [{"r_pass": 1.0, "effort": {"work": 10}}, {"r_pass": 1.0, "effort": {"work": 30}},
           {"r_pass": 0.0, "effort": {"work": 5}}]
    rows = [[{"r_pass": 1.0}, {"r_pass": 1.0}], [{"r_pass": None}], [{"r_pass": 0.0}]]  # episode 2: too few turns
    apply_efficiency(rows, rws)
    assert rows[0][0]["r_eff"] == rows[0][1]["r_eff"] == rws[0]["r_eff"] > 0
    assert rws[1]["r_eff"] < 0 and "r_eff" not in rows[1][0]
    assert rows[2][0]["r_eff"] == 0.0
    apply_efficiency(rows, rws, enabled=False)
    assert rws[0]["r_eff"] == 0.0 and rows[0][0]["r_eff"] == 0.0


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn) and getattr(fn, "__module__", "") == "__main__":
            fn()
            n += 1
    print(f"{n} tests passed")
