"""Unit tests for episodes.py turn selection. Run: .venv/bin/python notebooks/06-grpo/pilot/test_episodes.py"""
import gzip
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from episodes import (agent_turns, apply_efficiency, capped_under_budget, effective_submit, episode_effort, episode_rewards, infra_failure,  # noqa: E402
                      pick_turns, rows_for_episode, total_reward, turn_pool)
from reward import WEIGHTS, efficiency_terms  # noqa: E402

EDIT = "sed -i 's/a = 1/a = 2/' pkg/mod.py"          # shell commands the turn classifier knows
CHECK = "python3 repro.py"
TEST = "python3 -m pytest -q tests/test_mod.py"
READ = "grep -n foo pkg/mod.py"


def write_calls(d: Path, tools: list[str | None], n_tokens: int = 2):
    """One logged call per entry: a tool name ("run_command", "submit_patch"), a shell command (run through
    run_command), or None for a compaction summary call (no tools offered)."""
    with gzip.open(d / "llm_calls.jsonl.gz", "wt") as f:
        for name in tools:
            fn = None
            if name in ("run_command", "submit_patch"):
                fn = {"name": name}
            elif name:
                fn = {"name": "run_command", "arguments": json.dumps({"command": name})}
            r = {"tools_sha": "x" if name else None, "prompt_token_ids": [1, 2], "token_ids": [3] * n_tokens,
                 "logprobs": [-0.1] * n_tokens, "finish_reason": "tool_calls",
                 "reply": {"tool_calls": [{"function": fn}], "reasoning_content": "abcd"} if name else {}}
            f.write(json.dumps(r) + "\n")


def test_submit_loop_is_capped():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write_calls(d, ["run_command"] * 5 + [None] + ["submit_patch"] * 40)
        turns = agent_turns(d)
        assert len(turns) == 45 and [t["submit"] for t in turns].count(True) == 40
        pool = turn_pool(turns, random.Random(0))
        assert [t["call"] for t in pool] == [0, 1, 2, 3, 4, 6]  # 5 work turns and the first submit; the loop is post-terminal


def test_no_submit_or_submit_last_keeps_all():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write_calls(d, ["run_command"] * 8)
        assert len(turn_pool(agent_turns(d), random.Random(0))) == 8
        write_calls(d, ["run_command"] * 8 + ["submit_patch"])
        assert len(turn_pool(agent_turns(d), random.Random(0))) == 9


def test_boundary_is_the_effective_submit():
    """The harness grades the last submit: an edit between two submits moves the boundary, a bare resubmit does not."""
    assert effective_submit(["read", "edit", "submit"]) == 2
    assert effective_submit(["read", "edit", "submit", "submit", "read", "submit"]) == 2      # resubmits, no new edit
    assert effective_submit(["read", "submit", "edit", "check", "submit", "submit"]) == 4      # late fix
    assert effective_submit(["read", "submit", "edit", "check"]) == 1                          # ungraded late edit
    assert effective_submit(["read", "edit"]) is None and effective_submit(["submit"]) == 0
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write_calls(d, [READ, "submit_patch", READ, READ, "submit_patch"])                     # nothing changed after the first
        pool = turn_pool(agent_turns(d))
        assert len(pool) == 2 and pool[1]["submit"]
        write_calls(d, [READ, "submit_patch", EDIT, CHECK, "submit_patch", "submit_patch"], n_tokens=100)
        turns = agent_turns(d)
        assert [t["kind"] for t in turns] == ["read", "submit", "edit", "check", "submit", "submit"]
        assert [t["idx"] for t in turn_pool(turns)] == [0, 1, 2, 3, 4]
        e = episode_effort(d)
        assert e["turns_to_submit"] == 5 and e["tokens_to_submit"] == 500 and e["tokens_to_first_submit"] == 200
        assert e["late_fix"] and e["submit_turns"] == 3


def test_stratified_sampler_trains_the_edit():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write_calls(d, [READ] * 20 + [EDIT] + [READ] * 8 + [TEST, "submit_patch"])
        pool = turn_pool(agent_turns(d))
        for seed in range(30):
            a, b = pick_turns(pool, 2, random.Random(seed))
            assert a["kind"] == "edit" and b is not a
        assert sum(any(t["kind"] == "edit" for t in pick_turns(pool, 2, random.Random(s), "uniform")) for s in range(200)) < 40
        three = pick_turns(pool, 3, random.Random(0))
        assert three[0]["kind"] == "edit" and len({t["idx"] for t in three}) == 3
        write_calls(d, [READ] * 10 + [CHECK, "submit_patch"])       # no edit: another action turn leads
        pool = turn_pool(agent_turns(d))
        assert all(pick_turns(pool, 2, random.Random(s))[0]["kind"] in ("check", "submit") for s in range(30))
        write_calls(d, [READ] * 6)                                   # reading only
        pool = turn_pool(agent_turns(d))
        assert len({t["idx"] for t in pick_turns(pool, 2, random.Random(0))}) == 2
        write_calls(d, [EDIT])                                       # fewer turns than K: copies, rewards voided upstream
        assert len(pick_turns(turn_pool(agent_turns(d)), 2, random.Random(0))) == 2
        try:
            pick_turns(pool, 2, random.Random(0), "nope")
            raise AssertionError("unknown sampler accepted")
        except ValueError:
            pass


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
    assert total_reward(worst_pass, "v2") > total_reward(best_fail, "v2")
    assert total_reward({k: v for k, v in best_fail.items() if k != "r_eff"}, "v2") == total_reward(best_fail, "v2")


def test_v3_total():
    """pass + 0.3 progress - 0.2 empty patch; the v2 fields no longer count."""
    v2 = {"r_coverage": 1, "r_localisation": 1, "r_early": 1, "r_cost": -0.3, "r_eff": 0.5}
    assert total_reward({"r_pass": 1.0, "r_progress": 0.0, "r_empty": 0.0, **v2}) == 1.0
    assert abs(total_reward({"r_pass": 0.0, "r_progress": 0.5, "r_empty": 0.0, **v2}) - 0.15) < 1e-9
    assert abs(total_reward({"r_pass": 0.0, "r_progress": 0.0, "r_empty": -1.0, **v2}) + 0.2) < 1e-9
    assert total_reward({"r_pass": 0.0, "r_progress": 1.0, "r_empty": 0.0}) < total_reward({"r_pass": 1.0})  # old log row
    assert total_reward({"r_pass": 1.0, **v2}, "v3") == 1.0 and total_reward({"r_pass": 1.0, **v2}, "v2") > 1.0


def _episode(d: Path, patch: str, test_output: str, calls=(EDIT, TEST, "submit_patch")):
    write_calls(d, list(calls))
    (d / "patch.diff").write_text(patch)
    (d / "test_output.txt").write_text(test_output)


SRC_PATCH = "diff --git a/pkg/mod.py b/pkg/mod.py\n--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -1,1 +1,1 @@\n-a = 1\n+a = 2\n"
ELSEWHERE = SRC_PATCH.replace("pkg/mod.py", "pkg/other.py")


def test_v3_fields_from_an_episode():
    f2p = ["tests/t.py::test_a", "tests/t.py::test_b", "tests/t.py::test_c", "tests/t.py::test_d"]
    task = {"instance_id": "t1", "patch": SRC_PATCH, "FAIL_TO_PASS": f2p}
    fail = {"instance_id": "t1", "seed": 1, "resolved": False}
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        # a fix in a file the gold patch does not touch is a full pass
        _episode(d, ELSEWHERE, "4 passed in 0.1s")
        rw = episode_rewards(d, dict(fail, resolved=True), task)
        assert rw["r_pass"] == 1.0 and rw["r_progress"] == 0.0 and rw["r_empty"] == 0.0 and total_reward(rw) == 1.0
        # two of four fail-to-pass tests pass, nothing else breaks
        _episode(d, SRC_PATCH, "FAILED tests/t.py::test_a - x\nFAILED tests/t.py::test_b[p q] - y\n2 failed, 2 passed in 0.1s")
        rw = episode_rewards(d, fail, task)
        assert rw["r_progress"] == 0.5 and abs(total_reward(rw) - 0.15) < 1e-9
        # ... and another test regresses: no credit
        _episode(d, SRC_PATCH, "FAILED tests/t.py::test_a - x\nFAILED tests/t.py::test_b - y\nFAILED tests/t.py::test_old - z\n3 failed, 2 passed")
        assert episode_rewards(d, fail, task)["r_progress"] == 0.0
        # a subtest failure and an id with spaces are failures (the pre-21-Nov pattern missed both)
        _episode(d, SRC_PATCH, "SUBFAILED[SELECT a -> presto] tests/t.py::test_a\nFAILED tests/t.py::test_b[x y] - m\n"
                               "FAILED tests/t.py::test_c - m\nFAILED tests/t.py::test_d - m\n4 failed, 1 passed")
        assert episode_rewards(d, fail, task)["r_progress"] == 0.0
        # an edit beside the gold hunk that fixes nothing: coverage is logged, not rewarded
        _episode(d, SRC_PATCH, "\n".join(f"FAILED {t} - x" for t in f2p) + "\n4 failed in 0.1s")
        rw = episode_rewards(d, fail, task)
        assert rw["r_coverage"] == 1.0 and rw["r_progress"] == 0.0 and total_reward(rw) == 0.0 < total_reward(rw, "v2")
        # tests could not run, or the summary counts failures nobody names: unknown, so 0
        _episode(d, SRC_PATCH, "ERROR collecting tests/t.py\nImportError: x")
        assert episode_rewards(d, fail, task)["r_progress"] == 0.0
        _episode(d, SRC_PATCH, "F.F.\n2 failed, 2 passed in 0.1s")
        assert episode_rewards(d, fail, task)["r_progress"] == 0.0
        # an empty patch
        _episode(d, "", "\n".join(f"FAILED {t} - x" for t in f2p) + "\n4 failed in 0.1s", calls=(READ, "submit_patch"))
        rw = episode_rewards(d, fail, task)
        assert rw["r_empty"] == -1.0 and abs(total_reward(rw) + 0.2) < 1e-9
        # a resolved episode over the token budget: no pass, its tests do count as progress
        _episode(d, SRC_PATCH, "4 passed in 0.1s")
        rw = episode_rewards(d, dict(fail, resolved=True), task, token_budget=1)
        assert rw["r_pass"] == 0.0 and rw["over_budget"] and abs(total_reward(rw) - 0.3) < 1e-9


def test_infrastructure_failure_is_no_verdict():
    task = {"instance_id": "t1", "patch": SRC_PATCH, "FAIL_TO_PASS": []}
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        _episode(d, SRC_PATCH, "")
        bad = {"instance_id": "t1", "seed": 1, "resolved": False, "error": "Evaluation error: [Errno 28] No space left on device"}
        assert infra_failure(bad) and infra_failure({"resolved": None}) and not infra_failure({"resolved": False})
        assert not infra_failure({"resolved": False, "error": "Agent exceeded session timeout (13.0 min)"})  # the agent's doing
        rw = episode_rewards(d, bad, task)
        assert rw["r_pass"] is None and rw["r_progress"] is None
        rows, _ = rows_for_episode(d, bad, task, 2, random.Random(0))
        assert len(rows) == 2 and all(r["r_pass"] is None for r in rows)


def test_late_fix_counts_tokens_to_the_graded_submit():
    task = {"instance_id": "t1", "patch": "", "FAIL_TO_PASS": []}
    res = {"instance_id": "t1", "seed": 1, "resolved": True}
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write_calls(d, [READ, "submit_patch"] + [READ] * 6 + [EDIT, "submit_patch"], n_tokens=1000)   # 2,000 then 10,000
        assert episode_rewards(d, res, task, token_budget=5000)["r_pass"] == 0.0     # the first-submit rule passed this
        assert episode_rewards(d, res, task, token_budget=12000)["r_pass"] == 1.0
        rows, _ = rows_for_episode(d, res, task, 2, random.Random(0), token_budget=12000)
        assert rows[0]["kind"] == "edit"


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


def test_v3s_speed_bonus():
    """v3s = v3 + 0.15 x pass x unused share of the token budget at the effective submit; v3 itself is unchanged."""
    task = {"instance_id": "t1", "patch": "", "FAIL_TO_PASS": []}
    res = {"instance_id": "t1", "seed": 1, "resolved": True}
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write_calls(d, ["run_command"] * 9 + ["submit_patch"] + ["submit_patch"] * 5, n_tokens=1000)  # 10,000 to the submit
        rw = episode_rewards(d, res, task, token_budget=15500)
        assert abs(rw["r_speed"] - (1 - 10000 / 15500)) < 1e-9
        assert abs(total_reward(rw, "v3s") - total_reward(rw, "v3") - 0.15 * (1 - 10000 / 15500)) < 1e-9
        rows, _ = rows_for_episode(d, res, task, 2, random.Random(0), token_budget=15500)
        assert all(r["r_speed"] == rw["r_speed"] for r in rows)
        assert episode_rewards(d, dict(res, resolved=False), task, token_budget=15500)["r_speed"] == 0.0  # a fail
        assert episode_rewards(d, res, task, token_budget=9000)["r_speed"] == 0.0     # over budget: no pass, no bonus
        assert episode_rewards(d, res, task)["r_speed"] == 0.0                         # no budget: no bonus
        write_calls(d, ["run_command"] * 3 + ["submit_patch"], n_tokens=1000)         # 4,000 to the submit
        fast = episode_rewards(d, res, task, token_budget=15500)
        assert total_reward(fast, "v3s") > total_reward(rw, "v3s") and total_reward(fast, "v3") == total_reward(rw, "v3")
    bad = {"instance_id": "t1", "seed": 1, "resolved": None, "error": "Sandbox execution error"}
    assert episode_rewards(Path("/nonexistent"), bad, task, token_budget=15500)["r_speed"] is None  # no verdict
    slowest_pass = {"r_pass": 1.0, "r_progress": 0.0, "r_empty": 0.0, "r_speed": 0.0}
    best_fail = {"r_pass": 0.0, "r_progress": 1.0, "r_empty": 0.0, "r_speed": 0.0}
    assert total_reward(slowest_pass, "v3s") > total_reward(best_fail, "v3s")
    assert total_reward({"r_pass": 1.0}, "v3s") == 1.0    # a log row from before v3s
    try:
        total_reward(slowest_pass, "v4")
        raise AssertionError("unknown version accepted")
    except ValueError:
        pass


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



def test_rule1_masks_capped_episodes_within_the_budget():
    """Rule 1: a timed-out fail within the token budget has no verdict; over budget it stays a fail. A turn-capped
    episode is the agent's own failure and keeps its verdict (25 Nov)."""
    task = {"instance_id": "t1", "patch": "", "FAIL_TO_PASS": []}
    timeout = {"instance_id": "t1", "seed": 1, "resolved": False, "error": "Agent exceeded session timeout (13.0 min)"}
    turns = dict(timeout, error="Agent exceeded turns budget (48 turns)")
    plain = dict(timeout, error="")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write_calls(d, ["run_command"] * 10, n_tokens=1000)                         # 10,000 tokens, no submit
        rows, rw = rows_for_episode(d, timeout, task, 2, random.Random(0), token_budget=15500, mask_capped=True)
        assert rw["masked_capped"] and rw["r_pass"] is None and all(r["r_pass"] is None for r in rows)
        assert rw["effort"]["tokens_to_submit"] == 10000                            # logs keep the effort
        rows, rw = rows_for_episode(d, turns, task, 2, random.Random(0), token_budget=15500, mask_capped=True)
        assert not rw.get("masked_capped") and rw["r_pass"] == 0.0 and all(r["r_pass"] == 0.0 for r in rows)
        rows, rw = rows_for_episode(d, dict(turns, resolved=True), task, 2, random.Random(0), token_budget=15500,
                                    mask_capped=True)
        assert rw["r_pass"] == 1.0                                                  # a turn-capped solve is a solve
        rows, rw = rows_for_episode(d, timeout, task, 2, random.Random(0), token_budget=9000, mask_capped=True)
        assert not rw.get("masked_capped") and rw["r_pass"] == 0.0 and rw["over_budget"]   # too slow: a fail
        rows, rw = rows_for_episode(d, plain, task, 2, random.Random(0), token_budget=15500, mask_capped=True)
        assert not rw.get("masked_capped") and rw["r_pass"] == 0.0                  # an ordinary fail
        rows, rw = rows_for_episode(d, timeout, task, 2, random.Random(0), token_budget=15500)
        assert not rw.get("masked_capped") and rw["r_pass"] == 0.0                  # flag off: unchanged
        rows, rw = rows_for_episode(d, timeout, task, 2, random.Random(0), mask_capped=True)
        assert not rw.get("masked_capped") and rw["r_pass"] == 0.0                  # no budget: never masked
    assert not capped_under_budget({"error": "Agent exceeded session timeout"}, {"effort": None, "r_pass": 0.0}, 15500)


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn) and getattr(fn, "__module__", "") == "__main__":
            fn()
            n += 1
    print(f"{n} tests passed")


def test_flatten_all_fail_groups():
    from episodes import REWARD_FIELDS, flatten_all_fail
    mk = lambda p, prog: dict.fromkeys(REWARD_FIELDS, 0.0) | {"r_pass": p, "r_progress": prog}
    # no pass: scorable rows become equal, unscorable rows stay unscorable, the log keeps the real fields
    rws = [mk(0.0, 0.6), mk(0.0, 0.0), mk(None, None)]
    rows = [[dict(rw) for _ in range(2)] for rw in rws]
    assert flatten_all_fail(rows, rws, [{"resolved": False}] * 3)
    assert all(r[x] == 0.0 for er in rows[:2] for r in er for x in REWARD_FIELDS)
    assert all(r["r_pass"] is None for r in rows[2])
    assert rws[0]["r_progress"] == 0.6 and rws[0]["flattened"]
    # one pass, in budget or over it: untouched
    for p in (1.0, 0.0):
        rws = [mk(p, 0.0), mk(0.0, 0.6)]
        rows = [[dict(rw)] for rw in rws]
        assert not flatten_all_fail(rows, rws, [{"resolved": True}, {"resolved": False}])
        assert rows[1][0]["r_progress"] == 0.6 and "flattened" not in rws[0]
    # nothing scorable: untouched
    rws = [mk(None, None)]
    assert not flatten_all_fail([[dict(rws[0])]], rws, [{"resolved": None}])


def test_speed_counts_action_tokens_only():
    from episodes import THOUGHT_END, thinking_tokens
    from reward import WEIGHTS_V3S
    assert thinking_tokens([5, 6, THOUGHT_END, 7, 8], 5, 10) == 3          # up to and including the closer
    assert thinking_tokens([5, THOUGHT_END, 7, THOUGHT_END, 8], 5, 10) == 2  # the first closer ends the thinking
    assert thinking_tokens([5, 6, 7], 3, 10) == 3 and thinking_tokens([5, 6, 7], 3, 0) == 0  # cut off inside / none
    assert thinking_tokens(None, 100, 355) == 100 and thinking_tokens(None, 300, 355) == 100  # no ids: estimated
    old = dict(WEIGHTS_V3S)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        think = lambda n: [7] * (n - 1) + [THOUGHT_END]
        call = lambda ids, name: {"tools_sha": "x", "prompt_token_ids": [1, 2], "token_ids": ids, "logprobs": [-0.1] * len(ids),
                                  "finish_reason": "tool_calls", "reply": {"tool_calls": [{"function": {"name": name}}],
                                                                           "reasoning_content": "abcd"}}
        def write(n_think):   # two turns of n_think thinking tokens + 50 action tokens each, then a resubmit
            with gzip.open(d / "llm_calls.jsonl.gz", "wt") as f:
                for name in ("run_command", "submit_patch", "submit_patch"):
                    f.write(json.dumps(call(think(n_think) + [3] * 50, name)) + "\n")
        task = {"instance_id": "t", "FAIL_TO_PASS": [], "patch": ""}
        try:
            write(450)
            e = episode_effort(d)
            assert (e["tokens_to_submit"], e["think_tokens_to_submit"], e["action_tokens_to_submit"]) == (1000, 900, 100)
            WEIGHTS_V3S.update(speed=0.10, speed_knee=400, speed_floor=(100, 200), short_penalty=0.05)
            all_tokens = episode_rewards(d, {"resolved": True}, task, 1550)["r_speed"]      # 1126b: 1,000 of 1,550
            WEIGHTS_V3S["speed_action_budget"] = 600
            a = episode_rewards(d, {"resolved": True}, task, 1550)
            assert abs(a["r_speed"] + 0.5) < 1e-9 and a["r_speed"] != all_tokens            # 100 action tokens: short
            write(600)                                                                      # more thinking, same actions
            b = episode_rewards(d, {"resolved": True}, task, 1550)
            assert b["r_speed"] == a["r_speed"] and b["r_pass"] == 1.0                      # thinking is free ...
            write(800)
            c = episode_rewards(d, {"resolved": True}, task, 1550)
            assert c["over_budget"] and c["r_pass"] == 0.0 and c["r_speed"] == 0.0          # ... inside the token budget
        finally:
            WEIGHTS_V3S.clear()
            WEIGHTS_V3S.update(old)
