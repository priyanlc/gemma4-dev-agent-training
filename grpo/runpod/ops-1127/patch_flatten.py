"""26 Nov change on top of code-shortpen: flatten all-fail groups. Usage: python3 patch_flatten.py CODE_DIR"""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def sub(rel, pairs):
    p = root / rel
    s = p.read_text()
    for a, b in pairs:
        assert s.count(a) == 1, (rel, a[:70], s.count(a))
        s = s.replace(a, b)
    p.write_text(s)


sub("pilot/episodes.py", [
    ('''def capped_under_budget(result: dict, rw: dict, token_budget: int | None) -> bool:''',
     '''def flatten_all_fail(task_rows: list[list[dict]], rws: list[dict], ress: list[dict]) -> bool:
    """Flatten an all-fail group (user decision 26 Nov): when no episode of the task passed the hidden tests (within
    the token budget or over it), every scorable row gets 0 in every reward field, so the group's rewards are equal
    and its advantages 0. Fails then differ only where a pass anchors them. In 1125a and 1126a the fails that earned
    progress in such groups were the shorter ones (6,279 against 7,908 tokens). rws (the episode log) keeps the real
    fields and gets flattened=True. Call after apply_efficiency. Returns whether the group was flattened."""
    if any(res.get("resolved") for res in ress) or not any(rw["r_pass"] is not None for rw in rws):
        return False
    for er, rw in zip(task_rows, rws):
        rw["flattened"] = True
        for r in er:
            if r["r_pass"] is not None:
                r.update(dict.fromkeys(REWARD_FIELDS, 0.0))
    return True


def capped_under_budget(result: dict, rw: dict, token_budget: int | None) -> bool:'''),
    ('''"episode_rewards", "apply_efficiency", "capped_under_budget",''',
     '''"episode_rewards", "apply_efficiency", "flatten_all_fail", "capped_under_budget",'''),
])

sub("pilot/grpo_pilot.py", [
    ('''from episodes import REWARD_FIELDS, apply_efficiency, load_tasks, rows_for_episode, total_reward''',
     '''from episodes import REWARD_FIELDS, apply_efficiency, flatten_all_fail, load_tasks, rows_for_episode, total_reward'''),
    ('''    tasks: dict = field(default_factory=dict)
''',
     '''    flatten_all_fail: bool = False  # a task with no pass among its episodes gives no signal (episodes.flatten_all_fail)
    tasks: dict = field(default_factory=dict)
'''),
    ('''            apply_efficiency(task_rows, rws, cfg.efficiency)  # needs the whole group
''',
     '''            apply_efficiency(task_rows, rws, cfg.efficiency)  # needs the whole group
            if cfg.flatten_all_fail:
                flatten_all_fail(task_rows, rws, ress)
'''),
    ('''                               "masked_capped": rw.get("masked_capped", False)})''',
     '''                               "masked_capped": rw.get("masked_capped", False),
                               "flattened": rw.get("flattened", False)})'''),
])

sub("runpod/grpo31b.py", [
    ('''    ap.add_argument("--short-penalty", type=float, default=None,''',
     '''    ap.add_argument("--flatten-all-fail", action="store_true",
                    help="a task with no pass among its episodes gives no signal: equal rewards, advantage 0 (26 Nov)")
    ap.add_argument("--short-penalty", type=float, default=None,'''),
    ('''    cfg.tasks = tasks
''',
     '''    cfg.tasks = tasks
    cfg.flatten_all_fail = a.flatten_all_fail
'''),
])

(root / "pilot/test_episodes.py").write_text((root / "pilot/test_episodes.py").read_text() + '''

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
''')
print("flatten patched", root)
