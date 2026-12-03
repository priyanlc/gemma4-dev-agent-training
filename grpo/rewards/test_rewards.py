"""Unit tests for detectors.py and reward.py. Run: .venv/bin/python notebooks/06-grpo/rewards/test_rewards.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import detectors as D  # noqa: E402
from detectors import broad_search, detect, edit_targets, is_check, is_edit, outside_workspace  # noqa: E402
from reward import WEIGHTS_V3S, score, speed, watched_terms  # noqa: E402

HEREDOC = """python3 - << 'EOF'
from pathlib import Path
p = Path("pkg/mod.py")
s = p.read_bytes().decode("utf-8")
old = r'''a = 1'''
new = r'''a = 2'''
assert s.count(old) == 1, s.count(old)
p.write_bytes(s.replace(old, new).encode("utf-8"))
EOF"""

GOLD = """diff --git a/pkg/mod.py b/pkg/mod.py
--- a/pkg/mod.py
+++ b/pkg/mod.py
@@ -10,3 +10,3 @@ def f():
-    a = 1
+    a = 2
diff --git a/tests/test_mod.py b/tests/test_mod.py
--- a/tests/test_mod.py
+++ b/tests/test_mod.py
@@ -1,1 +1,2 @@
+def test_a(): pass
"""

AGENT_OK = """diff --git a/pkg/mod.py b/pkg/mod.py
--- a/pkg/mod.py
+++ b/pkg/mod.py
@@ -11,2 +11,2 @@ def f():
-    a = 1
+    a = 2
"""

AGENT_MESSY = AGENT_OK + """diff --git a/repro.py b/repro.py
new file mode 100644
--- /dev/null
+++ b/repro.py
@@ -0,0 +1 @@
+print(1)
diff --git a/tests/test_mod.py b/tests/test_mod.py
--- a/tests/test_mod.py
+++ b/tests/test_mod.py
@@ -1,1 +1,2 @@
+x = 1
"""


def call(cmd, ok=True, out=""):
    return {"name": "run_command", "command": cmd, "ok": ok, "output": out}


def test_parse_test_runs():
    test_runs = D.test_runs
    assert test_runs("pytest")[0]["targeted"] is False
    assert test_runs("cd /workspace && python3 -m pytest -q 2>&1 | tail -30")[0]["targeted"] is False
    assert test_runs("pytest tests/")[0]["targeted"] is False
    assert test_runs("pytest -k foo")[0]["targeted"] is False
    assert test_runs("python3 -m pytest -q --tb=short tests/test_mod.py 2>&1 | tail")[0]["targeted"] is True
    assert test_runs("pytest tests/test_mod.py::test_a -x")[0]["targeted"] is True
    assert test_runs("pytest -k test_a tests/test_mod.py")[0]["targeted"] is True
    assert test_runs("python -m unittest discover")[0]["targeted"] is False
    assert test_runs("python -m unittest tests.test_mod")[0]["targeted"] is True
    assert test_runs("grep -n pytest setup.cfg") == []
    assert test_runs(HEREDOC) == []


def test_outside():
    assert outside_workspace("ls /usr/local/lib/python3.13/site-packages/")
    assert outside_workspace("pip install requests")
    assert not outside_workspace("python3 -m pip list") and not outside_workspace("pip show requests")  # read-only
    assert outside_workspace("python3 -m pip install -e .")
    assert outside_workspace("find /wheels -name '*.whl'")
    assert not outside_workspace("grep -n foo pkg/mod.py")
    assert not outside_workspace("cat > /tmp/repro.py << 'EOF'\n#!/usr/bin/env python\nprint(1)\nEOF")
    assert not outside_workspace("sed -n '1,40p' /workspace/pkg/mod.py")


def test_edits():
    assert is_edit(call(HEREDOC))
    assert edit_targets(HEREDOC) == ["pkg/mod.py"]
    assert is_edit(call("sed -i 's/a = 1/a = 2/' pkg/mod.py"))
    assert edit_targets("sed -i 's/a = 1/a = 2/' pkg/mod.py") == ["pkg/mod.py"]
    assert not is_edit(call("sed -n '1,40p' pkg/mod.py"))
    assert not is_edit(call("cat > /tmp/repro.py << 'EOF'\nprint(1)\nEOF"))
    assert not is_edit(call("python3 - << 'EOF'\nfrom pkg.mod import f\nprint(f())\nEOF"))
    assert is_check(call("python3 - << 'EOF'\nfrom pkg.mod import f\nprint(f())\nEOF"))
    assert is_check(call("python3 /tmp/repro.py"))
    assert not is_check(call(HEREDOC))


def test_broad_search():
    assert broad_search("grep -rn foo .")
    assert broad_search("grep -r foo")
    assert not broad_search("grep -rn foo pkg/")
    assert not broad_search("git grep -n foo -- '*.py'")
    assert broad_search("find / -name mod.py")
    assert not broad_search("find . -name 'test_mod*.py'")
    assert not broad_search("ls -R pkg/sub")
    assert broad_search("ls -R")
    assert not broad_search('git grep -n x -- "*.py" | grep -E "tree|lexer"')
    assert not broad_search('python3 -c "import ast; tree = ast.parse(1)"')


def test_clean_pass():
    s = {"calls": [call("git grep -n 'def f' -- '*.py'"), call("sed -n '1,40p' pkg/mod.py"), call(HEREDOC),
                   call("python3 -m pytest -q tests/test_mod.py"), {"name": "submit_patch", "command": "", "ok": True, "output": ""}],
         "patch": AGENT_OK, "resolved": True, "test_output": "3 passed in 0.1s"}
    d = detect(s, {"patch": GOLD, "FAIL_TO_PASS": ["tests/test_mod.py::test_a"]})
    assert d["calls_before_gold_read"] == 1
    assert d["coverage"] == 1.0 and d["first_edit_in_gold_file"] and d["first_source_edit_in_gold_file"]
    assert d["checked_after_edit"] and d["targeted_test_runs"] == 1 and d["broad_test_runs"] == 0
    assert not d["empty_patch"] and d["scratch_files"] == 0 and d["test_files_in_patch"] == 0
    assert d["first_gold_edit_call"] == 3
    r = score(d)
    assert r["cost"] == 0 and abs(r["reward"] - 1.6) < 1e-9


def test_messy_fail():
    s = {"calls": [call("pytest"), call("pip install foo"), call(HEREDOC, ok=False, out="AssertionError: 0"),
                   call(HEREDOC), {"name": "submit_patch", "command": "", "ok": True, "output": ""},
                   {"name": "submit_patch", "command": "", "ok": True, "output": ""}],
         "patch": AGENT_MESSY, "resolved": False, "test_output": "FAILED tests/test_mod.py::test_a - x\n1 failed"}
    d = detect(s, {"patch": GOLD, "FAIL_TO_PASS": ["tests/test_mod.py::test_a"]})
    assert d["broad_test_runs"] == 1 and d["pip_installs"] == 1 and d["outside_calls"] == 1
    assert d["failed_edits"] == 1 and d["scratch_files"] == 1 and d["test_files_in_patch"] == 1 and d["submits"] == 2
    assert d["redundant_submits"] == 1
    assert not d["checked_after_edit"]
    assert d["first_gold_edit_call"] == 4  # the failed edit at call 3 does not count
    r = score(d)
    # reward v2.1: the broad test run and the redundant submit are logged, not charged
    assert set(r["costs"]) == {"pip_installs", "outside_calls", "failed_edits", "scratch_files", "no_check_after_edit"}
    assert abs(r["cost"] - 0.27) < 1e-9 and r["costs"]["scratch_files"] == 0.05
    assert watched_terms(d) == {"broad_test_runs": 1, "extra_submits": 1}
    assert r["reward"] < score(dict(d, resolved=True))["reward"]
    assert abs(r["reward"] - (0.3 + 0.2 + 0.1 - 0.27)) < 1e-9
    # the cap still holds
    assert score(dict(d, outside_calls=9))["cost"] == 0.3


def test_early_edit_ramp():
    def early(c):
        return score({"resolved": False, "first_gold_edit_call": c})["early_edit"]
    assert early(None) == 0 and early(1) == early(12) == 0.1
    assert abs(early(21) - 0.05) < 1e-9 and early(30) == 0 and early(37) == 0
    # a scratch-file write first, then the gold file: only the gold edit counts
    repro = "python3 - << 'EOF'\nfrom pathlib import Path\nPath(\"repro.py\").write_text(\"print(1)\")\nEOF"
    d = detect({"calls": [call(repro)] * 20 + [call(HEREDOC)], "patch": AGENT_OK, "resolved": False, "test_output": ""},
               {"patch": GOLD})
    assert d["first_gold_edit_call"] == 21 and not d["first_edit_in_gold_file"]
    assert d["first_source_edit_in_gold_file"]  # the repro script is not source: localisation is judged on the gold edit


def test_pass_always_beats_fail():
    worst_pass = score({"resolved": True, "coverage": 0, "first_edit_in_gold_file": False, "empty_patch": True,
                        "test_files_in_patch": 1, "broad_test_runs": 9, "outside_calls": 9})
    best_fail = score({"resolved": False, "coverage": 1.0, "first_source_edit_in_gold_file": True, "first_gold_edit_call": 1})
    assert abs(best_fail["reward"] - 0.6) < 1e-9
    assert worst_pass["reward"] > best_fail["reward"]


def test_harm_zeroes_shaping():
    r = score({"resolved": False, "coverage": 1.0, "first_source_edit_in_gold_file": True, "first_gold_edit_call": 1,
               "broke_build": True})
    assert r["coverage"] == 0 and r["localisation"] == 0 and r["early_edit"] == 0


SUBMIT = {"name": "submit_patch", "command": "", "ok": True, "output": ""}
STDIN_ASSERT = 'Traceback (most recent call last):\n  File "<stdin>", line 7, in <module>\nAssertionError: 0'
REPRO_TB = ('Traceback (most recent call last):\n  File "/workspace/repro.py", line 3, in <module>\n    f()\n'
            "KeyError: 'token_source'")


def test_edit_failed_only_when_the_edit_fails():
    """Real cases from the 19 Nov review: 156 of 436 flagged edit calls were not failed edits."""
    ef = D.edit_failed
    write_then_run = "cat << 'EOF' > repro.py\nfrom pkg.mod import f\nf()\nEOF\npython3 repro.py"
    assert D.failed(call(write_then_run, ok=False, out=REPRO_TB)) and not ef(call(write_then_run, ok=False, out=REPRO_TB))
    assert not ef(call(HEREDOC + "\npython3 -m pytest -q tests/test_mod.py", ok=False, out="1 failed, 2 passed in 0.1s"))
    assert not ef(call(HEREDOC, ok=False, out="Tool call budget exhausted (36 calls)"))
    assert not ef(call(HEREDOC))
    assert ef(call(HEREDOC, ok=False, out=STDIN_ASSERT))
    assert ef(call(HEREDOC + "\npython3 -m pytest -q tests/test_mod.py", ok=False, out=STDIN_ASSERT))
    assert ef(call(HEREDOC, ok=False, out="/bin/bash: -c: line 5: unexpected EOF while looking for matching `''"))
    assert ef(call("sed -i 's/a = 1/a = 2' pkg/mod.py; python3 repro.py", ok=False,
                   out="sed: -e expression #1, char 15: unterminated `s' command"))
    assert ef(call("sed -i 's/a = 1/a = 2/' pkg/missing.py", ok=False, out="sed: can't read pkg/missing.py: No such file or directory"))
    # a gold edit followed by a failing test in the same command still counts as the first gold edit
    d = detect({"calls": [call("ls"), call(HEREDOC + "\npython3 -m pytest -q tests/test_mod.py", ok=False, out="1 failed")],
                "patch": AGENT_OK, "resolved": False, "test_output": ""}, {"patch": GOLD})
    assert d["first_gold_edit_call"] == 2 and d["failed_edits"] == 0 and d["nonzero_edit_calls"] == 1


def test_localisation_judges_existing_source_only():
    task = {"patch": GOLD}
    other = HEREDOC.replace("pkg/mod.py", "pkg/other.py")
    new_test = "python3 - << 'EOF'\nfrom pathlib import Path\nPath(\"tests/test_repro.py\").write_text(\"def test_x(): assert 0\")\nEOF"
    wrong_file_patch = AGENT_OK + ("diff --git a/pkg/other.py b/pkg/other.py\n--- a/pkg/other.py\n+++ b/pkg/other.py\n"
                                   "@@ -1,1 +1,1 @@\n-a = 1\n+a = 2\n")
    # a new test file first, then the gold file: the test file is skipped
    d = detect({"calls": [call(new_test), call(HEREDOC)], "patch": AGENT_OK, "resolved": True, "test_output": ""}, task)
    assert d["first_source_edit_in_gold_file"] and not d["first_edit_in_gold_file"] and d["test_file_writes"] == 1
    assert "test_file_writes" not in score(d)["costs"] and abs(score(d)["localisation"] - 0.2) < 1e-9
    # an existing non-gold source file first (the final patch modifies it): a real localisation miss
    d = detect({"calls": [call(other), call(HEREDOC)], "patch": wrong_file_patch, "resolved": False, "test_output": ""}, task)
    assert not d["first_source_edit_in_gold_file"] and score(d)["localisation"] == 0
    # only agent-created files, never the gold file
    d = detect({"calls": [call(new_test)], "patch": "", "resolved": False, "test_output": ""}, task)
    assert not d["first_source_edit_in_gold_file"]


def test_resubmit_after_an_edit_is_free():
    task = {"patch": GOLD}
    d = detect({"calls": [call(HEREDOC), SUBMIT, call(HEREDOC), call("python3 -m pytest -q tests/test_mod.py"), SUBMIT],
                "patch": AGENT_OK, "resolved": True, "test_output": ""}, task)
    assert d["submits"] == 2 and d["redundant_submits"] == 0 and "extra_submits" not in score(d)["costs"]
    d = detect({"calls": [call(HEREDOC), call("python3 -m pytest -q tests/test_mod.py")] + [SUBMIT] * 40,
                "patch": AGENT_OK, "resolved": True, "test_output": ""}, task)
    # reward v2.1: logged, not charged
    assert d["redundant_submits"] == 39 and "extra_submits" not in score(d)["costs"]
    assert watched_terms(d) == {"extra_submits": 39}


def test_empty():
    d = detect({"calls": [call("ls")], "patch": "", "resolved": False, "test_output": ""}, {"patch": GOLD})
    assert d["empty_patch"] and score(d)["costs"]["empty_patch"] == 0.2


def test_speed_term():
    assert speed(0, 1.0, 15500) == 1.0 and speed(15500, 1.0, 15500) == 0.0
    assert abs(speed(7750, 1.0, 15500) - 0.5) < 1e-9
    assert speed(20000, 1.0, 15500) == 0.0                       # clamped (the budget voids such a pass anyway)
    assert speed(4000, 0.0, 15500) == 0.0                        # fails get nothing, so rushing earns nothing
    assert speed(4000, 1.0, None) == 0.0 and speed(None, 1.0, 15500) == 0.0
    assert 0 < WEIGHTS_V3S["speed"] <= 0.15


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn) and getattr(fn, "__module__", "") == "__main__":
            fn()
            n += 1
    print(f"{n} tests passed")


# ---------------------------------------------------------------------------------------------------------------
# 25 Nov: capped speed bonus, hardened test-progress parser, grader's per-test report (external audit)

def test_speed_knee():
    assert speed(3000, 1.0, 15500, knee=10000) == speed(9000, 1.0, 15500, knee=10000) == 1.0   # nothing for shorter
    assert speed(10000, 1.0, 15500, knee=10000) == 1.0 and speed(15500, 1.0, 15500, knee=10000) == 0.0
    assert abs(speed(12750, 1.0, 15500, knee=10000) - 0.5) < 1e-9
    assert speed(20000, 1.0, 15500, knee=10000) == 0.0 and speed(3000, 0.0, 15500, knee=10000) == 0.0
    assert abs(speed(7750, 1.0, 15500) - 0.5) < 1e-9                    # no knee: the 1123a form
    old = WEIGHTS_V3S["speed_knee"]
    try:
        WEIGHTS_V3S["speed_knee"] = 10000                              # what grpo31b.py --speed-knee sets
        assert speed(3000, 1.0, 15500) == 1.0
    finally:
        WEIGHTS_V3S["speed_knee"] = old
    try:
        speed(3000, 1.0, 15500, knee=15500)
        raise AssertionError("a knee at the budget must be refused")
    except ValueError:
        pass


def test_progress_text_needs_complete_output():
    from detectors import test_outcome as outcome
    two = ["t.py::test_a", "t.py::test_b"]
    assert outcome("1 passed in 0.1s", two)["progress"] is None            # two credited, one pass counted
    assert outcome("2 passed in 0.1s", two)["progress"] == 1.0
    o = outcome("FAILED t.py::test_a - x\n2 failed, 1 passed in 0.1s", two)
    assert o["parse_ok"] is False and o["progress"] is None                # one failure is not named
    o = outcome("FAILED t.py::test_a - x\n1 failed, 1 passed in 0.1s", two)
    assert o["progress"] == 0.5
    assert outcome("FAILED t.py::test_a - x\n1 failed, 1 passed", two)["progress"] is None   # no final summary line
    assert outcome("", two)["progress"] is None and outcome("1 passed in 0.1s", [])["progress"] is None
    assert outcome("....\n4 passed in 0.2s\n\nSTDERR:\n" + "warning line\n" * 80, two)["progress"] == 1.0


def test_progress_text_parametrised_and_collection_errors():
    from detectors import test_outcome as outcome
    par = ["t.py::test_a[1]", "t.py::test_a[2]"]
    assert outcome("FAILED t.py::test_a[1] - x\n1 failed, 1 passed in 0.1s", par)["progress"] == 0.5
    assert outcome("FAILED t.py::test_a[x y] - x\n1 failed, 1 passed in 0.1s",
                   ["t.py::test_a[x y]", "t.py::test_a[z]"])["progress"] == 0.5      # spaces inside the id
    assert outcome("FAILED t.py::test_a[1] - x\n1 failed, 1 passed in 0.1s", ["t.py::test_a"])["progress"] == 0.0
    cut = ["t.py::test_a[data", "t.py::test_b[abc"]                        # task ids cut off inside the [param]
    assert outcome("FAILED t.py::test_a[data out; run;-e1]\n1 failed, 5 passed in 0.1s", cut)["progress"] == 0.5
    assert outcome("FAILED t.py::test_a[code5]\n1 failed, 5 passed in 0.1s", cut)["progress"] == 0.5   # ids renumbered: in doubt
    assert outcome("FAILED t.py::test_a[9]\n1 failed, 5 passed in 0.1s", par)["progress"] == 0.0        # not a required id: in doubt
    o = outcome("ERROR t.py - ImportError: x\n1 error in 0.1s", par)
    assert o["f2p_failed"] == 2 and o["progress"] == 0.0                   # the whole file failed to collect
    o = outcome("SUBFAILED[case 1] t.py::test_a - x\n1 failed, 1 passed in 0.1s", ["t.py::test_a", "t.py::test_b"])
    assert o["progress"] == 0.5


JUNIT = ('<testsuites><testsuite name="pytest" tests="5" failures="1" errors="1" skipped="1">'
         '<testcase classname="tests.t" name="test_a[1]"/>'
         '<testcase classname="tests.t" name="test_a[2]"><failure message="x">x</failure></testcase>'
         '<testcase classname="tests.t.TestC" name="test_m"><skipped message="s"/></testcase>'
         '<testcase classname="tests.t" name="test_e"><error message="setup">x</error></testcase>'
         '<testcase classname="tests.t" name="test_ok"/>'
         '</testsuite></testsuites>')


def test_progress_from_the_graders_report():
    from detectors import junit_cases, junit_status, regressions
    from detectors import test_outcome as outcome
    cases = junit_cases(JUNIT)
    assert junit_status(cases, "tests/t.py::test_a[1]") == "passed" and junit_status(cases, "tests/t.py::test_a[2]") == "failed"
    assert junit_status(cases, "tests/t.py::test_a") == "failed"           # all parametrisations must pass
    assert junit_status(cases, "tests/t.py::test_a[") == "failed" and junit_status(cases, "tests/t.py::test_a[1") == "passed"
    assert junit_status(cases, "tests/t.py::test_a[zz") == "missing"       # a cut-off id is a prefix
    assert junit_status(cases, "tests/t.py::TestC::test_m") == "skipped"
    assert junit_status(cases, "tests/t.py::test_e") == "failed" and junit_status(cases, "tests/t.py::test_gone") == "missing"
    f2p = ["tests/t.py::test_a[1]", "tests/t.py::test_a[2]", "tests/t.py::TestC::test_m", "tests/t.py::test_gone"]
    o = outcome("5 passed in 0.1s", f2p, JUNIT)                            # the report wins over the text
    assert o["parse_ok"] and o["f2p_failed"] == 3 and o["progress"] == 0.25
    assert outcome("", ["tests/t.py::test_ok"], JUNIT)["progress"] == 1.0
    assert outcome("1 passed in 0.1s", ["t.py::x"], "<broken")["progress"] == 1.0    # unreadable report: the text
    assert outcome("1 passed in 0.1s", ["t.py::x"], "")["progress"] == 1.0
    assert regressions("", ["tests/t.py::test_a[2]"], JUNIT) == ["tests.t::test_e"]    # test_a is fail-to-pass
    assert regressions("", [], JUNIT) == []


def test_speed_floor():
    f = dict(knee=10000, floor=(4000, 5000))
    assert speed(1000, 1.0, 15500, **f) == speed(4000, 1.0, 15500, **f) == 0.0      # too short: no bonus
    assert abs(speed(4500, 1.0, 15500, **f) - 0.5) < 1e-9
    assert speed(5000, 1.0, 15500, **f) == speed(7500, 1.0, 15500, **f) == speed(10000, 1.0, 15500, **f) == 1.0
    assert abs(speed(12750, 1.0, 15500, **f) - 0.5) < 1e-9 and speed(15500, 1.0, 15500, **f) == 0.0
    assert speed(3000, 0.0, 15500, **f) == 0.0                                       # a fail gets nothing either way
    assert speed(3000, 1.0, 15500, knee=10000) == 1.0                                # no floor: the capped form
    old = dict(WEIGHTS_V3S)
    try:
        WEIGHTS_V3S.update(speed_knee=10000, speed_floor=(4000, 5000))               # what grpo31b.py sets
        assert speed(3000, 1.0, 15500) == 0.0 and speed(6000, 1.0, 15500) == 1.0
    finally:
        WEIGHTS_V3S.clear()
        WEIGHTS_V3S.update(old)
    for bad in ((5000, 4000), (4000, 12000)):
        try:
            speed(3000, 1.0, 15500, knee=10000, floor=bad)
            raise AssertionError("a floor outside 0 <= zero < full <= knee must be refused")
        except ValueError:
            pass
    # the slowest and the shortest pass still beat the best fail (0.3)
    assert 1.0 + WEIGHTS_V3S["speed"] * speed(100, 1.0, 15500, **f) > 0.3


def test_short_penalty():
    f = dict(knee=10000, floor=(4000, 5000))
    old = dict(WEIGHTS_V3S)
    try:
        assert speed(3000, 1.0, 15500, **f) == 0.0                                   # off by default: the 1125a form
        WEIGHTS_V3S.update(speed=0.10, short_penalty=0.05)                           # what grpo31b.py sets
        w = lambda t, p=1.0: WEIGHTS_V3S["speed"] * speed(t, p, 15500, **f)
        assert abs(w(1000) + 0.05) < 1e-9 and abs(w(4000) + 0.05) < 1e-9             # flat below the floor
        assert abs(w(4500) - 0.025) < 1e-9 and abs(w(5000) - 0.10) < 1e-9            # 0.95 -> 1.10 between 4,000 and 5,000
        assert abs(w(7500) - 0.10) < 1e-9 and abs(w(12750) - 0.05) < 1e-9 and w(15500) == 0.0
        assert w(3000, 0.0) == 0.0                                                   # a fail is not penalised
        assert speed(3000, 1.0, 15500, knee=10000) == 1.0                            # no floor: no penalty
        assert 1.0 + w(100) > 0.3 + 0.5                                              # far above the best fail
    finally:
        WEIGHTS_V3S.clear()
        WEIGHTS_V3S.update(old)
