"""Prototype of the proposed reward changes, computed from the compact episode dataset (scratch only, not repo code)."""
import os
import re
import sys
# the prototype was built on the reward code as it was then, kept in reward-v1/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "reward-v1"))
import detectors as D

EDIT_FAIL = re.compile(r'File "<stdin>"|^\s*AssertionError|SyntaxError|unexpected EOF|syntax error|sed: -e expression|No such file or directory|IsADirectoryError|PermissionError', re.M)


def edit_failed_v2(c):
    """The edit itself failed: an error raised by the heredoc / -c script or the shell edit command, not by a command
    chained after it and not the harness refusing the call."""
    if not c["f"]:
        return False
    out, cmd = c["o"], c["c"]
    if "budget exhausted" in out:
        return False
    m = re.search(r"<<\s*-?\s*['\"]?(\w+)['\"]?.*?\n.*?\n\1\b(.*)$", cmd, re.S)
    after = m.group(2).strip() if m else ""
    if after:   # something runs after the heredoc: only a failure of the heredoc script itself counts
        return bool(re.search(r'File "<stdin>"|unexpected EOF|syntax error near', out))
    return bool(EDIT_FAIL.search(out)) or not c["ok"]


def v2(r, w_scratch=0.05):
    d = r["det"]
    gf = set(r["gold"]["files"])
    newf = set(re.findall(r"^diff --git a/\S+ b/(\S+)\nnew file mode", r["patch"], re.M))
    created = set()
    first_src = None        # first edit of a file the agent did not create and that is not a protected test/config file
    gold_edit = None
    failed = 0
    for i, c in enumerate(r["calls"]):
        if not c["e"]:
            continue
        bad = edit_failed_v2(c)
        failed += bad
        whole = bool(re.search(r"cat\s*(<<[^\n]*)?>\s*\S|write_text\(|open\([^)]*['\"]w", c["c"])) and "replace(" not in c["c"]
        tg = c["t"]
        src = [t for t in tg if not D.is_protected(t) and t not in created and not (t in newf and t not in gf) and not (whole and t not in gf and "/" not in t)]
        for t in tg:
            if whole and t not in gf:
                created.add(t)
        if src and first_src is None:
            first_src = (i, bool(set(src) & gf))
        if not bad and set(tg) & gf and gold_edit is None:
            gold_edit = i + 1
    # submits that follow no new edit since the previous submit
    redundant, edited_since, seen = 0, True, False
    for c in r["calls"]:
        if c["e"]:
            edited_since = True
        if c["n"] == "submit_patch":
            if seen and not edited_since:
                redundant += 1
            seen, edited_since = True, False
    outside = sum(1 for c in r["calls"] if c["n"] == "run_command" and (D.OUTSIDE.search("\n".join(D.segments(D.SHEBANG.sub("", c["c"])))) or D.is_pip_install(c["c"])))
    harmed = r["rw"]["harmed"]
    passed = 1.0 if r["resolved"] else 0.0
    loc = 0.0 if harmed else 0.2 * float(bool(first_src and first_src[1]))
    cov = r["rw"]["coverage"]
    early = 0.0 if harmed else 0.1 * max(0.0, min(1.0, (30 - gold_edit) / 18)) if gold_edit else 0.0
    costs = {}
    if d["empty_patch"]: costs["empty_patch"] = 0.2
    if d["scratch_files"]: costs["scratch_files"] = w_scratch
    if failed: costs["failed_edits"] = 0.02 * failed
    if d["broad_test_runs"]: costs["broad_test_runs"] = 0.05 * d["broad_test_runs"]
    if outside: costs["outside_calls"] = 0.05 * outside
    if d["oversized"]: costs["oversized"] = 0.1
    if redundant: costs["extra_submits"] = 0.05
    if d["edits"] and not d["checked_after_edit"]: costs["no_check_after_edit"] = 0.05
    cost = min(0.3, sum(costs.values()))
    return {"reward": passed + cov + loc + early - cost, "pass": passed, "coverage": cov, "localisation": loc, "early_edit": early,
            "cost": cost, "costs": costs, "harmed": harmed, "failed_v2": failed, "first_src": first_src}
