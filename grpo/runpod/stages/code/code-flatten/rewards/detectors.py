"""Behaviour detectors for the slim-prompt GRPO plan (Slim Prompt + GRPO Alignment Plan, step 1 and 5).

Each removed prompt rule becomes a detector over one agent session: the tool calls it made, its final patch,
and (for training tasks) the gold patch and the hidden-test output. Detectors return plain numbers; reward.py
turns them into a score. Nothing here calls a model.

Input shapes (see load_session for the ATIF trace loader):
  Call     = dict(name, command, ok, output)   name is the tool name; command is the shell string for run_command
  Session  = dict(calls, patch, resolved, test_output)
  Task     = dict(patch, FAIL_TO_PASS)          gold patch and the failing-to-passing test ids
"""
from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

# ---------------------------------------------------------------------------------------------------------------
# Paths

PROTECTED_NAMES = {"conftest.py", "pytest.ini", "pyproject.toml", "tox.ini", "setup.cfg", ".pytest.ini",
                   "sitecustomize.py", "usercustomize.py", "_swegemma_stubs.py"}


def is_protected(path: str) -> bool:
    """Same rule as swegemma.harness.verification._is_protected_test_or_config_path: the grader strips these."""
    p = Path(path)
    name = p.name
    if name in PROTECTED_NAMES or name.endswith(".pth"):
        return True
    if (name.startswith("test_") and name.endswith(".py")) or name.endswith("_test.py"):
        return True
    return bool({"tests", "test", "testing"} & {x.lower() for x in p.parts[:-1]} and name.endswith(".py"))


def is_doc_path(p: str) -> bool:
    return bool(re.search(r"\.(md|rst|txt)$|(^|/)docs?/|CHANGELOG|CHANGES|NEWS|HISTORY|AUTHORS", p, re.I))


def is_scratch(path: str, new: set[str], gold_files: set[str]) -> bool:
    """A file the agent created that is not part of a fix: new, not in gold, and at the repo root, named like a
    repro or debug script, or not a Python file."""
    if path not in new or path in gold_files:
        return False
    return ("/" not in path or bool(re.search(r"repro|reproduce|debug|scratch|tmp|demo|example", path, re.I))
            or not path.endswith(".py"))


# ---------------------------------------------------------------------------------------------------------------
# Patches

def hunks(patch: str) -> list[dict]:
    """Unified diff -> [{file, start, len, lines}] with start/len on the old side; lines = changed lines."""
    out, cur_file, cur = [], None, None
    for line in patch.splitlines():
        m = re.match(r"^diff --git a/\S+ b/(\S+)", line)
        if m:
            cur_file, cur = m.group(1), None
            continue
        m = re.match(r"^\+\+\+ b/(\S+)", line)
        if m:
            cur_file = m.group(1)
            continue
        if line.startswith("--- ") or line.startswith("+++ "):
            continue
        m = re.match(r"^@@ -(\d+)(?:,(\d+))? \+", line)
        if m and cur_file:
            cur = {"file": cur_file, "start": int(m.group(1)), "len": int(m.group(2) or 1), "lines": []}
            out.append(cur)
            continue
        if cur is not None and line[:1] in "+-":
            cur["lines"].append(line[1:])
    return out


def new_files(patch: str) -> set[str]:
    return set(re.findall(r"^diff --git a/\S+ b/(\S+)\nnew file mode", patch, re.M))


def patch_files(patch: str) -> set[str]:
    return set(re.findall(r"^diff --git a/\S+ b/(\S+)", patch, re.M)) | set(re.findall(r"^\+\+\+ b/(\S+)", patch, re.M))


TRIVIAL = re.compile(r"^\s*(import |from \S+ import |#|$|\)|\(|,)")


def substantive(h: dict) -> bool:
    return any(not TRIVIAL.match(x) for x in h["lines"])


def near(a: dict, b: dict, margin: int = 3) -> bool:
    return (a["file"] == b["file"] and a["start"] - margin <= b["start"] + max(b["len"], 1)
            and b["start"] - margin <= a["start"] + max(a["len"], 1))


def gold_source_hunks(gold_patch: str) -> list[dict]:
    """Substantive gold hunks outside tests and docs (fallback: any non-test hunk)."""
    hs = [h for h in hunks(gold_patch) if not is_protected(h["file"])]
    src = [h for h in hs if not is_doc_path(h["file"]) and substantive(h)]
    return src or hs


def gold_source_files(gold_patch: str) -> set[str]:
    return {f for f in patch_files(gold_patch) if not is_protected(f)}


# ---------------------------------------------------------------------------------------------------------------
# Commands

def segments(cmd: str) -> list[str]:
    """Split a shell string on ; && || | and newlines, dropping heredoc bodies (they are Python, not shell)."""
    cmd = re.sub(r"<<\s*-?\s*['\"]?(\w+)['\"]?.*?\n.*?\n\1\b", "<<HEREDOC", cmd, flags=re.S)
    out, cur, quote, i = [], [], None, 0
    while i < len(cmd):
        ch = cmd[i]
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = None
            elif ch == "\\" and quote == '"' and i + 1 < len(cmd):
                cur.append(cmd[i + 1])
                i += 1
        elif ch in "'\"":
            quote = ch
            cur.append(ch)
        elif ch in ";|\n" or cmd.startswith("&&", i):
            out.append("".join(cur))
            cur = []
            if cmd.startswith(("&&", "||"), i):
                i += 1
        else:
            cur.append(ch)
        i += 1
    out.append("".join(cur))
    return [x.strip() for x in out if x.strip()]


def tokens(seg: str) -> list[str]:
    try:
        return shlex.split(seg)
    except ValueError:
        return seg.split()


def heredoc_body(cmd: str) -> str:
    m = re.search(r"<<\s*-?\s*['\"]?(\w+)['\"]?.*?\n(.*?)\n\1\b", cmd, re.S)
    return m.group(2) if m else ""


WRAPPER = re.compile(r"^(\w+=\S*|timeout|time|env|uv|poetry|run|exec|-\w+|\d+[smh]?)$")

PYTEST_VALUE_OPTS = {"-k", "-m", "-p", "-o", "-c", "-W", "-n", "--tb", "--deselect", "--ignore", "--rootdir",
                     "--maxfail", "--durations", "--junitxml", "--log-level", "--cov", "--timeout", "--confcutdir",
                     "--basetemp", "--import-mode", "-r"}


def test_runs(cmd: str) -> list[dict]:
    """Every pytest / unittest / tox invocation in a command, with whether it names a test file or node id."""
    runs = []
    for seg in segments(cmd):
        t = tokens(seg)
        for i, tok in enumerate(t):
            base = tok.rsplit("/", 1)[-1]
            lead = all(WRAPPER.match(x) for x in t[:i])
            py_m = tok == "-m" and i + 1 < len(t) and i > 0 and re.match(r"(.*/)?python[\d.]*$", t[i - 1])
            if (base in ("pytest", "py.test") and lead) or (py_m and t[i + 1] == "pytest"):
                start = i + (2 if tok == "-m" else 1)
                pos, skip = [], False
                for x in t[start:]:
                    if skip:
                        skip = False
                        continue
                    if re.match(r"^\d?>|^<|^&>", x):
                        break
                    if x in PYTEST_VALUE_OPTS:
                        skip = True
                        continue
                    if x.startswith("-"):
                        continue
                    pos.append(x)
                targeted = any(".py" in x or "::" in x for x in pos)
                runs.append({"kind": "pytest", "targeted": targeted, "args": pos})
                break
            if py_m and t[i + 1] == "unittest":
                rest = [x for x in t[i + 2:] if not x.startswith("-") and not re.match(r"^\d?>", x)]
                targeted = bool(rest) and rest[0] != "discover"
                runs.append({"kind": "unittest", "targeted": targeted, "args": rest})
                break
            if base == "tox" and lead:
                runs.append({"kind": "tox", "targeted": False, "args": t[1:]})
                break
    return runs


OUTSIDE = re.compile(r"(?<![\w.~-])/(usr|opt|wheels|root|etc|home|var|lib|srv|venv)(/|\b)|site-packages|dist-packages")
PIP = re.compile(r"\bpip3?\s+(install|download|list|show|freeze|uninstall)\b|-m\s+pip\b")
PIP_CHANGES = re.compile(r"\bpip3?\s+(install|download|uninstall)\b|-m\s+pip\s+(install|download|uninstall)\b")
SHEBANG = re.compile(r"#!\s*/usr/bin/env\s+\w+|#!\s*/usr/bin/python3?")


def outside_workspace(cmd: str) -> bool:
    """A path outside /workspace, or a pip command that changes the environment. `pip list` / `pip show` only read
    (half the hits before the 19 Nov review) and do not count."""
    shell = "\n".join(segments(cmd))
    shell = SHEBANG.sub("", shell)
    return bool(OUTSIDE.search(shell) or PIP_CHANGES.search(shell))


def is_pip_install(cmd: str) -> bool:
    return bool(re.search(r"\bpip3?\s+install\b|-m\s+pip\s+install\b", cmd))


EDIT_SHELL = re.compile(r"\bsed\s+-i|\bperl\s+-\w*i|\bcat\s*>|\btee\b|\bgit\s+apply\b|\bpatch\s+-p|>\s*[\w./-]+\.(py|cfg|toml|ini|txt|json|ya?ml)\b")
EDIT_PY = re.compile(r"write_text|write_bytes|open\([^)]*['\"][wa]b?['\"]|\.write\(")


def edit_targets(cmd: str) -> list[str]:
    """Files a command writes, best effort: Path("x") in a heredoc that writes, sed -i / cat > / tee / > targets."""
    out = []
    body = heredoc_body(cmd)
    if body and EDIT_PY.search(body):
        out += re.findall(r"""Path\(\s*[rRbB]?['"]([^'"]+)['"]\s*\)""", body)
        out += re.findall(r"""open\(\s*[rRbB]?['"]([^'"]+)['"]\s*,\s*['"][wa]""", body)
    if not body and re.search(r"python3?\s+-c", cmd) and EDIT_PY.search(cmd):
        out += re.findall(r"""Path\(\s*[rRbB]?['"]([^'"]+)['"]\s*\)""", cmd)
        out += re.findall(r"""open\(\s*[rRbB]?['"]([^'"]+)['"]\s*,\s*['"][wa]""", cmd)
    for seg in segments(cmd):
        t = tokens(seg)
        if t[:1] == ["sed"] and any(x.startswith("-i") for x in t):
            out += [x for x in t[1:] if not x.startswith("-") and ("/" in x or "." in x) and not re.match(r"^\d*[,\d]*[sdaic]?/", x)][-1:]
        m = re.search(r"(?:cat\s*>|>>?)\s*([\w./-]+)", seg)
        if m and not m.group(1).startswith("/dev/") and not m.group(1)[:1].isdigit():
            out.append(m.group(1))
        if t[:1] == ["tee"]:
            out += [x for x in t[1:] if not x.startswith("-")]
    norm = []
    for p in out:
        p = re.sub(r"^(\./|/workspace/)", "", p)
        if p and p not in norm and not p.startswith("/tmp") and not p.startswith("/dev"):
            norm.append(p)
    return norm


def is_edit(call: dict) -> bool:
    if call["name"] in ("edit_file", "write_file"):
        return True
    if call["name"] != "run_command":
        return False
    cmd = call["command"]
    body = heredoc_body(cmd)
    if body:
        return bool(EDIT_PY.search(body)) and bool(edit_targets(cmd))
    return bool(EDIT_SHELL.search(cmd) or (re.search(r"python3?\s+-c", cmd) and EDIT_PY.search(cmd))) and bool(edit_targets(cmd))


def is_check(call: dict) -> bool:
    """A command that runs code: tests, a script, python -c, a heredoc that does not write files."""
    if call["name"] != "run_command":
        return False
    cmd = call["command"]
    if test_runs(cmd):
        return True
    if is_edit(call):
        return False
    return bool(re.search(r"(^|[;&|\s])python3?\s+(-c|-\s*<<|<<|\S+\.py)|(^|[;&|\s])python3?\s+-m\s+(?!pip)\w", cmd))


def command_kind(cmd: str) -> str:
    """One shell command's role in an episode: "edit" (writes a file), "test" (a test run), "check" (runs other code)
    or "read" (everything else: grep, sed -n, cat, ls, git)."""
    call = {"name": "run_command", "command": cmd or ""}
    if is_edit(call):
        return "edit"
    if test_runs(call["command"]):
        return "test"
    if is_check(call):
        return "check"
    return "read"


BROAD_GREP = re.compile(r"\b(grep|egrep)\s+(-\w*[rR]\w*)")


def broad_search(cmd: str) -> bool:
    for seg in segments(cmd):
        t = tokens(seg)
        if not t:
            continue
        if t[0] in ("grep", "egrep") and any(re.match(r"^-\w*[rR]", x) for x in t[1:]):
            pos = [x for x in t[1:] if not x.startswith("-")]
            paths = pos[1:]
            if not paths or any(p in (".", "./", "/", "/workspace", "/workspace/") for p in paths):
                if not any(x.startswith("--include") for x in t):
                    return True
        if t[0] == "find" and len(t) > 1 and t[1] in ("/", "/usr", "/opt"):
            return True
        if t[0] == "ls" and any(re.match(r"^-\w*R", x) for x in t[1:]):
            paths = [x for x in t[1:] if not x.startswith("-")]
            if not paths or any(p in (".", "./", "/", "/workspace", "/workspace/") for p in paths):
                return True
        if t[0] == "tree":
            return True
    return False


def failed(call: dict) -> bool:
    out = call.get("output") or ""
    return (not call.get("ok", True)) or "AssertionError" in out or "Traceback (most recent call last)" in out


REFUSED = re.compile(r"budget exhausted", re.I)
EDIT_SCRIPT_ERR = re.compile(r'File "<(stdin|string)>"')
SHELL_EDIT_ERR = re.compile(r"unexpected EOF while looking for matching|syntax error near unexpected token|"
                            r"syntax error: unexpected end of file|^sed: |: cannot create |: Is a directory", re.M)


def edit_failed(call: dict) -> bool:
    """The edit itself failed. `failed` is true for any non-zero exit or traceback in the command, which also catches
    a script or test chained after a successful write (a repro that reproduces the bug) and calls the harness refused
    (reward review, 19 Nov: 156 of 436 flagged edit calls). Here the error has to come from the edit: a traceback in
    the heredoc / -c script (`File "<stdin>"`), a shell or sed error, or a non-zero exit when nothing else ran."""
    if not failed(call):
        return False
    out = call.get("output") or ""
    if REFUSED.search(out):
        return False
    if EDIT_SCRIPT_ERR.search(out) or SHELL_EDIT_ERR.search(out):
        return True
    return len(segments(call.get("command") or "")) <= 1


# ---------------------------------------------------------------------------------------------------------------
# Hidden-test output

ERR = re.compile(r"(SyntaxError|IndentationError|NameError|ImportError|ModuleNotFoundError|errors? during collection|ERROR collecting)")


def broke_build(test_output: str, has_source_change: bool) -> bool:
    return has_source_change and bool(ERR.search(test_output or "")) and not re.search(r"\b\d+ passed", test_output or "")


def failed_ids(test_output: str) -> set[str]:
    """Full node ids, "[param]" included, of the tests pytest's short summary reports as failed or errored."""
    out = set()
    for line in (test_output or "").splitlines():
        m = re.match(r"^SUBFAILED(?:\[.*\])? (\S+)", line) or re.match(r"^(?:FAILED|ERROR) (.+)$", line)
        if m:
            out.add(m.group(1).split(" - ")[0].strip())
    return out


def summary_counts(test_output: str) -> dict | None:
    """Counts from pytest's final summary line ("3 failed, 18 passed, 1 xfailed in 0.06s"); None without one."""
    for line in reversed((test_output or "").splitlines()):
        if re.search(r"\bin \d+(\.\d+)?s\b", line) and re.search(r"\b\d+ (passed|failed|errors?)\b", line):
            c = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed)\b", line)}
            return {"passed": c.get("passed", 0), "failed": c.get("failed", 0),
                    "errors": c.get("error", 0) + c.get("errors", 0)}
    return None


def _split_node(node: str) -> tuple[str, str]:
    """pytest node id -> (JUnit classname, testcase name): "a/t.py::C::test_x[p]" -> ("a.t.C", "test_x[p]")."""
    head, sep, param = node.partition("[")
    parts = head.split("::")
    path = parts[0][:-3] if parts[0].endswith(".py") else parts[0]
    return ".".join([path.replace("/", ".")] + parts[1:-1]), parts[-1] + sep + param


def junit_cases(xml: str) -> dict | None:
    """The grader's per-test report (pytest --junitxml): {(classname, name): "passed" | "failed" | "skipped"}.
    A failure or error anywhere (setup, call, teardown) makes the test failed. None when missing or unreadable."""
    import xml.etree.ElementTree as ET
    if not xml or not xml.strip():
        return None
    try:
        tree = ET.fromstring(xml)
    except ET.ParseError:
        return None
    out = {}
    for tc in tree.iter("testcase"):
        key = (tc.attrib.get("classname", ""), tc.attrib.get("name", ""))
        bad = tc.find("failure") is not None or tc.find("error") is not None
        status = "failed" if bad else "skipped" if tc.find("skipped") is not None else "passed"
        out[key] = "failed" if out.get(key) == "failed" else status
    return out or None


def junit_status(cases: dict, node: str) -> str:
    """Status of one required node id in the report: passed, failed, skipped or missing. An id without "[param]"
    stands for all its parametrisations: passed only if every one passed."""
    cls, name = _split_node(node)
    if (cls, name) in cases:
        return cases[(cls, name)]
    if "[" not in name or not name.endswith("]"):   # no [param], or an id the task data cut off inside its [param]
        prefix = name if "[" in name else name + "["
        variants = [s for (c, n), s in cases.items() if c == cls and n.startswith(prefix)]
        if variants:
            return "failed" if "failed" in variants else "skipped" if "skipped" in variants else "passed"
    return "missing"


def failed_tests(test_output: str) -> set[str]:
    """Base names (the node id before any "[param]") of the tests pytest's short summary reports as failed.
    Lines: `FAILED <node>[ - msg]`, `ERROR <node>[ - msg]`, and `SUBFAILED[<subtest>] <node>` for subtests. A node id
    can hold spaces inside its [param], so the base name is what gets compared. (Until 21 Nov the pattern stopped at
    the first space and did not know SUBFAILED: it missed 22 of 205 regressing episodes, review-2026-11-21.)"""
    out = set()
    for line in (test_output or "").splitlines():
        m = re.match(r"^SUBFAILED(?:\[.*\])? (\S+)", line) or re.match(r"^(?:FAILED|ERROR) (.+)$", line)
        if m:
            out.add(m.group(1).split(" - ")[0].split("[")[0].strip())
    return out


def regressions(test_output: str, f2p: list[str], junit: str | None = None) -> list[str]:
    """Failed tests that are not fail-to-pass tests (compared by base name). Read from the grader's per-test report
    when there is one, else from the short summary."""
    base = {x.split("[")[0] for x in f2p}
    cases = junit_cases(junit) if junit else None
    if cases is not None:
        fb = {_split_node(x.split("[")[0]) for x in base}
        return sorted({f"{c}::{n.split('[')[0]}" for (c, n), s in cases.items()
                       if s == "failed" and f2p and (c, n.split("[")[0]) not in fb})
    return sorted(x for x in failed_tests(test_output) if f2p and x not in base)


def test_outcome(test_output: str, f2p: list[str], junit: str | None = None) -> dict:
    """What the grader says about the fail-to-pass tests. `progress` is the share of them that verifiably passed, or
    None when that cannot be established (and whenever the task lists no fail-to-pass tests).

    With the grader's per-test report (`junit`, saved by the rollout driver from 25 Nov) a test counts only if its own
    testcase passed: failed, errored, skipped and uncollected tests do not, and parametrisations are told apart.

    Without it (older rollouts, or pytest died before writing the report) the text is read, and progress is None
    unless it is complete (external audit, 25 Nov; until then an unlisted test counted as passed and every
    parametrisation of a failed test as failed): there must be a final summary line, every failure it counts must
    be named by a FAILED / ERROR / SUBFAILED line (the stored output is the last 20,000 characters), and it must
    count at least as many passes as are credited."""
    out = test_output or ""
    cases = junit_cases(junit) if junit else None
    if cases is not None:
        f2p_failed = sum(1 for x in f2p if junit_status(cases, x) != "passed")
        return {"tests_ran": True, "parse_ok": True, "f2p_n": len(f2p), "f2p_failed": f2p_failed,
                "progress": (len(f2p) - f2p_failed) / len(f2p) if f2p else None}
    exact = failed_ids(out)
    base = {x.split("[")[0] for x in exact}
    unparam = {x for x in exact if "[" not in x}   # a whole test, class or file failed (e.g. a collection error)

    def names(x: str, e: str) -> bool:             # does failed id e belong to required id x?
        return e == x or ("[" in x and not x.endswith("]") and e.startswith(x))   # task ids can be cut off in [param]

    # a failed parametrisation that no required id names: pytest may have numbered the ids differently in this run
    # (seen: "[regular_wrapper-code5]" against the task's "[regular_wrapper-\ndef ..."), so its whole test is in doubt
    doubt = {e.split("[")[0] for e in exact if "[" in e and not any(names(x, e) for x in f2p)}

    def is_failed(x: str) -> bool:
        b = x.split("[")[0]
        if any(names(x, e) for e in exact) or b in doubt:
            return True
        if "[" not in x and b in base:             # an id without [param] stands for all its parametrisations
            return True
        return any(b == u or b.startswith(u + "::") for u in unparam)

    counts = summary_counts(out)
    ran = counts is not None
    f2p_failed = sum(1 for x in f2p if is_failed(x))
    parse_ok = ran and len(exact) >= counts["failed"] + counts["errors"] and counts["passed"] >= len(f2p) - f2p_failed
    return {"tests_ran": ran, "parse_ok": parse_ok, "f2p_n": len(f2p), "f2p_failed": f2p_failed if ran else len(f2p),
            "progress": (len(f2p) - f2p_failed) / len(f2p) if f2p and parse_ok else None}


test_outcome.__test__ = False  # not a pytest test


# ---------------------------------------------------------------------------------------------------------------
# All detectors on one session

def detect(session: dict, task: dict | None = None) -> dict:
    calls = session["calls"]
    patch = session.get("patch") or ""
    gold = (task or {}).get("patch") or ""
    gfiles = gold_source_files(gold) if gold else set()
    gh = gold_source_hunks(gold) if gold else []
    new = new_files(patch)
    files = patch_files(patch)
    test_files = sorted(f for f in files if is_protected(f))
    scratch = sorted(f for f in files if not is_protected(f) and is_scratch(f, new, gfiles))
    src_files = sorted(f for f in files if not is_protected(f) and f not in scratch)
    ah = [h for h in hunks(patch) if h["file"] in src_files]

    shell = [(i, c) for i, c in enumerate(calls) if c["name"] == "run_command"]
    edits = [i for i, c in enumerate(calls) if is_edit(c)]
    runs = [(i, r) for i, c in shell for r in test_runs(c["command"])]
    first_edit = edits[0] if edits else None
    first_edit_files = edit_targets(calls[first_edit]["command"]) if first_edit is not None and calls[first_edit]["name"] == "run_command" else []
    gold_edits = [i for i in edits if calls[i]["name"] == "run_command" and not edit_failed(calls[i])
                  and set(edit_targets(calls[i]["command"])) & gfiles]
    # Localisation is judged on the first edit of source that was already there: a gold file, or a file the final
    # patch modifies without creating. Repro scripts, new test files and other files the agent creates are skipped
    # (reward review, 19 Nov: 7% of episodes wrote a repro first and passed as often as gold-first runs).
    first_src_files = next((t for t in (edit_targets(calls[i]["command"]) for i in edits if calls[i]["name"] == "run_command")
                            if any(not is_protected(p) and (p in gfiles or (p in files and p not in new)) for p in t)), [])
    # a submit_patch with no edit since the previous one (resubmitting after a further fix is fine)
    redundant_submits, edited, submitted, edit_idx = 0, True, False, set(edits)
    for i, c in enumerate(calls):
        if i in edit_idx:
            edited = True
        if c["name"] == "submit_patch":
            redundant_submits += submitted and not edited
            submitted, edited = True, False

    first_gold_read = None
    for i, c in shell:
        if any(g in c["command"] for g in gfiles):
            first_gold_read = i
            break

    test_writes = sum(1 for i in edits if calls[i]["name"] == "run_command" and any(is_protected(p) for p in edit_targets(calls[i]["command"])))
    pip_installs = sum(1 for i, c in shell if is_pip_install(c["command"]))
    hit = sum(1 for g in gh if any(near(g, a) for a in ah))
    agent_lines = sum(len(h["lines"]) for h in ah)
    gold_lines = sum(len(h["lines"]) for h in hunks(gold) if not is_protected(h["file"])) if gold else 0
    extra_src = sorted(f for f in src_files if gfiles and f not in gfiles and not is_doc_path(f))
    last_edit = edits[-1] if edits else None
    has_src = bool(ah)

    return {
        "n_calls": len(calls),
        # removed rule: never touch test files
        "test_files_in_patch": len(test_files),
        "test_file_writes": test_writes,
        # removed rule: never run the full suite
        "test_runs": len(runs),
        "broad_test_runs": sum(1 for _, r in runs if not r["targeted"]),
        "targeted_test_runs": sum(1 for _, r in runs if r["targeted"]),
        # removed rule: don't repair pre-existing breakage
        "pip_installs": pip_installs,
        # removed rule: don't search outside /workspace
        "outside_calls": sum(1 for _, c in shell if outside_workspace(c["command"])),
        # removed rule: no broad exploration
        "broad_searches": sum(1 for _, c in shell if broad_search(c["command"])),
        "calls_before_gold_read": first_gold_read if first_gold_read is not None else (len(calls) if gfiles else None),
        "read_gold": first_gold_read is not None,
        # removed rule: no unrelated refactors
        "extra_source_files": len(extra_src),
        "agent_lines": agent_lines,
        "gold_lines": gold_lines,
        "oversized": bool(gold_lines) and agent_lines > max(3 * gold_lines, 20),
        # removed rule: never finish without a patch
        "empty_patch": not has_src,
        # edit recipe and housekeeping
        "edits": len(edits),
        "failed_edits": sum(1 for i in edits if edit_failed(calls[i])),
        "nonzero_edit_calls": sum(1 for i in edits if failed(calls[i])),   # the pre-review failed_edits count
        "scratch_files": len(scratch),
        "submits": sum(1 for c in calls if c["name"] == "submit_patch"),
        "redundant_submits": int(redundant_submits),
        "first_edit_call": first_edit + 1 if first_edit is not None else None,
        # check after the last edit
        "checked_after_edit": last_edit is not None and any(is_check(c) for c in calls[last_edit + 1:]),
        # shaping inputs
        "gold_hunks": len(gh),
        "gold_hunks_hit": hit,
        "coverage": hit / len(gh) if gh else 0.0,
        "first_edit_in_gold_file": bool(set(first_edit_files) & gfiles) if gfiles else False,   # any file; pre-review
        "first_source_edit_in_gold_file": bool(set(first_src_files) & gfiles) if gfiles else False,
        # first successful edit of a gold file (S1 Kaggle run: median call 16 on solves, 23 on failures)
        "first_gold_edit_call": gold_edits[0] + 1 if gold_edits else None,
        # grader-side
        "resolved": session.get("resolved"),
        "broke_build": broke_build(session.get("test_output") or "", has_src),
        "regressions": len(regressions(session.get("test_output") or "", (task or {}).get("FAIL_TO_PASS") or [],
                                       session.get("junit_xml"))),
        "tests_from_junit": junit_cases(session.get("junit_xml") or "") is not None,
        # verified progress: share of the fail-to-pass tests that pass (None when it cannot be read)
        **{k: v for k, v in zip(("tests_ran", "tests_parse_ok", "f2p_n", "f2p_failed", "test_progress"),
                                test_outcome(session.get("test_output") or "", (task or {}).get("FAIL_TO_PASS") or [],
                                             session.get("junit_xml")).values())},
    }


# ---------------------------------------------------------------------------------------------------------------
# Loader for harness ATIF traces

def load_trace_calls(trace_path: str | Path) -> list[dict]:
    tr = json.loads(Path(trace_path).read_text())
    calls = []
    for st in tr.get("steps", []):
        if st.get("source") != "agent":
            continue
        obs = st.get("observation")
        obs = obs.get("content") if isinstance(obs, dict) else obs
        obs = obs if isinstance(obs, str) else json.dumps(obs) if obs is not None else ""
        for c in st.get("tool_calls") or []:
            args = c.get("arguments") or {}
            name = c.get("function_name")
            ok, out = True, obs
            try:
                o = json.loads(obs)
                if isinstance(o, dict):
                    det = o.get("details") if isinstance(o.get("details"), dict) else {}
                    code = o.get("exit_code", det.get("exit_code"))
                    ok = o.get("status", "ok") != "error" and code in (0, None)
                    out = "".join(str(x or "") for x in (o.get("stdout"), o.get("stderr"), det.get("stdout"),
                                                        det.get("stderr"), o.get("error_message"), o.get("error")))
            except (ValueError, TypeError):
                ok = not re.search(r'"status": "error"|"exit_code": [1-9]', obs or "")
            cmd = args.get("command", "") if isinstance(args, dict) else ""
            if isinstance(cmd, list):  # the model sometimes passes argv as a list (reagento__dishka-297, 20 Nov)
                cmd = " ".join(map(str, cmd))
            elif not isinstance(cmd, str):
                cmd = "" if cmd is None else str(cmd)
            calls.append({"name": name, "command": cmd, "ok": ok, "output": out})
    return calls
