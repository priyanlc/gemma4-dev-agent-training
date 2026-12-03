#!/usr/bin/env python
"""Detect the check-fix-check-submit habit in agent traces, for build_sft.py episode ranking (SFT round 3, change 7).

The habit: a check runs before the first source edit and shows the problem, the agent edits, the SAME check runs
after the last edit and passes, then the agent submits with no edit in between. Evidence for preferring it: in the
round 2 Kaggle base run, sessions with a successful check after the last edit solved 18 of 30, the rest 3 of 14.

What counts (shell-only bundles and the six-tool bundles alike):
  edit   edit_file / write_file, or a run_command that writes a .py file in the repository: Path("x.py") with
         write_bytes / write_text, open("x.py", "w"), sed -i, or a shell redirect into a .py file. Writes under /tmp,
         to test files and to scratch names (repro*, debug*, test_*) do not count; such commands are checks.
  check  a run_command that runs code and is not an edit: pytest / unittest, `python3 <script>`, `python3 -c`, or a
         `python3 -` heredoc.
  key    what makes two checks "the same": the pytest test files (node ids, -k and flags dropped, so one failing test
         then its whole file counts), the unittest target, the script path, or
         the whitespace-normalised code of a -c or heredoc check. A check whose target is a /tmp script written in
         the same command (cat > /tmp/x.py <<EOF ... ; python3 /tmp/x.py) is keyed by that path.
  fails  non-zero exit code, a Traceback, AssertionError, or a pytest summary with failed or error counts. Pytest
         piped through tail exits 0, so its summary line decides.
  passes exit 0, no Traceback or AssertionError, no failed or error count.

Per session flags:
  repro_before     some check before the first edit fails
  verified_after   some check after the last edit passes
  same_check       one key runs before the first edit and after the last, and the post-edit run passes
  pattern          same_check, the pre-edit run of that key fails, and submit_patch comes after the last edit
  pattern_changed  as pattern, but the pre-edit run only printed different output (a print-based repro: exit 0 both
                   times, "Result: True" then "Result: False")
Rank key for build_sft (lower is better): (0 if pattern or pattern_changed else 1, tool_calls).

Usage:
  python factory/check_pattern.py results/pilot-shell36/iter1 results/pilot-shell36/iter3 --out pattern.jsonl
Each positional argument is a rollout dir with results.jsonl (rows carry "trace" and "resolved") or a trace file.
Prints counts over all sessions and over resolved ones.
"""
import argparse, glob, hashlib, json, re, shlex, sys
from pathlib import Path

# literal write targets: Path("x").write_*, open("x", "w"), sed -i ... x, > x
WRITE_TARGETS = [
    re.compile(r"Path\(\s*['\"]([^'\"]+)['\"]\s*\)(?=[^\n]*\n(?:.*\n)*?.*\.write_(?:bytes|text))"),
    re.compile(r"open\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"][wa]b?\+?['\"]"),
    re.compile(r"\bsed\s+-i(?:\s+-\S+)*\s+(?:'[^']*'|\"[^\"]*\"|\S+)\s+([\w./-]+)"),
    re.compile(r"(?<![0-9&])>>?\s*([\w./-]+\.py)\b"),
]
SCRATCH = re.compile(r"(^|/)(test_[^/]*|[^/]*_test\.py|repro[^/]*|reproduce[^/]*|debug[^/]*|scratch[^/]*|tmp[^/]*)$|(^|/)tests?/")
RUN_RE = re.compile(r"\bpytest\b|\bunittest\b|\bpython3?\b")
PYTEST_SUMMARY = re.compile(r"(\d+) (failed|error|errors|passed)\b")
TRACEBACK = re.compile(r"Traceback \(most recent call last\)|AssertionError|^E\s{3}", re.M)


def observation(step):
    ob = step.get("observation")
    raw = ob.get("content", "") if isinstance(ob, dict) else str(ob or "")
    try:
        d = json.loads(raw)
    except (ValueError, TypeError):
        return None, raw, raw
    det = d.get("details") or {}
    code = d.get("exit_code", det.get("exit_code"))
    out = (d.get("stdout") or det.get("stdout") or "") + "\n" + (d.get("stderr") or det.get("stderr") or "")
    if d.get("status") == "error" and code is None:
        code = 1
    return code, out, d.get("status")


def is_source_edit(cmd):
    """True if the command writes a .py source file in the repository (not /tmp, not a test or scratch file)."""
    for rx in WRITE_TARGETS:
        for path in rx.findall(cmd):
            path = path.removeprefix("/workspace/").removeprefix("./")
            if path.endswith(".py") and not path.startswith("/") and not SCRATCH.search(path):
                return True
    return False


def check_key(cmd):
    """Identity of a check command, or None if the command does not run code."""
    if not RUN_RE.search(cmd):
        return None
    m = re.search(r"\b(?:python3?\s+-m\s+)?pytest\b([^|;&]*)", cmd)
    if m:
        try:
            args = shlex.split(m.group(1))
        except ValueError:
            args = m.group(1).split()
        keep, i = [], 0
        while i < len(args):
            a = args[i]
            if a in ("-k", "-m", "-p", "-c", "--tb", "-o") and i + 1 < len(args):
                i += 2; continue
            if re.match(r"^\d*>|^[|&]", a):
                break
            if not a.startswith("-") and not a.isdigit():
                keep.append(a.split("::")[0])
            i += 1
        return "pytest " + " ".join(sorted(set(keep)))
    m = re.search(r"\bunittest\b\s+([\w./:-]+)", cmd)
    if m:
        return "unittest " + m.group(1)
    m = re.search(r"\bpython3?\s+(-c|-)\s", cmd)
    if m:
        body = cmd[m.end():]
        body = re.sub(r"^\s*<<\s*['\"]?(\w+)['\"]?\s*\n", "", body)
        body = re.sub(r"\n\s*EOF\s*$", "", body.strip())
        return "code " + hashlib.sha1(re.sub(r"\s+", " ", body).strip().encode()).hexdigest()[:12]
    m = re.search(r"\bpython3?\s+(?!-)([\w./-]+\.py)", cmd)
    if m:
        return "script " + m.group(1)
    return None


def outcome(code, out):
    counts = {k: int(n) for n, k in PYTEST_SUMMARY.findall(out)}
    bad = counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0)
    if code not in (0, None) or bad or TRACEBACK.search(out):
        return "fail"
    return "pass"


def analyse(trace):
    events = []  # (index, kind, key, outcome, output digest)
    n = 0
    for s in trace.get("steps", []):
        if s.get("source") != "agent":
            continue
        for tc in s.get("tool_calls") or []:
            fn = tc.get("function_name"); args = tc.get("arguments") or {}
            code, out, status = observation(s)
            if fn == "submit_patch":
                if status == "ok":
                    events.append((n, "submit", None, None, None))
                continue
            if fn == "get_status":
                continue
            n += 1
            if fn in ("edit_file", "write_file"):
                path = str(args.get("filepath") or args.get("path") or "")
                if status == "ok" and not path.startswith("/tmp"):
                    events.append((n, "edit", None, None, None))
                continue
            if fn != "run_command":
                continue
            cmd = str(args.get("command") or "")
            if is_source_edit(cmd):
                if code in (0, None) and status == "ok" and "AssertionError" not in out:
                    events.append((n, "edit", None, None, None))
                continue
            key = check_key(cmd)
            if key:
                events.append((n, "check", key, outcome(code, out), hashlib.sha1(out.strip().encode()).hexdigest()[:12]))
    edits = [e[0] for e in events if e[1] == "edit"]
    r = dict(tool_calls=n, n_checks=sum(e[1] == "check" for e in events), n_edits=len(edits),
             repro_before=False, verified_after=False, same_check=False, pattern=False, pattern_changed=False, key=None)
    if not edits:
        return r
    first, last = edits[0], edits[-1]
    before = [e for e in events if e[1] == "check" and e[0] < first]
    after = [e for e in events if e[1] == "check" and e[0] > last]
    submit_after = any(e[1] == "submit" and e[0] >= last for e in events)
    r["repro_before"] = any(e[3] == "fail" for e in before)
    r["verified_after"] = any(e[3] == "pass" for e in after)
    for a in after:
        if a[3] != "pass":
            continue
        pre = [b for b in before if b[2] == a[2]]
        if not pre:
            continue
        r["same_check"] = True; r["key"] = a[2]
        if submit_after and any(b[3] == "fail" for b in pre):
            r["pattern"] = True; break
        if submit_after and any(b[4] != a[4] for b in pre):
            r["pattern_changed"] = True
    return r


def sessions(paths):
    for p in map(Path, paths):
        if p.is_dir() and (p / "results.jsonl").exists():
            for line in open(p / "results.jsonl"):
                row = json.loads(line)
                yield row.get("instance_id"), row.get("seed"), row.get("resolved"), Path(row["trace"]) if row.get("trace") else None
        elif p.is_dir():
            for f in sorted(glob.glob(str(p / "**/trace_*.json"), recursive=True)):
                yield Path(f).stem[6:], None, None, Path(f)
        else:
            yield p.stem[6:], None, None, p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default=None, help="write one JSON line per session")
    a = ap.parse_args()
    rows = []
    for task, seed, resolved, trace in sessions(a.paths):
        if trace is None or not trace.exists():
            continue
        r = analyse(json.load(open(trace)))
        r.update(task=task, seed=seed, resolved=resolved, trace=str(trace),
                 rank=(0 if (r["pattern"] or r["pattern_changed"]) else 1, r["tool_calls"]))
        rows.append(r)
    if a.out:
        with open(a.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    flags = ["repro_before", "verified_after", "same_check", "pattern", "pattern_changed"]
    for label, sel in (("all", rows), ("resolved", [r for r in rows if r["resolved"]]),
                       ("failed", [r for r in rows if r["resolved"] is False])):
        if not sel:
            continue
        either = sum(r["pattern"] or r["pattern_changed"] for r in sel)
        print(f"{label:9s} n={len(sel):4d}  " + "  ".join(f"{k} {sum(r[k] for r in sel)}" for k in flags)
              + f"  pattern_any {either} ({100 * either / len(sel):.0f}%)")
    known = [r for r in rows if r["resolved"] is not None]
    for k in ("pattern", "verified_after"):
        yes = [r for r in known if r[k] or (k == "pattern" and r["pattern_changed"])]
        no = [r for r in known if r not in yes]
        if yes and no:
            print(f"resolved | {k}{'/changed' if k == 'pattern' else ''}: {sum(r['resolved'] for r in yes)}/{len(yes)}"
                  f"  without: {sum(r['resolved'] for r in no)}/{len(no)}")


if __name__ == "__main__":
    sys.exit(main())
