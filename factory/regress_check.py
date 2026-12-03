#!/usr/bin/env python
"""Regression check for passing rollouts (PASS_TO_PASS beyond the graded files), read by build_sft.py --regress.

The harness grader runs only the test files that the task's test_patch touches. The FAIL_TO_PASS and PASS_TO_PASS
lists of the factory tasks name tests in those files only, so a patch that breaks the rest of the suite still
passes. Example: iter2's frozen=True fix for fastapi_14372 passed the hidden test, but it leaves
`depends.dependency = type_annotation` in dependencies/utils.py raising FrozenInstanceError for `Depends()` with no
argument.

For each task this runs the repository's other test files (every test_*.py / *_test.py in the snapshot, minus the
test_patch files and conftest.py) through the harness's own verify_task, once with the gold patch and once with each
passing session's patch. A test that passes with gold and fails or errors with the agent's patch is a regression;
when one shows up, the agent arm runs again (--confirm) and only tests failing both times count, so flaky tests do
not drop an episode. Tests that fail with gold (environment gaps, network) never count.

One child process per task (own TMPDIR, as in soundness_check.py); the gold arm runs once per task. One JSON line per
session goes to --out: {run, task, seed, status, n_regressed, regressed (first 50), gold_failed, agent_failed,
scope_files, seconds}, where
status is ok | regressed | gold_incomplete | agent_incomplete | no_scope | error. Re-runs skip sessions already in
--out (except status error; pass --redo-status to re-check others, e.g. gold_incomplete).

When the gold run does not finish: if pytest stopped at startup because a conftest or test package imports a package
the sandbox lacks, that folder is dropped and the run retried (--max-excludes); if every file needs a missing package
the status is no_scope. If it still does not finish (a hanging test), the files run in chunks of --chunk-files with
--chunk-timeout each and chunks that do not finish with gold are dropped. Rows record excluded_dirs, dropped_files,
checked_files and groups.

Usage (Spark or CPU pod; each --run is a rollout dir and the factory root its tasks came from):
  KAGGLE_SANDBOX_DIR=$HOME/gemma4/sandbox-local .venv/bin/python factory/regress_check.py \
      --run results/iter1/roll-val data/factory/val --run results/iter1/roll-rebench data/factory/iter1 \
      --image swebench-sandbox:arm64 --concurrency 4 --out data/iter3/regress.jsonl
  build_sft.py ... --regress data/iter3/regress.jsonl [--require-regress-check]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

TEST_FILE = re.compile(r'(^|/)test_[^/]*\.py$|[^/]_test\.py$')
NODE_LINE = re.compile(r'^(FAILED|ERROR) (\S+)')
SUMMARY = re.compile(r'\b\d+ (passed|failed|errors?|skipped|deselected)\b.* in [\d.]+s|no tests ran in [\d.]+s')
EXTRA_PYTEST_FLAGS = ' --continue-on-collection-errors -rfE -p no:cacheprovider'
ABORT_CONFTEST = re.compile(r"ImportError while loading conftest '/workspace/([^']+)'")
ABORT_FILE = re.compile(r'File "/workspace/([^"]+\.py)"')
ABORT_LOC = re.compile(r'^([\w./-]+\.py):\d+: in <module>', re.M)


def scope_files(snapshot: Path, test_patch: str, max_files: int = 0) -> list[str]:
    """Test files in the snapshot, minus the test_patch files (graded already) and conftest.py."""
    from swegemma.models import extract_test_files_from_patch
    graded = set(extract_test_files_from_patch(test_patch))
    with tarfile.open(snapshot) as tf:
        names = [m.name[2:] if m.name.startswith('./') else m.name for m in tf.getmembers() if m.isfile()]
    files = sorted(n for n in names if TEST_FILE.search(n) and n not in graded and not n.endswith('conftest.py'))
    return files[:max_files] if max_files else files


def parse_run(output: str) -> tuple[set[str], bool]:
    """(failed or errored node ids, whether pytest reached its final summary) from the harness's test output."""
    stdout = output.split('\nSTDERR:\n', 1)[0]
    failed = {m.group(2) for m in map(NODE_LINE.match, stdout.splitlines()) if m}
    complete = bool(SUMMARY.search(stdout)) and 'Interrupted:' not in stdout
    return failed, complete


def abort_dir(output: str, files: list[str]) -> str | None:
    """Folder whose import stops pytest before any test runs: a conftest or test package that needs an optional
    dependency the sandbox lacks (e.g. tests/test_asyncio/conftest.py importing pytest_asyncio). Taken from the first
    workspace path in the traceback whose folder holds some of `files`; '.' means the whole suite; None if not found."""
    paths = ([m.group(1) for m in ABORT_CONFTEST.finditer(output)] + [m.group(1) for m in ABORT_FILE.finditer(output)]
             + [m.group(1) for m in ABORT_LOC.finditer(output)])
    for path in paths:
        d = str(Path(path).parent)
        if d == '.' or any(f.startswith(d + '/') for f in files):
            return d
    return None


def without(files: list[str], d: str) -> list[str]:
    return [] if d == '.' else [f for f in files if not f.startswith(d + '/')]


def check_task(a) -> list[dict]:
    """Child process: gold arm once, then each session's agent arm, for one task."""
    import tempfile
    tempfile.tempdir = os.environ.get('TMPDIR') or tempfile.tempdir
    from adk_submission import ModelRegistry
    from swegemma.config import EvalConfig
    from swegemma.harness import verification as _verification
    from swegemma.harness.verification import verify_task
    from swegemma.models import Task, load_tasks
    from swegemma.sandbox import ContainerConfig, ContainerManager

    root = Path(a.root).resolve()
    jobs = json.loads(Path(a.jobs).read_text())
    base = next((t for t in load_tasks(root / 'tasks.jsonl') if t.instance_id == a.one), None)
    if base is None:
        return [dict(j, status='error', error='task not in tasks.jsonl') for j in jobs]
    snapshot = root / 'snapshots' / f'{base.instance_id}.tgz'
    scope = scope_files(snapshot, base.test_patch, a.max_files)
    if not scope:
        return [dict(j, status='no_scope', scope_files=0) for j in jobs]

    @dataclass(frozen=True)
    class ScopedTask(Task):
        """verify_task runs task.test_files; point it at the rest of the suite instead of the test_patch files."""
        scope: tuple[str, ...] = ()

        @property
        def test_files(self) -> list[str]:
            return list(self.scope)
    fields = {k: getattr(base, k) for k in Task.__dataclass_fields__}

    # keep going past collection errors and list every failure in the short summary
    orig_exec = _verification.sandbox_exec

    async def exec_with_flags(docker, sid, command, **kw):
        if ' -m pytest ' in command:
            command = command.replace(' -q', ' -q' + EXTRA_PYTEST_FLAGS, 1)
        return await orig_exec(docker, sid, command, **kw)
    _verification.sandbox_exec = exec_with_flags

    wheels = root / 'wheels' / base.instance_id
    if not wheels.is_dir() and any((root / 'wheels').glob('*.whl')):
        wheels = root / 'wheels'  # public data layout: one shared wheels dir
    def make_cfg(timeout: int):
        return EvalConfig(tasks_path=root / 'tasks.jsonl', snapshots_dir=root / 'snapshots',
                          results_dir=Path(os.environ['TMPDIR']) / 'verify', submission_dir=Path(a.bundle),
                          models=ModelRegistry(), image=a.image, sandbox=a.sandbox,
                          wheels_dir=wheels if wheels.is_dir() else None,
                          verification_timeout_seconds=timeout, display_mode='quiet')
    cfg, cfg_chunk = make_cfg(a.timeout), make_cfg(a.chunk_timeout)
    if a.sandbox == 'subprocess':
        from soundness_check import make_subprocess_manager
        docker = make_subprocess_manager(a, Path(os.environ['TMPDIR']) / 'sbx', _verification)
    else:
        docker = ContainerManager(ContainerConfig(image=a.image, network_mode='none'))

    async def run_group(c, files: list[str], patch: str):
        r = await verify_task(docker, c, ScopedTask(**fields, scope=tuple(files)), snapshot, agent_patch=patch, fast_path=True)
        out = r.test_output or ''
        return (*parse_run(out), out)

    async def plan_gold():
        """Groups of test files that run to the end with the gold patch, and the tests that fail with gold.
        First the whole scope; when pytest stops at startup on a folder that needs a missing package, that folder is
        dropped and the run retried (--max-excludes times). If it still does not finish (a hang or timeout), the scope
        runs in chunks of --chunk-files with --chunk-timeout each, and chunks that do not finish with gold are dropped."""
        files, excluded = list(scope), []
        for _ in range(a.max_excludes + 1):
            if not files:
                return [], set(), excluded, 0
            failed, ok, out = await run_group(cfg, files, base.patch)
            if ok:
                return [files], failed, excluded, 0
            d = abort_dir(out, files)
            if d is None:
                break
            excluded.append(d)
            files = without(files, d)
        groups, gold_failed, dropped = [], set(), 0
        for i in range(0, len(files), a.chunk_files):
            chunk = files[i:i + a.chunk_files]
            for _ in range(a.max_excludes + 1):
                failed, ok, out = await run_group(cfg_chunk, chunk, base.patch)
                if ok:
                    groups.append(chunk)
                    gold_failed |= failed
                    break
                d = abort_dir(out, chunk)
                if d is None:
                    dropped += len(chunk)
                    break
                excluded.append(d)
                kept = without(chunk, d)
                dropped += len(chunk) - len(kept)
                chunk = kept
                if not chunk:
                    break
        return groups, gold_failed, excluded, dropped

    async def agent_run(patch: str, groups):
        failed = set()
        for g in groups:
            f, ok, _ = await run_group(cfg if len(groups) == 1 else cfg_chunk, g, patch)
            if not ok:
                return failed, False
            failed |= f
        return failed, True

    async def run_all() -> list[dict]:
        out = []
        t0 = time.time()
        try:
            groups, gold_failed, excluded, dropped = await plan_gold()
        except Exception as e:  # noqa: BLE001
            return [dict(j, status='error', error=f'gold: {e!r}'[:300]) for j in jobs]
        info = dict(scope_files=len(scope), checked_files=sum(map(len, groups)), groups=len(groups),
                    excluded_dirs=excluded, dropped_files=dropped)
        if not groups:
            st = 'no_scope' if excluded and not dropped else 'gold_incomplete'  # no_scope: every file needs a missing package
            return [dict(j, status=st, **info) for j in jobs]
        gold_s = round(time.time() - t0, 1)
        for j in jobs:
            t1 = time.time()
            rec = dict(j, gold_failed=len(gold_failed), gold_seconds=gold_s, **info)
            try:
                patch = Path(j['patch']).read_text()
                failed, ok = await agent_run(patch, groups)
                if not ok:
                    rec['status'] = 'agent_incomplete'
                else:
                    new = failed - gold_failed
                    for _ in range(a.confirm if new else 0):
                        again, ok2 = await agent_run(patch, groups)
                        if ok2:
                            new &= again
                    rec.update(status='regressed' if new else 'ok', n_regressed=len(new), regressed=sorted(new)[:50],
                               agent_failed=len(failed))
            except Exception as e:  # noqa: BLE001
                rec.update(status='error', error=repr(e)[:300])
            rec['seconds'] = round(time.time() - t1, 1)
            out.append(rec)
        return out
    return asyncio.run(run_all())


def run_child(root: Path, iid: str, jobs: list[dict], a) -> list[dict]:
    tmp = Path(a.tmp_dir or root / 'tmp').resolve() / f'regress-{iid}'
    tmp.mkdir(parents=True, exist_ok=True)
    jp = tmp / 'jobs.json'
    jp.write_text(json.dumps(jobs))
    env = dict(os.environ, TMPDIR=str(tmp))
    if a.sandbox_dir:
        env['KAGGLE_SANDBOX_DIR'] = a.sandbox_dir
    cmd = [sys.executable, __file__, '--one', iid, '--root', str(root), '--jobs', str(jp), '--image', a.image,
           '--bundle', a.bundle, '--timeout', str(a.timeout), '--sandbox', a.sandbox, '--confirm', str(a.confirm),
           '--max-files', str(a.max_files),
           '--max-excludes', str(a.max_excludes), '--chunk-files', str(a.chunk_files), '--chunk-timeout', str(a.chunk_timeout)]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env,
                           timeout=(a.timeout * (2 + a.max_excludes) + a.timeout * 4) * (1 + len(jobs) * (1 + a.confirm)) + 1800)
        line = [l for l in p.stdout.splitlines() if l.startswith('[{') or l == '[]']
        recs = json.loads(line[-1]) if line else [dict(j, status='error', error=(p.stderr or p.stdout)[-600:]) for j in jobs]
    except subprocess.TimeoutExpired:
        recs = [dict(j, status='error', error='child timeout') for j in jobs]
    for r in recs:
        r['wall'] = round(time.time() - t0, 1)
    if not a.keep_tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    return recs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', nargs=2, action='append', default=[], metavar=('RUN', 'ROOT'),
                    help='rollout dir (results.jsonl, s<seed>/<task>/patch.diff) and the factory root of its tasks')
    ap.add_argument('--out', required=False, help='JSON lines, one per session')
    ap.add_argument('--image', default=os.environ.get('SANDBOX_IMAGE', 'swebench-sandbox:latest'))
    ap.add_argument('--sandbox', choices=['docker', 'subprocess'], default='docker')
    ap.add_argument('--sandbox-dir', default=None, help='KAGGLE_SANDBOX_DIR for the children (setup.py variant)')
    ap.add_argument('--bundle', default='bundles/budget-fit', help='any valid bundle dir (EvalConfig needs one)')
    ap.add_argument('--timeout', type=int, default=900, help='pytest timeout per arm, seconds')
    ap.add_argument('--confirm', type=int, default=1, help='re-runs of the agent arm when it shows a regression')
    ap.add_argument('--max-excludes', type=int, default=3, help='folders dropped when pytest stops at startup on a missing package')
    ap.add_argument('--chunk-files', type=int, default=10, help='test files per run when the whole scope does not finish')
    ap.add_argument('--chunk-timeout', type=int, default=300, help='pytest timeout per chunk, seconds')
    ap.add_argument('--max-files', type=int, default=0, help='cap on test files per task (0 = all)')
    ap.add_argument('--include-failing', action='store_true', help='also check sessions that did not resolve')
    ap.add_argument('--concurrency', type=int, default=4)
    ap.add_argument('--tmp-dir', default=None)
    ap.add_argument('--keep-tmp', action='store_true')
    ap.add_argument('--limit', type=int, default=0, help='first N tasks only')
    ap.add_argument('--redo-status', nargs='*', default=[], help='re-check sessions whose last row has these statuses')
    ap.add_argument('--one', default=None, help=argparse.SUPPRESS)
    ap.add_argument('--root', default=None, help=argparse.SUPPRESS)
    ap.add_argument('--jobs', default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        print(json.dumps(check_task(a)))
        return 0
    if not a.run or not a.out:
        ap.error('--run RUN ROOT (repeatable) and --out are required')

    out = Path(a.out)
    done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r.get('status') != 'error' and r.get('status') not in a.redo_status:
                    done.add((r['run'], r['task'], r['seed']))
    groups = defaultdict(list)
    n_sessions = 0
    for run, root in a.run:
        run_abs = str(Path(run).resolve())
        for l in (Path(run) / 'results.jsonl').read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get('resolved') is None or not (r['resolved'] or a.include_failing):
                continue
            pp = Path(run) / f"s{r['seed']}" / r['instance_id'] / 'patch.diff'
            if not pp.exists() or not pp.read_text().strip():
                continue
            n_sessions += 1
            if (run_abs, r['instance_id'], r['seed']) in done:
                continue
            groups[(str(Path(root).resolve()), r['instance_id'])].append(
                {'run': run_abs, 'task': r['instance_id'], 'seed': r['seed'], 'patch': str(pp.resolve())})
    todo = list(groups.items())[:a.limit or None]
    print(f'{n_sessions} sessions with a patch, {len(done)} checked, {sum(len(v) for _, v in todo)} to check on '
          f'{len(todo)} tasks at concurrency {a.concurrency}; image {a.image}', flush=True)
    status = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool, out.open('a') as f:
        futs = {pool.submit(run_child, Path(root), iid, jobs, a): iid for (root, iid), jobs in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            for rec in fut.result():
                f.write(json.dumps(rec) + '\n')
                status[rec['status']] += 1
                print(f"[{i}/{len(todo)}] {rec['task']:<40} s{rec['seed']:<5} {rec['status']:<16} "
                      f"scope={rec.get('scope_files')} gold_failed={rec.get('gold_failed')} "
                      f"regressed={rec.get('n_regressed')} {(rec.get('error') or '')[:80]}", flush=True)
            f.flush()
    print('\nstatus:', dict(status.most_common()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
