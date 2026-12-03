#!/usr/bin/env python
"""Soundness check of converted tasks with the harness's own Container-B grader (swegemma verify_task).

A task is sound iff the gold patch resolves and the empty patch does not.  Each task runs in its own subprocess
with its own TMPDIR, because the harness caches the unpacked site-packages tar under $TMPDIR/swegemma_sp_cache_v8
by a fixed name (sp_base) and every task here has its own wheels/<id>/ environment.

Parent: schedules --concurrency children, appends one JSON line per task to --out, writes sound_ids.txt and a
summary.  Re-runs skip tasks already in --out.  Child (--one ID): grades gold and empty and prints the record.

Usage (Spark):
  KAGGLE_SANDBOX_DIR=$HOME/gemma4/sandbox-local .venv/bin/python factory/soundness_check.py \
      --root data/factory/val --image swebench-sandbox:arm64 --concurrency 4
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def make_subprocess_manager(a, base_dir: Path, verification_module, *more_modules):
    """SubprocessManager (per-task venv, no Docker) plus the two install steps the harness skips for it.

    The harness copies wheels_dir into the sandbox as /wheels/<dirname>/ and then returns early from
    install_editable_package and install_test_dependencies for SubprocessManager, so without this patch the
    sandbox venv is empty.  Here every wheel is installed with --no-deps (the per-task dir is a complete freeze)
    and the repository is installed editable.  Needs network only for build backends of editable installs.
    """
    from swegemma.sandbox.subprocess import SubprocessManager

    base_dir.mkdir(parents=True, exist_ok=True)
    mgr = SubprocessManager(timeout_seconds=a.timeout, base_dir=base_dir, system_site_packages=False)

    def install_env(docker, container_id, *args, **kwargs):
        # Run pip on the host with the sandbox's own paths: exec() rewrites /tmp, /workspace and /wheels tokens
        # in commands, which mangles absolute host paths, and /wheels only resolves when *.whl sit at its top level.
        if not isinstance(docker, SubprocessManager):
            return
        import glob as _glob
        import subprocess as _sp
        paths = docker._sandboxes[container_id]
        py = str(paths['venv'] / 'bin' / 'python')
        wheels = sorted(_glob.glob(str(paths['wheels'] / '**' / '*.whl'), recursive=True))
        env = dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK='1', PIP_NO_CACHE_DIR='1')
        steps = [[py, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', *wheels],
                 [py, '-m', 'pip', 'install', '-q', '--no-deps', '-e', str(paths['workspace'])]]
        for cmd in steps:
            r = _sp.run(cmd, capture_output=True, text=True, timeout=a.timeout, env=env)
            if r.returncode != 0:
                print(f'# env install failed ({r.returncode}): {" ".join(cmd[:6])} :: {(r.stderr or r.stdout)[-400:]}', file=sys.stderr)

    def noop(*args, **kwargs):
        return None

    for mod in (verification_module, *more_modules):
        if hasattr(mod, 'install_editable_package'):
            mod.install_editable_package = install_env
        if hasattr(mod, 'install_test_dependencies'):
            mod.install_test_dependencies = noop
    return mgr


def grade_one(a) -> dict:
    """Child process: gold then empty control for one task."""
    import tempfile
    tempfile.tempdir = os.environ.get('TMPDIR') or tempfile.tempdir
    from adk_submission import ModelRegistry
    from swegemma.config import EvalConfig
    from swegemma.harness import verification as _verification
    from swegemma.harness.verification import verify_task
    from swegemma.models import load_tasks
    from swegemma.sandbox import ContainerConfig, ContainerManager

    root = Path(a.root).resolve()
    tasks = [t for t in load_tasks(root / 'tasks.jsonl') if t.instance_id == a.one]
    if not tasks:
        return {'instance_id': a.one, 'status': 'err', 'error': 'task not in tasks.jsonl'}
    task = tasks[0]
    wheels = root / 'wheels' / task.instance_id
    cfg = EvalConfig(tasks_path=root / 'tasks.jsonl', snapshots_dir=root / 'snapshots',
                     results_dir=root / 'verify' / task.instance_id, submission_dir=Path(a.bundle),
                     models=ModelRegistry(), image=a.image, sandbox=a.sandbox,
                     wheels_dir=wheels if wheels.is_dir() else None,
                     verification_timeout_seconds=a.timeout, display_mode='quiet')
    if a.sandbox == 'subprocess':
        docker = make_subprocess_manager(a, Path(a.tmp_dir or root / 'tmp').resolve() / task.instance_id, _verification)
    else:
        docker = ContainerManager(ContainerConfig(image=a.image, network_mode='none'))
    rec: dict = {'instance_id': task.instance_id, 'repo': task.repo, 'wheels': len(list(wheels.glob('*.whl'))) if wheels.is_dir() else 0}

    async def controls():
        for label, patch in (('gold', task.patch), ('empty', '')):
            t0 = time.time()
            try:
                r = await verify_task(docker, cfg, task, root / 'snapshots' / f'{task.instance_id}.tgz',
                                      agent_patch=patch, fast_path=True)
                rec[label] = {'resolved': bool(r.resolved), 'exit': r.test_exit_code, 'error': (r.error or '')[:300],
                              'tail': (r.test_output or '')[-600:], 'seconds': round(time.time() - t0, 1)}
                logdir = root / 'verify' / task.instance_id
                logdir.mkdir(parents=True, exist_ok=True)
                (logdir / f'{label}.log').write_text((r.test_output or '') + '\n--- error: ' + (r.error or ''))
            except Exception as e:  # noqa: BLE001
                rec[label] = {'resolved': None, 'error': repr(e)[:400], 'seconds': round(time.time() - t0, 1)}
            if label == 'gold' and rec['gold']['resolved'] is not True and a.skip_empty_on_gold_fail:
                rec['empty'] = {'resolved': None, 'error': 'skipped: gold failed', 'seconds': 0}
                break
    asyncio.run(controls())
    g, e = rec['gold']['resolved'], rec['empty']['resolved']
    rec['sound'] = (g is True and e is False)
    rec['status'] = 'sound' if rec['sound'] else ('gold_fails' if g is not True else ('empty_passes' if e is True else 'empty_error'))
    return rec


def run_child(iid: str, a, root: Path) -> dict:
    tmp = Path(a.tmp_dir or root / 'tmp').resolve() / iid
    tmp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TMPDIR=str(tmp.resolve()))
    env.setdefault('KAGGLE_SANDBOX_DIR', a.sandbox_dir or env.get('KAGGLE_SANDBOX_DIR', ''))
    cmd = [sys.executable, __file__, '--one', iid, '--root', str(root), '--image', a.image, '--bundle', a.bundle,
           '--timeout', str(a.timeout), '--sandbox', a.sandbox] + (['--tmp-dir', a.tmp_dir] if a.tmp_dir else []) + (['--skip-empty-on-gold-fail'] if a.skip_empty_on_gold_fail else [])
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=a.timeout * 2 + 900)
        line = [l for l in p.stdout.splitlines() if l.startswith('{')]
        rec = json.loads(line[-1]) if line else {'instance_id': iid, 'status': 'err',
                                                 'error': (p.stderr or p.stdout)[-800:], 'exit': p.returncode}
    except subprocess.TimeoutExpired:
        rec = {'instance_id': iid, 'status': 'err', 'error': 'child timeout'}
    rec['wall'] = round(time.time() - t0, 1)
    if not a.keep_tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True, help='factory output dir (tasks.jsonl, snapshots/, wheels/)')
    ap.add_argument('--image', default='swebench-sandbox:latest')
    ap.add_argument('--sandbox', choices=['docker', 'subprocess'], default='docker',
                    help='subprocess = per-task venv on the host (no Docker; e.g. RunPod CPU pods)')
    ap.add_argument('--bundle', default='bundles/budget-fit', help='any valid bundle dir (EvalConfig needs one)')
    ap.add_argument('--timeout', type=int, default=300, help='verification timeout per control')
    ap.add_argument('--concurrency', type=int, default=4)
    ap.add_argument('--out', default=None, help='default <root>/soundness.jsonl')
    ap.add_argument('--sandbox-dir', default=None, help='KAGGLE_SANDBOX_DIR for the children (setup.py variant)')
    ap.add_argument('--skip-empty-on-gold-fail', action='store_true')
    ap.add_argument('--keep-tmp', action='store_true')
    ap.add_argument('--tmp-dir', default=None, help='per-task TMPDIR/sandbox base (default <root>/tmp; use a fast local disk)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--only', action='append', default=[])
    ap.add_argument('--only-file', default=None, help='file with one instance_id per line (adds to --only)')
    ap.add_argument('--redo', action='store_true', help='re-grade the --only tasks; the new row wins')
    ap.add_argument('--one', default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        print(json.dumps(grade_one(a)))
        return 0

    root = Path(a.root).resolve()
    out = Path(a.out or root / 'soundness.jsonl')
    ids = [json.loads(l)['instance_id'] for l in (root / 'tasks.jsonl').read_text().splitlines() if l.strip()]
    if a.only_file:
        a.only += [l.strip() for l in Path(a.only_file).read_text().splitlines() if l.strip()]
    if a.only:
        ids = [i for i in ids if i in set(a.only)]
    done = {}
    if out.exists():
        for l in out.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r.get('status') != 'err':
                    done[r['instance_id']] = r
    todo = [i for i in ids if i not in done or (a.redo and a.only)]
    if a.limit:
        todo = todo[:a.limit]
    print(f'{len(ids)} tasks, {len(done)} graded, {len(todo)} to do at concurrency {a.concurrency}; image {a.image}', flush=True)
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool, out.open('a') as f:
        futs = {pool.submit(run_child, iid, a, root): iid for iid in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            f.write(json.dumps(rec) + '\n')
            f.flush()
            if rec.get('status') != 'err':
                done[rec['instance_id']] = rec
            g = rec.get('gold', {}) or {}
            e = rec.get('empty', {}) or {}
            print(f"[{i}/{len(todo)}] {rec['instance_id']:<40} {rec.get('status'):<14} gold={g.get('resolved')} ({g.get('exit')}) "
                  f"empty={e.get('resolved')} ({e.get('exit')}) {rec.get('wall')}s {(rec.get('error') or g.get('error') or '')[:90]}", flush=True)
    sound = sorted(i for i, r in done.items() if r.get('sound'))
    (root / 'sound_ids.txt').write_text('\n'.join(sound) + ('\n' if sound else ''))
    by_status = Counter(r.get('status') for r in done.values())
    by_repo = Counter(r['repo'] for r in done.values() if r.get('sound'))
    print(f"\nSOUND {len(sound)}/{len(ids)} ({100 * len(sound) / max(1, len(ids)):.0f}%) -> {root / 'sound_ids.txt'}")
    print('status:', dict(by_status.most_common()))
    print('sound per repo:', by_repo.most_common(12))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
