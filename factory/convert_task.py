#!/usr/bin/env python
"""Convert candidate tasks (from select_candidates.py) into the harness's on-disk format.

Per task:
  snapshots/<id>.tgz   shallow git checkout of base_commit, archived from inside the work tree (./.git/ included,
                       the same layout as the competition's snapshots), gzip with mtime 0.
  wheels/<id>/         the task's pinned environment as wheels for the sandbox interpreter (--python-version,
                       --platform; defaults match the local swebench-sandbox image: cp313 on this machine's arch).
                       Each pin is tried exactly first; a pin with no wheel for that interpreter is relaxed to the
                       newest wheel (recorded in `relaxed`); a package with no wheel at all is recorded in `missing`.
                       Pins naming the repository itself are dropped so /workspace is never shadowed by PyPI.
  tasks.jsonl          harness fields only (load_tasks ignores the rest).
  convert_status.jsonl one line per task: ok/err, wheel counts, relaxed/missing, seconds.  Re-runs skip finished tasks.

Usage (Spark): .venv/bin/python factory/convert_task.py --candidates data/factory/val/candidates.jsonl --out-dir data/factory/val --concurrency 6
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HARNESS_FIELDS = ('instance_id', 'repo', 'base_commit', 'problem_statement', 'patch', 'test_patch', 'hints_text',
                  'created_at', 'FAIL_TO_PASS', 'PASS_TO_PASS')
SKIP_PINS = {'pip', 'distribute'}
ALWAYS = ['pytest', 'setuptools', 'wheel']
# version caps for packages added without a pin: setuptools 81+ no longer ships pkg_resources, which old repos import
UNPINNED_SPEC = {'setuptools': '<81'}
SKIP_EXTRAS = {'doc', 'docs', 'documentation', 'lint', 'typing', 'mypy', 'release', 'publish'}  # py3.12/3.13 venvs ship neither setuptools (pkg_resources) nor wheel
_repo_locks: dict[str, threading.Lock] = {}
_repo_locks_guard = threading.Lock()


def norm(name: str) -> str:
    return re.sub(r'[-_.]+', '_', name).lower()


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    kw.setdefault('text', True)
    return subprocess.run(cmd, capture_output=True, **kw)


def repo_lock(repo: str) -> threading.Lock:
    with _repo_locks_guard:
        return _repo_locks.setdefault(repo, threading.Lock())


def default_platforms() -> list[str]:
    m = platform.machine()
    if m in ('x86_64', 'AMD64'):
        return ['manylinux_2_17_x86_64', 'manylinux2014_x86_64', 'manylinux_2_28_x86_64', 'manylinux_2_35_x86_64',
                'manylinux1_x86_64', 'linux_x86_64', 'any']
    return ['manylinux_2_17_aarch64', 'manylinux2014_aarch64', 'manylinux_2_28_aarch64', 'manylinux_2_35_aarch64',
            'linux_aarch64', 'any']


def make_snapshot(task: dict, cache: Path, dest: Path, timeout: int) -> None:
    """Shallow checkout of base_commit into a temp dir, archived as ./<files> with ./.git/."""
    repo, sha = task['repo'], task['base_commit']
    url = f'https://github.com/{repo}.git'
    with repo_lock(repo):
        bare = (cache / (repo.replace('/', '__') + '.git')).resolve()
        if not bare.exists():
            r = run(['git', 'init', '--bare', '--quiet', str(bare)])
            if r.returncode:
                raise RuntimeError('git init: ' + r.stderr[-500:])
            run(['git', '--git-dir', str(bare), 'remote', 'add', 'origin', url])
        have = run(['git', '--git-dir', str(bare), 'cat-file', '-e', f'{sha}^{{commit}}']).returncode == 0
        if not have:
            r = run(['git', '--git-dir', str(bare), 'fetch', '--quiet', '--depth=1', 'origin', sha], timeout=timeout)
            if r.returncode:
                raise RuntimeError('git fetch: ' + r.stderr[-500:])
    with tempfile.TemporaryDirectory(prefix='snap_', dir=dest.parent.parent / 'tmp') as td:
        wt = Path(td) / 'workspace'
        wt.mkdir()
        for cmd in (['git', 'init', '--quiet', str(wt)],
                    ['git', '-C', str(wt), 'fetch', '--quiet', '--depth=1', str(bare.resolve()), sha],
                    ['git', '-C', str(wt), 'checkout', '--quiet', '-b', 'base', sha]):
            r = run(cmd, timeout=timeout)
            if r.returncode:
                raise RuntimeError(' '.join(cmd[:3]) + ': ' + r.stderr[-500:])
        head = run(['git', '-C', str(wt), 'rev-parse', 'HEAD']).stdout.strip()
        if head != sha:
            raise RuntimeError(f'checkout produced {head}, wanted {sha}')
        tar = run(['tar', '-cf', '-', '--numeric-owner', '--owner=0', '--group=0', '--mtime=@0', '-C', str(wt), '.'],
                  text=False, timeout=timeout)
        if tar.returncode:
            raise RuntimeError('tar: ' + tar.stderr.decode(errors='replace')[-500:])
        tmp = dest.with_suffix('.tgz.tmp')
        with tmp.open('wb') as f, gzip.GzipFile(fileobj=f, mode='wb', mtime=0, filename='') as gz:
            gz.write(tar.stdout)
        tmp.replace(dest)


def pip_download(pip: str, specs: list[str], dest: Path, pyver: str, plats: list[str], timeout: int) -> subprocess.CompletedProcess:
    cmd = [pip, 'download', '-q', '--no-deps', '--only-binary=:all:', '--python-version', pyver, '-d', str(dest),
           '--disable-pip-version-check']
    for p in plats:
        cmd += ['--platform', p]
    return run(cmd + specs, timeout=timeout)


def declared_dependencies(task: dict, a) -> list[str]:
    """Package names from the snapshot's pyproject [project].dependencies, setup.cfg install_requires or setup.py."""
    import configparser
    import tarfile
    try:
        import tomllib
    except ImportError:  # pragma: no cover
        return []
    snap = Path(a.out_dir) / 'snapshots' / f"{task['instance_id']}.tgz"
    names: list[str] = []
    try:
        with tarfile.open(snap, 'r:gz') as tf:
            members = {m.name.lstrip('./'): m for m in tf.getmembers() if m.isfile()}
            def read(n):
                return tf.extractfile(members[n]).read().decode('utf-8', 'replace') if n in members else ''
            pyproject = read('pyproject.toml')
            if pyproject:
                try:
                    data = tomllib.loads(pyproject)
                    names += list(data.get('project', {}).get('dependencies', []) or [])
                    poetry = data.get('tool', {}).get('poetry', {}).get('dependencies', {}) or {}
                    names += [k for k in poetry if k.lower() != 'python']
                    flit = data.get('tool', {}).get('flit', {}).get('metadata', {}) or {}
                    names += list(flit.get('requires', []) or [])
                    for grp, deps in ((flit.get('requires-extra', {}) or {}).items()):
                        if grp.lower() not in SKIP_EXTRAS:
                            names += list(deps or [])
                    for grp, deps in ((data.get('project', {}).get('optional-dependencies', {}) or {}).items()):
                        if grp.lower() not in SKIP_EXTRAS:
                            names += list(deps or [])
                    for grp, deps in ((data.get('tool', {}).get('poetry', {}).get('extras', {}) or {}).items()):
                        if grp.lower() not in SKIP_EXTRAS:
                            names += list(deps or [])
                except Exception:
                    pass
            cfg = read('setup.cfg')
            if cfg:
                cp = configparser.ConfigParser()
                try:
                    cp.read_string(cfg)
                    names += [l for l in cp.get('options', 'install_requires', fallback='').splitlines()]
                except Exception:
                    pass
            setup_py = read('setup.py')
            if setup_py and not names:
                m = re.search(r'install_requires\s*=\s*\[(.*?)\]', setup_py, re.S)
                if not m:  # install_requires=<variable> defined earlier as a list literal
                    v = re.search(r'install_requires\s*=\s*([A-Za-z_][A-Za-z0-9_]*)', setup_py)
                    if v:
                        m = re.search(r'^\s*' + re.escape(v.group(1)) + r'\s*=\s*\[(.*?)\]', setup_py, re.S | re.M)
                if m:
                    names += re.findall(r'[\'"]([^\'"]+)[\'"]', m.group(1))
    except Exception:
        return []
    out = []
    for spec in names:
        spec = spec.strip()
        if not spec or spec.startswith('#'):
            continue
        if ';' in spec and 'extra ==' in spec:
            continue
        m = re.match(r'^([A-Za-z0-9][A-Za-z0-9._-]*)', spec)
        if m and norm(m.group(1)) not in {norm(x) for x in out}:
            out.append(m.group(1))
    return out


def close_requirements(wdir: Path, a, skip: str = '', rounds: int = 6) -> list[str]:
    """Download wheels for Requires-Dist entries that no wheel in wdir satisfies by name (markers evaluated for the
    sandbox interpreter, extras ignored), until nothing is missing. Unpinned packages pull their newest release,
    whose own dependencies the frozen pins do not cover (pytest 9 -> pygments, jsonschema 4.18+ -> referencing)."""
    import zipfile
    try:
        from packaging.requirements import Requirement
    except ImportError:  # pragma: no cover
        from pip._vendor.packaging.requirements import Requirement
    env = {'python_version': a.python_version, 'python_full_version': a.python_version + '.0', 'sys_platform': 'linux',
           'platform_system': 'Linux', 'os_name': 'posix', 'platform_machine': 'x86_64',
           'platform_python_implementation': 'CPython', 'implementation_name': 'cpython', 'extra': ''}
    added: list[str] = []
    for _ in range(rounds):
        have, need = set(), {}
        for whl in wdir.glob('*.whl'):
            have.add(norm(whl.name.split('-')[0]))
            try:
                with zipfile.ZipFile(whl) as zf:
                    meta = next((n for n in zf.namelist() if n.endswith('.dist-info/METADATA')), None)
                    lines = zf.read(meta).decode('utf-8', 'replace').splitlines() if meta else []
            except (zipfile.BadZipFile, OSError):
                continue
            for line in lines:
                if not line.startswith('Requires-Dist:'):
                    continue
                try:
                    req = Requirement(line.split(':', 1)[1].strip())
                except Exception:  # noqa: BLE001
                    continue
                if req.marker is not None and not req.marker.evaluate(env):
                    continue
                need.setdefault(norm(req.name), (req.name, str(req.specifier)))
        missing = [v for k, v in need.items() if k not in have and k not in added and k != skip and k not in SKIP_PINS]
        if not missing:
            break
        for name, spec in missing:
            ok = pip_download(a.pip, [name + spec], wdir, a.python_version, a.platforms, a.timeout).returncode == 0
            if not ok and spec:
                ok = pip_download(a.pip, [name], wdir, a.python_version, a.platforms, a.timeout).returncode == 0
            added.append(norm(name) if ok else norm(name) + '!')
    return added


def make_wheels(task: dict, wdir: Path, a) -> dict:
    repo_short = norm(task['repo'].split('/')[-1])
    pins, dropped, unpinned = [], [], []
    for spec in task['env']['pins']:
        m = re.match(r'^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?\s*==\s*([^\s;#]+)', spec)
        if not m:
            # direct reference (`name @ file:///croot/...` from conda envs, or a git URL): keep the package unpinned.
            # Dropping it lost pytest's own deps (pluggy, iniconfig, packaging) in 260 full-split tasks.
            d = re.match(r'^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?\s*@\s*\S', spec)
            if d and norm(d.group(1)) not in SKIP_PINS and norm(d.group(1)) != repo_short:
                unpinned.append(d.group(1))
            dropped.append(spec)
            continue
        name, ver = m.group(1), m.group(3)
        if norm(name) in SKIP_PINS or norm(name) == repo_short:
            dropped.append(spec)
            continue
        pins.append((name, ver))
    for name in unpinned:
        if not any(norm(n) == norm(name) for n, _ in pins):
            pins.append((name, ''))
    for must in ALWAYS:
        if not any(norm(n) == must for n, _ in pins):
            pins.append((must, ''))
    # runtime deps the repository declares but the freeze lacks (the editable install runs with --no-deps)
    declared = declared_dependencies(task, a) if a.declared_deps else []
    for name in declared:
        if norm(name) != repo_short and not any(norm(n) == norm(name) for n, _ in pins):
            pins.append((name, ''))
    wdir.mkdir(parents=True, exist_ok=True)
    plats = a.platforms
    exact = [f'{n}=={v}' if v else n + UNPINNED_SPEC.get(norm(n), '') for n, v in pins]
    relaxed, missing = [], []
    r = pip_download(a.pip, exact, wdir, a.python_version, plats, a.timeout)
    if r.returncode:
        # one-shot failed: resolve pin by pin
        for n, v in pins:
            spec = f'{n}=={v}' if v else n
            if v and pip_download(a.pip, [spec], wdir, a.python_version, plats, a.timeout).returncode == 0:
                continue
            if pip_download(a.pip, [n + UNPINNED_SPEC.get(norm(n), '')], wdir, a.python_version, plats, a.timeout).returncode == 0:
                relaxed.append(spec)
            else:
                missing.append(spec)
    # pydantic and pydantic-core must match exactly: after any relaxation, re-download the core version that the
    # pydantic wheel present in the dir declares (Requires-Dist: pydantic-core==X)
    pair = {'pydantic', 'pydantic_core'}
    if any(norm(r.split('==')[0]) in pair for r in relaxed):
        import zipfile
        pyd = next(iter(wdir.glob('pydantic-*.whl')), None)
        want = None
        if pyd is not None:
            with zipfile.ZipFile(pyd) as zf:
                meta = next((n for n in zf.namelist() if n.endswith('.dist-info/METADATA')), None)
                if meta:
                    for line in zf.read(meta).decode('utf-8', 'replace').splitlines():
                        m = re.match(r'^Requires-Dist:\s*pydantic[-_]core\s*==\s*([0-9][^\s;]*)', line)
                        if m:
                            want = m.group(1)
                            break
        if want:
            for old in wdir.glob('pydantic_core-*.whl'):
                old.unlink()
            r2 = pip_download(a.pip, [f'pydantic-core=={want}'], wdir, a.python_version, plats, a.timeout)
            if r2.returncode:
                # no wheel for that core: let pip's resolver pick a pydantic whose core has a wheel (deps on)
                for old in list(wdir.glob('pydantic-*.whl')) + list(wdir.glob('pydantic_core-*.whl')):
                    old.unlink()
                cmd = [a.pip, 'download', '-q', '--only-binary=:all:', '--python-version', a.python_version,
                       '-d', str(wdir), '--disable-pip-version-check']
                for pl in plats:
                    cmd += ['--platform', pl]
                run(cmd + ['pydantic'], timeout=a.timeout)
                relaxed.append('pydantic (pair, resolver)')
            else:
                relaxed.append(f'pydantic-core (paired to {want})')
    closure = close_requirements(wdir, a, skip=repo_short) if a.close_deps else []
    wheels = sorted(p.name for p in wdir.glob('*.whl'))
    return {'closure_added': closure, 'wheels': len(wheels), 'relaxed': relaxed, 'missing': missing, 'dropped': dropped, 'unpinned': unpinned,
            'declared_added': declared}


def convert_one(task: dict, a, out: Path) -> dict:
    t0 = time.time()
    iid = task['instance_id']
    rec: dict = {'instance_id': iid, 'repo': task['repo']}
    try:
        snap = out / 'snapshots' / f'{iid}.tgz'
        if not snap.exists():
            make_snapshot(task, out / 'git-cache', snap, a.timeout)
        rec['snapshot_bytes'] = snap.stat().st_size
        rec.update(make_wheels(task, out / 'wheels' / iid, a))
        rec['status'] = 'ok' if not rec['missing'] else 'ok_missing_wheels'
    except Exception as e:  # noqa: BLE001
        rec['status'] = 'err'
        rec['error'] = repr(e)[:600]
    rec['seconds'] = round(time.time() - t0, 1)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--candidates', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--concurrency', type=int, default=4)
    ap.add_argument('--python-version', default='3.13', help='sandbox interpreter (swebench-sandbox image: 3.13)')
    ap.add_argument('--platform', dest='platforms', action='append', default=None, help='pip --platform tags (repeatable)')
    ap.add_argument('--pip', default=None, help='pip executable (default: this interpreter\'s pip)')
    ap.add_argument('--timeout', type=int, default=600, help='seconds per git/pip call')
    ap.add_argument('--no-declared-deps', dest='declared_deps', action='store_false',
                    help='do not add the repository\'s declared runtime dependencies to the wheels dir')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--only', action='append', default=[], help='instance_id (repeatable)')
    ap.add_argument('--no-close-deps', dest='close_deps', action='store_false',
                    help='skip the Requires-Dist closure pass over the downloaded wheels')
    ap.add_argument('--only-file', default=None, help='file with one instance_id per line (adds to --only)')
    ap.add_argument('--redo', action='store_true',
                    help='re-convert the --only tasks even if converted before: wheels dir is rebuilt, the new status row wins')
    a = ap.parse_args()
    if a.only_file:
        a.only += [l.strip() for l in Path(a.only_file).read_text().splitlines() if l.strip()]
    a.platforms = a.platforms or default_platforms()
    a.pip = a.pip or (str(Path(sys.executable).with_name('pip')) if Path(sys.executable).with_name('pip').exists()
                      else None)
    if a.pip is None:
        a.pip = sys.executable  # fall back to `python -m pip`
    if a.pip == sys.executable:
        # wrap python -m pip as a tiny shim
        shim = Path(tempfile.gettempdir()) / 'factory_pip.sh'
        shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" -m pip "$@"\n')
        shim.chmod(0o755)
        a.pip = str(shim)

    out = Path(a.out_dir)
    for sub in ('snapshots', 'wheels', 'git-cache', 'tmp'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    all_tasks = [json.loads(l) for l in Path(a.candidates).read_text().splitlines() if l.strip()]
    tasks = [t for t in all_tasks if t['instance_id'] in set(a.only)] if a.only else all_tasks
    status_path = out / 'convert_status.jsonl'
    done = {}
    if status_path.exists():
        for l in status_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r.get('status', '').startswith('ok'):
                    done[r['instance_id']] = r
    todo = [t for t in tasks if t['instance_id'] not in done or (a.redo and a.only)]
    if a.redo and a.only:
        for t in todo:
            shutil.rmtree(out / 'wheels' / t['instance_id'], ignore_errors=True)
    if a.limit:
        todo = todo[:a.limit]
    print(f'{len(tasks)} candidates, {len(done)} already converted, {len(todo)} to do; '
          f'python {a.python_version} platforms {a.platforms[0]}…; pip {a.pip}', flush=True)

    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool, status_path.open('a') as sf:
        futs = {pool.submit(convert_one, t, a, out): t for t in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            with lock:
                sf.write(json.dumps(rec) + '\n')
                sf.flush()
            extra = f" relaxed={len(rec.get('relaxed', []))} missing={rec.get('missing', [])[:3]}" if rec['status'] != 'err' else f" {rec.get('error', '')[:100]}"
            print(f"[{i}/{len(todo)}] {rec['instance_id']:<40} {rec['status']:<17} {rec.get('wheels', 0):>3} whl {rec['seconds']:>6}s{extra}", flush=True)
            if rec['status'].startswith('ok'):
                done[rec['instance_id']] = rec

    tmp_tasks = out / 'tasks.jsonl.tmp'
    with tmp_tasks.open('w') as f:
        for t in all_tasks:  # every converted candidate, not only this run's subset
            if t['instance_id'] in done:
                f.write(json.dumps({k: t[k] for k in HARNESS_FIELDS}, ensure_ascii=False) + '\n')
    tmp_tasks.replace(out / 'tasks.jsonl')
    n_ok = sum(1 for r in done.values() if r['status'] == 'ok')
    n_miss = sum(1 for r in done.values() if r['status'] == 'ok_missing_wheels')
    print(f'tasks.jsonl: {len(done)} tasks ({n_ok} complete envs, {n_miss} with missing wheels); '
          f'{len(all_tasks) - len(done)} not converted -> {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
