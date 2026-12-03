#!/usr/bin/env python
"""Select candidate tasks for the LoRA task factory and write them in harness format plus an `env` block.

Sources:
  rebench     nebius/SWE-rebench `filtered` split (CC BY 4.0): real PRs with FAIL_TO_PASS/PASS_TO_PASS and a pinned
              `requirements` freeze per task.  Downloaded with huggingface_hub (cached under --hf-cache).
  validation  the 165 CPU-verified tasks of dmitriigluzdov/gemma-4-task-soundness-and-local-results
              (data/task-soundness/validation_tasks.jsonl + validation_env_recipes.json).

Filters (rebench): created_at year >= --since, gold patch <= --max-lines changed lines and <= --max-files files,
problem statement >= --min-statement chars, non-empty test_patch and FAIL_TO_PASS, no apt-level pre_install,
permissive licence, repo not in --exclude-repos, dedupe by (repo, files touched), at most --max-per-repo per repo,
then a seeded random sample of --n.  Output rows carry the harness's fields plus `env` = {python, pins, install}.

Usage (Spark):
  .venv/bin/python factory/select_candidates.py --source validation --out data/factory/val/candidates.jsonl
  .venv/bin/python factory/select_candidates.py --source rebench --n 800 --out data/factory/iter1/candidates.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

PERMISSIVE = {
    'MIT License', 'Apache License 2.0', 'BSD 3-Clause "New" or "Revised" License', 'BSD 2-Clause "Simplified" License',
    'BSD License', 'New BSD License', 'ISC License', 'The Unlicense', 'Mozilla Public License 2.0',
    'Python Software Foundation License', 'zlib License',
}
PUBLIC_REPOS = {'fastapi/fastapi', 'Textualize/rich', 'psf/requests', 'encode/httpx'}
HARNESS_FIELDS = ('instance_id', 'repo', 'base_commit', 'problem_statement', 'patch', 'test_patch', 'hints_text',
                  'created_at', 'FAIL_TO_PASS', 'PASS_TO_PASS')


def patch_stats(patch: str) -> tuple[int, list[str]]:
    files = re.findall(r'^diff --git a/(\S+) b/', patch, re.M)
    changed = sum(1 for l in patch.splitlines() if (l.startswith('+') or l.startswith('-'))
                  and not l.startswith('+++') and not l.startswith('---'))
    return changed, files


def as_list(v) -> list[str]:
    if v is None:
        return []
    if hasattr(v, 'tolist'):
        v = v.tolist()
    if isinstance(v, float):  # NaN from pandas
        return []
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            return [v]
    return [str(x) for x in list(v)]


def txt(v) -> str:
    return v if isinstance(v, str) else ''  # the full split has NaN in some text columns


def load_rebench(a) -> list[dict]:
    import pandas as pd
    from huggingface_hub import hf_hub_download
    if a.parquet:
        df = pd.read_parquet(a.parquet)
    elif a.split == 'test':  # the full collection (21,336 rows); `filtered` (6,542) is a subset of it
        df = pd.concat([pd.read_parquet(hf_hub_download('nebius/SWE-rebench', f'data/test-0000{i}-of-00002.parquet',
                                                        repo_type='dataset', cache_dir=a.hf_cache)) for i in (0, 1)])
    else:
        df = pd.read_parquet(hf_hub_download('nebius/SWE-rebench', 'data/filtered-00000-of-00001.parquet',
                                             repo_type='dataset', cache_dir=a.hf_cache))
    rows = []
    for r in df.itertuples(index=False):
        ic = r.install_config if isinstance(r.install_config, dict) else {}
        if not txt(r.patch) or not txt(r.repo):
            continue
        pre = as_list(ic.get('pre_install'))
        pins = [l.strip() for l in txt(r.requirements).splitlines() if l.strip() and not l.startswith('#')]
        rows.append({
            'instance_id': r.instance_id, 'repo': r.repo, 'base_commit': r.base_commit,
            'problem_statement': txt(r.problem_statement), 'patch': txt(r.patch), 'test_patch': txt(r.test_patch),
            'hints_text': txt(r.hints_text), 'created_at': str(r.created_at),
            'FAIL_TO_PASS': as_list(r.FAIL_TO_PASS), 'PASS_TO_PASS': as_list(r.PASS_TO_PASS),
            'license': r.license_name, 'source': 'swe-rebench',
            'env': {'python': str(ic.get('python') or ''), 'pins': pins, 'install': ic.get('install') or '',
                    'pre_install': pre, 'pip_packages': as_list(ic.get('pip_packages'))},
        })
    return rows


def load_validation(a) -> list[dict]:
    base = Path(a.validation_dir)
    recipes = json.loads((base / 'validation_env_recipes.json').read_text())
    envs, task_env = recipes['environments'], recipes['task_environments']
    rows = []
    for line in (base / 'validation_tasks.jsonl').read_text().splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        env = envs[task_env[t['instance_id']]]
        pins = [f'{k}=={v}' for k, v in env['pins'].items()]
        t['FAIL_TO_PASS'] = as_list(t.get('FAIL_TO_PASS'))
        t['PASS_TO_PASS'] = as_list(t.get('PASS_TO_PASS'))
        t['license'] = 'validation-set (checked by its author)'
        t['source'] = 'task-soundness-validation'
        t['env'] = {'python': recipes.get('python', ''), 'pins': pins,
                    'install': env.get('additional_install_command') or '', 'pre_install': [], 'pip_packages': []}
        rows.append(t)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', choices=['rebench', 'validation'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--parquet', default=None, help='local SWE-rebench parquet (default: download)')
    ap.add_argument('--split', choices=['filtered', 'test'], default='filtered', help='SWE-rebench split')
    ap.add_argument('--exclude-ids', default=None, help='file(s) of instance ids or candidates.jsonl to leave out, comma-separated')
    ap.add_argument('--hf-cache', default='tmp/hf')
    ap.add_argument('--validation-dir', default='data/task-soundness')
    ap.add_argument('--since', type=int, default=2023)
    ap.add_argument('--max-lines', type=int, default=60)
    ap.add_argument('--max-files', type=int, default=3)
    ap.add_argument('--min-statement', type=int, default=100)
    ap.add_argument('--max-per-repo', type=int, default=60)
    ap.add_argument('--n', type=int, default=0, help='sample size after filters (0 = keep all)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--exclude-repos', default=','.join(sorted(PUBLIC_REPOS)))
    ap.add_argument('--no-filters', action='store_true', help='keep every row of the source (validation default)')
    a = ap.parse_args()

    rows = load_rebench(a) if a.source == 'rebench' else load_validation(a)
    if a.exclude_ids:
        skip = set()
        for f in a.exclude_ids.split(','):
            for l in Path(f).read_text().splitlines():
                l = l.strip()
                if l:
                    skip.add(json.loads(l)['instance_id'] if l.startswith('{') else l)
        before = len(rows)
        rows = [t for t in rows if t['instance_id'] not in skip]
        print(f'excluded {before - len(rows)} already-drawn ids')
    excluded = {r.strip() for r in a.exclude_repos.split(',') if r.strip()}
    apply_filters = not (a.no_filters or a.source == 'validation')
    drops: Counter = Counter()
    kept: list[dict] = []
    seen_keys: set = set()
    for t in rows:
        lines, files = patch_stats(t['patch'])
        t['_lines'], t['_files'] = lines, len(files)
        reason = None
        if t['repo'] in excluded:
            reason = 'public_repo'
        elif apply_filters:
            year = int(str(t['created_at'])[:4] or 0)
            if year < a.since:
                reason = 'too_old'
            elif not t['test_patch'].strip() or not t['FAIL_TO_PASS']:
                reason = 'no_tests'
            elif lines > a.max_lines:
                reason = 'patch_lines'
            elif len(files) > a.max_files or len(files) == 0:
                reason = 'patch_files'
            elif len(t['problem_statement']) < a.min_statement:
                reason = 'short_statement'
            elif t['env']['pre_install']:
                reason = 'apt_pre_install'
            elif t.get('license') not in PERMISSIVE:
                reason = 'licence'
            elif not t['env']['pins']:
                reason = 'no_pins'
            else:
                key = (t['repo'], tuple(sorted(files)))
                if key in seen_keys:
                    reason = 'duplicate_files'
                seen_keys.add(key)
        if reason:
            drops[reason] += 1
        else:
            kept.append(t)

    if apply_filters:
        rng = random.Random(a.seed)
        by_repo: dict[str, list[dict]] = defaultdict(list)
        for t in kept:
            by_repo[t['repo']].append(t)
        capped: list[dict] = []
        for repo, ts in by_repo.items():
            rng.shuffle(ts)
            drops['per_repo_cap'] += max(0, len(ts) - a.max_per_repo)
            capped.extend(ts[:a.max_per_repo])
        kept = capped
        if a.n and len(kept) > a.n:
            rng.shuffle(kept)
            drops['sampled_out'] += len(kept) - a.n
            kept = kept[:a.n]
    kept.sort(key=lambda t: (t['repo'], t['instance_id']))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w') as f:
        for t in kept:
            row = {k: t[k] for k in HARNESS_FIELDS}
            row['env'] = t['env']
            row['source'] = t['source']
            row['license'] = t.get('license', '')
            row['gold_lines'] = t['_lines']
            row['gold_files'] = t['_files']
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    repos = Counter(t['repo'] for t in kept)
    print(f'source={a.source} loaded={len(rows)} kept={len(kept)} repos={len(repos)} -> {out}')
    print('drops:', dict(drops.most_common()))
    print('top repos:', repos.most_common(10))
    if kept:
        years = Counter(str(t['created_at'])[:4] for t in kept)
        print('years:', dict(sorted(years.items())))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
