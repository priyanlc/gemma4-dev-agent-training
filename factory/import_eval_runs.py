#!/usr/bin/env python
"""Turn harness eval runs (eval_local.py / eval.py output: <run>/task_results.jsonl, traces/, patches/) into the
rollout.py layout that build_sft.py reads: <out>/results.jsonl + <out>/s<seed>/<task>/{traces/trace_<task>.json,patch.diff}.

Each source run gets its own pseudo-seed (1000 + index over the sorted run names, recorded as source_run), so
sessions of one task from different runs never collide. Passing and failing sessions are both imported (failing
ones feed preference pairs). Only tasks in --ids are taken; use it to keep evaluation tasks (disc40) out.

Usage: import_eval_runs.py --results ~/gemma4/results --ids data/public-split/train17.txt --out results/iter2/public-train
"""
import argparse, fnmatch, json, shutil
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--results', required=True, help='dir holding run dirs with task_results.jsonl')
ap.add_argument('--ids', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--include', action='append', default=None, help='run-name glob (repeatable; default: all runs)')
ap.add_argument('--exclude', action='append', default=[], help='run-name glob to skip (repeatable)')
a = ap.parse_args()
a.include = a.include or ['*']
ids = {l.strip() for l in open(a.ids) if l.strip()}
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
runs = sorted(p.parent for p in Path(a.results).glob('*/task_results.jsonl'))
runs = [r for r in runs if any(fnmatch.fnmatch(r.name, g) for g in a.include) and not any(fnmatch.fnmatch(r.name, g) for g in a.exclude)]
rows, n_pass = [], 0
for i, run in enumerate(runs):
    seed = 1000 + i
    for l in (run / 'task_results.jsonl').read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l); iid = r['instance_id']
        tr = run / 'traces' / f'trace_{iid}.json'
        if iid not in ids or r.get('resolved') is None or not tr.exists():
            continue
        d = out / f's{seed}' / iid
        (d / 'traces').mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tr, d / 'traces' / tr.name)
        pp = run / 'patches' / f'{iid}.patch'
        if pp.exists():
            shutil.copyfile(pp, d / 'patch.diff')
        rows.append({'instance_id': iid, 'seed': seed, 'resolved': bool(r['resolved']), 'tool_calls': r.get('tool_calls'),
                     'seconds': r.get('duration_seconds'), 'error': r.get('error'), 'source_run': run.name,
                     'trace': str(d / 'traces' / tr.name)})
        n_pass += bool(r['resolved'])
(out / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
print(f'{len(runs)} runs, {len(rows)} sessions ({n_pass} passing) on {len({r["instance_id"] for r in rows})} tasks -> {out}')
