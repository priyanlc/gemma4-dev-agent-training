#!/usr/bin/env python
"""GRPO pilot copy of factory/rollout.py (backups/runpod-2026-11-17/cpu/factory): identical except that every model
call also asks vLLM for the log-probability of each sampled token (`logprobs=True`, sampled tokens only, never
prompt_logprobs) and logs them as `logprobs` next to `token_ids`, for the trainer's importance-sampling correction.

Rollouts for the LoRA plan (step 6): run a bundle on factory tasks, k seeds each, grade every session with the
harness, keep the ATIF traces.  One child process per (task, seed) with its own TMPDIR and the task's wheels dir;
the parent runs --concurrency children at a time and appends one JSON line per session to <out>/results.jsonl.

  rollout.py --root data/factory/val --ids data/factory/val/sound_ids.txt --bundle bundles/t2.33 \
             --out results/iter1/roll-val --seeds 1 2 --temperature 0.7 --concurrency 4 [--sandbox subprocess]

Sampling: the bundle is copied to <out>/bundle with configs/sampling.yaml rewritten (temperature, top_p, seed per
run) so the served policy is the deployed bundle with exploration sampling.  The model endpoint comes from
OPENAI_BASE_URL / OPENAI_API_KEY (swegemma's own resolution order), default http://localhost:8000/v1.
Budgets default to the bundle's eval_config.yaml (28 calls, 80 turns, 240 s) with --max-time-minutes 20.
"""
from __future__ import annotations

import re
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def prepare_bundle(src: Path, dst: Path, temperature: float | None, top_p: float | None) -> None:
    import yaml
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('README.md', '.git'))
    sp = dst / 'configs' / 'sampling.yaml'
    cfg = yaml.safe_load(sp.read_text()) if sp.exists() else {}
    if temperature is not None:
        cfg['temperature'] = temperature
    if top_p is not None:
        cfg['top_p'] = top_p
    sp.parent.mkdir(exist_ok=True)
    sp.write_text(yaml.safe_dump(cfg, sort_keys=False))
    ag = dst / 'agent.yaml'
    if 'generate_content_config' not in ag.read_text():
        ag.write_text(ag.read_text().rstrip('\n') + '\ngenerate_content_config: !include configs/sampling.yaml\n')


def prepare_seed_bundles(out: Path, seeds) -> None:
    """One bundle copy per seed with `seed` added to sampling.yaml, written once by the parent and checked.
    (Children used to copy lazily and raced: concurrent copytree/read/write left sampling.yaml as just `seed: N`.)"""
    import yaml
    base = yaml.safe_load((out / 'bundle' / 'configs' / 'sampling.yaml').read_text()) or {}
    for sd in seeds:
        bseed = out / f'bundle-s{sd}'
        cfg = dict(base, seed=int(sd))
        marker = out / f'.bundle-s{sd}.ready'  # outside the bundle: the validator rejects unknown files
        if marker.exists():
            have = yaml.safe_load((bseed / 'configs' / 'sampling.yaml').read_text()) or {}
            if have == cfg:
                continue
        if bseed.exists():
            shutil.rmtree(bseed)
        shutil.copytree(out / 'bundle', bseed)
        (bseed / 'configs' / 'sampling.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
        check = yaml.safe_load((bseed / 'configs' / 'sampling.yaml').read_text())
        assert check == cfg, (bseed, check)
        marker.write_text('ok\n')


def log_llm_calls(path: Path) -> None:
    """Record every model call of this child (request messages, sampling args, reply, usage) to `path` as gzip JSON
    lines. The ATIF trace leaves out ADK's compaction summary calls and shows the history before compaction, so the
    later turns of a long episode cannot be rebuilt from it; this log holds what the model was actually sent.
    Tool schemas are written in full on first use and by hash after that."""
    import gzip
    import hashlib
    from google.adk.models import lite_llm

    def plain(o):
        return o.model_dump() if hasattr(o, 'model_dump') else str(o)
    orig = lite_llm.LiteLLMClient.acompletion
    seen_tools = set()
    path.parent.mkdir(parents=True, exist_ok=True)

    async def acompletion(self, model, messages, tools, **kwargs):
        t0 = time.time()
        # vLLM returns the exact prompt and generated token ids; training rows are built from these, not re-rendered
        kwargs = dict(kwargs, extra_body=dict(kwargs.get('extra_body') or {}, return_token_ids=True))
        if tools:  # agent turns only; compaction summary calls (no tools) are never trained on
            kwargs['logprobs'] = True
        resp = await orig(self, model, messages, tools, **kwargs)
        tj = json.dumps(tools, sort_keys=True, default=plain) if tools else None
        th = hashlib.sha1(tj.encode()).hexdigest()[:12] if tj else None
        rec = {'t': round(t0, 3), 'seconds': round(time.time() - t0, 2), 'model': model, 'messages': messages,
               'tools_sha': th, 'tools': json.loads(tj) if tj and th not in seen_tools else None,
               'kwargs': {k: v for k, v in kwargs.items() if k not in ('api_key', 'headers', 'extra_headers')}}
        if th:
            seen_tools.add(th)
        if kwargs.get('stream'):
            rec['reply'] = None  # streamed replies are not captured; the trace has them
        else:
            ch = (resp.choices or [None])[0]
            rec['reply'] = plain(ch.message) if ch is not None else None
            rec['finish_reason'] = getattr(ch, 'finish_reason', None)
            rec['usage'] = plain(resp.usage) if getattr(resp, 'usage', None) else None
            psf = (getattr(ch, 'provider_specific_fields', None) or {}) if ch is not None else {}
            rec['prompt_token_ids'] = getattr(resp, 'prompt_token_ids', None)
            rec['token_ids'] = psf.get('token_ids')
            rec['stop_reason'] = psf.get('stop_reason')
            lp = getattr(ch, 'logprobs', None) if ch is not None else None
            content = (lp.get('content') if isinstance(lp, dict) else getattr(lp, 'content', None)) if lp is not None else None
            rec['logprobs'] = [(c.get('logprob') if isinstance(c, dict) else c.logprob) for c in content] if content else None
        with gzip.open(path, 'at') as f:
            f.write(json.dumps(rec, default=plain) + '\n')
        return resp
    lite_llm.LiteLLMClient.acompletion = acompletion


def run_one(a) -> dict:
    """Child: one task, one seed."""
    import asyncio
    import tempfile
    import yaml
    tempfile.tempdir = os.environ.get('TMPDIR') or tempfile.tempdir
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.cli import _build_cli_model_registry, _suppress_warnings
    from swegemma.config import EvalConfig
    from swegemma.evaluate import Evaluator
    from swegemma.harness import agent_runner as _agent_runner
    from swegemma.harness import verification as _verification
    from swegemma.models import load_tasks

    _suppress_warnings()
    # Keep the grader's per-test report (25 Nov, external audit of the test-progress parser): verify_task writes
    # pytest's --junitxml inside the sandbox and reads it back only for a run that exits 0, so read it for every run.
    junit = {}
    _exec = _verification.sandbox_exec

    async def exec_keep_junit(docker, eval_id, cmd, *args, **kw):
        res = await _exec(docker, eval_id, cmd, *args, **kw)
        m = re.search(r'--junitxml=(\S+)', cmd) if isinstance(cmd, str) else None
        if m:
            try:
                junit['xml'] = (await _exec(docker, eval_id, f'cat {m.group(1)} 2>/dev/null || true')).stdout or ''
            except Exception as e:  # noqa: BLE001  never let the extra read change the verdict
                junit['error'] = repr(e)[:200]
        return res
    _verification.sandbox_exec = exec_keep_junit
    root = Path(a.root).resolve()
    out = Path(a.out).resolve()
    bundle = out / 'bundle'
    # per-run seed: rewrite sampling.yaml in a per-seed copy of the bundle
    bseed = out / f'bundle-s{a.seed}'  # prepared by the parent before any child starts (see prepare_seed_bundles)
    if not (out / f'.bundle-s{a.seed}.ready').exists():
        raise RuntimeError(f'{bseed} not prepared by the parent')
    task = next(t for t in load_tasks(root / 'tasks.jsonl') if t.instance_id == a.one)
    budget = yaml.safe_load((bseed / 'eval_config.yaml').read_text()).get('evaluation', {}) if (bseed / 'eval_config.yaml').exists() else {}
    wheels = root / 'wheels' / task.instance_id
    results_dir = out / f's{a.seed}' / task.instance_id
    cfg = EvalConfig(
        tasks_path=root / 'tasks.jsonl', snapshots_dir=root / 'snapshots', results_dir=results_dir,
        submission_dir=bseed, models=_build_cli_model_registry(submission_dir=str(bseed)),
        image=a.image, sandbox=a.sandbox, wheels_dir=wheels if wheels.is_dir() else None,
        timeout_seconds=int(budget.get('timeout_seconds', 240)), verification_timeout_seconds=300,
        max_tool_calls=int(budget.get('max_tool_calls', 28)), max_turns=int(budget.get('max_turns', 80)),
        max_time_minutes=float(a.max_time_minutes), concurrency=1, display_mode='quiet',
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5),
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        graph_dir=str(root / 'graphs'), embeddings_dir=str(root / 'embeddings'))
    log_llm_calls(results_dir / 'llm_calls.jsonl.gz')
    evaluator = Evaluator(cfg)
    if a.sandbox == 'subprocess':
        from soundness_check import make_subprocess_manager
        mgr = make_subprocess_manager(a, Path(a.tmp_dir or root / 'tmp').resolve() / f'{task.instance_id}-s{a.seed}',
                                      _verification, _agent_runner)
        evaluator.sandbox = evaluator.docker = mgr
    t0 = time.time()
    r = asyncio.run(evaluator.evaluate_task(task=task))
    trace = results_dir / 'traces' / f'trace_{task.instance_id}.json'
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / 'patch.diff').write_text(r.agent_patch or '')
    (results_dir / 'test_output.txt').write_text((r.test_output or '')[-20000:])
    if junit.get('xml', '').strip():
        (results_dir / 'junit.xml').write_text(junit['xml'][-2_000_000:] if len(junit['xml']) > 2_000_000 else junit['xml'])
    return {'instance_id': task.instance_id, 'seed': a.seed, 'resolved': bool(r.resolved), 'tool_calls': r.tool_calls,
            'seconds': round(time.time() - t0, 1), 'patch_chars': len(r.agent_patch or ''),
            'error': (r.error or '')[:200], 'trace': str(trace) if trace.exists() else None}


def run_child(iid: str, seed: int, a, root: Path) -> dict:
    tmp = Path(a.tmp_dir or root / 'tmp').resolve() / f'{iid}-s{seed}'
    try:
        tmp.mkdir(parents=True, exist_ok=True)
    except OSError as e:  # e.g. ENOSPC: record it, never crash the driver
        time.sleep(30)
        return {'instance_id': iid, 'seed': seed, 'resolved': None, 'error': f'driver: {e!r}'[:300], 'wall': 0}
    env = dict(os.environ, TMPDIR=str(tmp))
    cmd = [sys.executable, __file__, '--one', iid, '--seed', str(seed), '--root', str(root), '--out', a.out,
           '--bundle', a.bundle, '--image', a.image, '--sandbox', a.sandbox, '--max-time-minutes', str(a.max_time_minutes),
           '--timeout', str(a.timeout)] + (['--tmp-dir', a.tmp_dir] if a.tmp_dir else [])
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=a.max_time_minutes * 60 + 1200)
        line = [l for l in p.stdout.splitlines() if l.startswith('{')]
        rec = json.loads(line[-1]) if line else {'instance_id': iid, 'seed': seed, 'resolved': None,
                                                 'error': 'child: ' + (p.stderr or p.stdout)[-600:], 'exit': p.returncode}
    except subprocess.TimeoutExpired:
        rec = {'instance_id': iid, 'seed': seed, 'resolved': None, 'error': 'child timeout'}
    rec['wall'] = round(time.time() - t0, 1)
    if not a.keep_tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True, help='factory dir: tasks.jsonl, snapshots/, wheels/')
    ap.add_argument('--ids', default=None, help='task ids file (default: all tasks in root/tasks.jsonl)')
    ap.add_argument('--bundle', required=True)
    ap.add_argument('--out', required=True, help='results dir: bundle copy, s<seed>/<task>/, results.jsonl')
    ap.add_argument('--seeds', type=int, nargs='+', default=[1])
    ap.add_argument('--temperature', type=float, default=None)
    ap.add_argument('--top-p', type=float, default=None)
    ap.add_argument('--max-time-minutes', type=float, default=20)
    ap.add_argument('--concurrency', type=int, default=4)
    ap.add_argument('--image', default=os.environ.get('SANDBOX_IMAGE', 'swebench-sandbox:latest'))
    ap.add_argument('--sandbox', choices=['docker', 'subprocess'], default='docker')
    ap.add_argument('--tmp-dir', default=None)
    ap.add_argument('--timeout', type=int, default=300, help=argparse.SUPPRESS)
    ap.add_argument('--keep-tmp', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--one', default=None, help=argparse.SUPPRESS)
    ap.add_argument('--seed', type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        print(json.dumps(run_one(a)))
        return 0

    root = Path(a.root).resolve()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'bundle' / 'agent.yaml').exists():
        prepare_bundle(Path(a.bundle), out / 'bundle', a.temperature, a.top_p)
    prepare_seed_bundles(out, a.seeds)
    ids = [l.strip() for l in open(a.ids) if l.strip()] if a.ids else \
          [json.loads(l)['instance_id'] for l in (root / 'tasks.jsonl').read_text().splitlines() if l.strip()]
    res_path = out / 'results.jsonl'
    done = set()
    if res_path.exists():
        for l in res_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r.get('resolved') is not None:
                    done.add((r['instance_id'], r['seed']))
    jobs = [(i, s) for s in a.seeds for i in ids if (i, s) not in done]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f'{len(ids)} tasks x {len(a.seeds)} seeds, {len(done)} done, {len(jobs)} to run at concurrency {a.concurrency}; '
          f'bundle {a.bundle} T={a.temperature} sandbox={a.sandbox} image={a.image} cap={a.max_time_minutes}min', flush=True)
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool, res_path.open('a') as f:
        futs = {pool.submit(run_child, i, s, a, root): (i, s) for i, s in jobs}
        n_res = 0
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                i, s_ = futs[fut]
                rec = {'instance_id': i, 'seed': s_, 'resolved': None, 'error': f'driver: {e!r}'[:300], 'wall': 0}
            f.write(json.dumps(rec) + '\n')
            f.flush()
            n_res += bool(rec.get('resolved'))
            print(f"[{k}/{len(jobs)}] s{rec['seed']} {rec['instance_id']:<40} resolved={rec.get('resolved')} calls={rec.get('tool_calls')} "
                  f"{rec.get('seconds')}s {(rec.get('error') or '')[:80]}   (pass so far {n_res}/{k}, {(time.time() - t_start) / 60:.0f} min)", flush=True)
    rows = [json.loads(l) for l in res_path.read_text().splitlines() if l.strip()]
    ok = [r for r in rows if r.get('resolved') is not None]
    by_task = Counter(r['instance_id'] for r in ok if r['resolved'])
    print(f"\nROLLOUTS {len(ok)} sessions, {sum(r['resolved'] for r in ok)} passing ({100 * sum(r['resolved'] for r in ok) / max(1, len(ok)):.0f}%), "
          f"{len(by_task)} tasks with >=1 pass, {sum(1 for r in rows if r.get('resolved') is None)} errors -> {res_path}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
