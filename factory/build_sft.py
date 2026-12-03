#!/usr/bin/env python
"""Data builder (LoRA plan step 8): rollout traces -> SFT step rows and preference pairs.

Reads one or more rollout dirs (rollout.py output: results.jsonl + s<seed>/<task>/traces/trace_<task>.json), rebuilds
each episode as chat messages exactly as the harness sends them (system = bundle prompt, user = task prompt,
assistant = reasoning_content + content + tool_calls, tool = observation), renders prompts/completions with the
model's own chat template (jinja2, enable_thinking=True, the ADK tool schemas), filters as the plan says, and writes:

  <out>/sft.jsonl    one row per assistant turn of a kept passing episode: {prompt, completion, task, seed, turn, ...}
  <out>/pairs.jsonl  preference pairs from tasks with a pass and a fail that share a prefix: {prompt, chosen, rejected}
  <out>/report.json  counts of what was kept and dropped, and why, overall, per source (--runs dir) and per repo

Filters (dropped episodes, with reasons in the report): not resolved; nudge (a user message after the task prompt);
edit/write to a test or config file; write_file whose path is not in the final diff (or any write_file when no diff
was saved); the same tool call repeated more than --max-repeats times; more than --max-calls tool calls; steps after
a context compaction (detected as a >30 % drop in prompt tokens) are cut off, the prefix is kept.
With --regress (regress_check.py output), a passing episode whose patch breaks tests outside the graded files
(passing with the gold patch, failing with the agent's) is dropped (regression); --require-regress-check also drops
episodes that have no ok check (regress_unchecked), e.g. when the gold arm did not finish.
Episodes that never call submit_patch are dropped (no_submit) unless --allow-no-submit: the harness also scores an
unsubmitted diff, so such a pass can come from a session that ran out of budget mid-work.
Per task at most --per-task passing episodes (default 2, as SWE-Gym found best), the shortest by completion tokens
first; the report counts the passes this cap leaves out (capped_out).
Malformed tool calls: a turn whose call the harness rejected (mandatory argument missing, bad argument value,
edit_file old_string not found, read_file path not found) is kept as context with "train": false, so the model is not
taught to emit it but still sees the recovery (as Nebius masks format-error turns). --mask-errors picks the classes.
Cut-off thoughts: a turn whose reasoning reached --thinking-budget (within --cutoff-margin tokens, counted with the
model's tokenizer.json) was stopped by vLLM mid-thought. Its row is kept so the episode stays whole, with
"train": false; train_lora.py keeps it as context and puts no loss on it. Preference pairs never use such a turn.

Usage: build_sft.py --runs results/iter1/roll-val results/iter1/roll-rebench --bundle bundles/t2.33 \
                    --template models/gemma-4-31b-it-qat-w4a16-ct/chat_template.jinja --out data/iter1/sft
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEST_PATH = re.compile(r'(^|/)(tests?|testing)(/|$)|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$|(^|/)pytest\.ini$'
                       r'|(^|/)pyproject\.toml$|(^|/)setup\.cfg$|(^|/)tox\.ini$|(^|/)setup\.py$')


def load_template(path: Path):
    import jinja2
    env = jinja2.Environment(loader=jinja2.BaseLoader(), trim_blocks=False, lstrip_blocks=False, keep_trailing_newline=True)

    def raise_exception(msg):
        raise ValueError(msg)
    env.globals['raise_exception'] = raise_exception
    tpl = env.from_string(path.read_text())

    def render(messages, tools, add_generation_prompt):
        return tpl.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                          enable_thinking=True, bos_token='<bos>')
    return render


def episode_from_trace(trace: dict) -> dict | None:
    """ATIF steps -> {system, user, turns:[{reasoning, content, calls:[{id,name,args}], observation, metrics}], final, nudges}"""
    steps = trace.get('steps') or []
    system = user = None
    turns, nudges = [], 0
    cur = None

    def close():
        nonlocal cur
        if cur is not None:
            turns.append(cur)
            cur = None
    for st in steps:
        src, et = st.get('source'), (st.get('extra') or {}).get('event_type')
        if src == 'system' and et == 'system_instruction':
            system = st.get('message') or ''
            continue
        if src == 'user':
            if user is None:
                user = st.get('message') or ''
            else:
                nudges += 1
                close()
                turns.append({'nudge': st.get('message') or ''})
            continue
        if src == 'system' and st.get('observation'):
            if cur is not None:
                cur['observation'] = st['observation'].get('content')
                close()
            continue
        if src != 'agent':
            continue
        if cur is None:
            cur = {'reasoning': [], 'content': [], 'calls': [], 'observation': None, 'metrics': st.get('metrics') or {}, 'final': False}
        else:
            m = st.get('metrics') or {}
            for k, v in m.items():
                if isinstance(v, (int, float)):
                    cur['metrics'][k] = cur['metrics'].get(k, 0) + v
        if et == 'thinking' and st.get('message'):
            cur['reasoning'].append(st['message'])
        elif et in ('text', 'final') and st.get('message'):
            cur['content'].append(st['message'])
            cur['final'] = cur['final'] or et == 'final'
        for tc in st.get('tool_calls') or []:
            cur['calls'].append({'id': tc.get('tool_call_id') or f"call_{len(cur['calls'])}", 'name': tc.get('function_name'),
                                 'args': tc.get('arguments') or {}})
        if st.get('observation') is not None and cur['calls']:
            cur['observation'] = (st['observation'] or {}).get('content')
            close()
        elif et == 'final':
            close()
    close()
    if system is None or user is None:
        return None
    return {'system': system, 'user': user, 'turns': turns, 'nudges': nudges}


def to_messages(ep: dict, upto: int | None = None, last_obs: bool = True) -> list[dict]:
    """Chat messages for the episode (all turns, or the first `upto` turns); last_obs=False leaves out the tool
    message of the last turn so a render ends with the model's own output."""
    msgs = [{'role': 'system', 'content': ep['system']}, {'role': 'user', 'content': ep['user']}]
    turns = ep['turns'] if upto is None else ep['turns'][:upto]
    for i, t in enumerate(turns):
        if 'nudge' in t:
            msgs.append({'role': 'user', 'content': t['nudge']})
            continue
        m = {'role': 'assistant'}
        if t['reasoning']:
            m['reasoning_content'] = '\n'.join(t['reasoning'])
        m['content'] = '\n'.join(t['content']) if t['content'] else ''
        if t['calls']:
            m['tool_calls'] = [{'id': c['id'], 'type': 'function', 'function': {'name': c['name'], 'arguments': c['args']}} for c in t['calls']]
        msgs.append(m)
        if t['calls'] and (last_obs or i < len(turns) - 1):
            obs = t['observation'] if t['observation'] is not None else ''
            msgs.append({'role': 'tool', 'tool_call_id': t['calls'][0]['id'], 'name': t['calls'][0]['name'], 'content': obs})
    return msgs


def completion_of(render, ep, k, tools) -> tuple[str, str] | None:
    """(prompt, completion) for assistant turn k: prompt = history + generation prompt; completion = the model's own
    output for that turn, ending at <tool_call|> for a tool turn (the trainer labels the <|tool_response> stop token after it) or at
    <turn|> for the final text turn."""
    prompt = render(to_messages(ep, upto=k), tools, True)
    full = render(to_messages(ep, upto=k + 1, last_obs=False), tools, False)
    if not full.startswith(prompt):
        return None
    completion = full[len(prompt):]
    if completion.endswith('<|tool_response>'):
        completion = completion[:-len('<|tool_response>')]
    return prompt, completion


MASK_CLASSES = {
    'missing_args': lambda j: 'mandatory input parameters are not present' in str(j.get('error') or ''),
    'bad_args': lambda j: j.get('error_type') in ('ValueError', 'TypeError'),
    'old_string_not_found': lambda j: j.get('error_type') == 'FileEditError' and 'old_string not found' in str(j.get('error_message') or ''),
    'path_not_found': lambda j: j.get('error_type') == 'FileReadError' and 'not found' in str(j.get('error_message') or ''),
}


def malformed(t: dict, classes: list[str]) -> str | None:
    """Mask class of a turn whose tool call the harness rejected, or None."""
    if not t.get('calls'):
        return None
    try:
        j = json.loads(t.get('observation') or '')
    except (TypeError, ValueError):
        return None
    if not isinstance(j, dict):
        return None
    for c in classes:
        if MASK_CLASSES[c](j):
            return c
    return None


def repo_of(task: str) -> str:
    """owner__name-123 -> owner/name (factory ids); fastapi_14459 -> kaggle/fastapi (public competition ids)."""
    if '__' in task:
        return task.rsplit('-', 1)[0].replace('__', '/', 1)
    return 'kaggle/' + re.sub(r'_\d+$', '', task)


def pct(xs: list[int], q: float):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def touched_files(patch: str) -> set[str]:
    return set(re.findall(r'^diff --git a/(\S+) b/', patch, re.M))


def check_episode(ep: dict, patch: str | None, a) -> tuple[str | None, int]:
    """Returns (drop_reason or None, keep_turns)."""
    if ep['nudges']:
        return 'nudge', 0
    calls = [c for t in ep['turns'] if 'nudge' not in t for c in t['calls']]
    if len(calls) > a.max_calls:
        return 'too_many_calls', 0
    files = touched_files(patch) if patch else None
    for c in calls:
        if c['name'] in ('edit_file', 'write_file'):
            fp = str(c['args'].get('filepath') or '')
            in_workspace = not fp.startswith('/') or fp.startswith('/workspace')
            if not in_workspace:
                continue  # /tmp scratch: the harness rejects it anyway; the row filter drops that turn
            if TEST_PATH.search(fp):
                return 'test_or_config_edit', 0
            if c['name'] == 'write_file':
                if files is None or fp.lstrip('/').removeprefix('workspace/') not in files:
                    return 'write_file_outside_diff', 0
    if a.require_submit and not any(c['name'] == 'submit_patch' for c in calls):
        return 'no_submit', 0
    sig = Counter((c['name'], json.dumps(c['args'], sort_keys=True)) for c in calls)
    if sig and sig.most_common(1)[0][1] > a.max_repeats:
        return 'repeated_call', 0
    # compaction cut: prompt tokens drop by more than 30 % between consecutive model turns
    keep = len(ep['turns'])
    prev = None
    for i, t in enumerate(ep['turns']):
        if 'nudge' in t:
            continue
        pt = (t.get('metrics') or {}).get('prompt_tokens')
        if prev and pt and pt < 0.7 * prev:
            keep = i
            break
        prev = pt or prev
    if keep < 2:
        return 'compaction_too_early', 0
    return None, keep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', required=True, help='rollout output dirs')
    ap.add_argument('--bundle', required=True, help='bundle dir (agent.yaml tools: list selects the tool schemas)')
    ap.add_argument('--template', required=True, help='chat_template.jinja of the served model')
    ap.add_argument('--tools-json', default=str(HERE / 'tools_openai.json'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--per-task', type=int, default=2)
    ap.add_argument('--max-calls', type=int, default=24)
    ap.add_argument('--max-repeats', type=int, default=3)
    ap.add_argument('--max-chars', type=int, default=60000, help='drop rows whose prompt+completion exceeds this (~16k tokens)')
    ap.add_argument('--thinking-budget', type=int, default=4096, help='thinking_budget the rollouts ran with')
    ap.add_argument('--cutoff-margin', type=int, default=64, help='reasoning within this many tokens of the budget counts as cut off')
    ap.add_argument('--allow-no-submit', dest='require_submit', action='store_false',
                    help='keep passing episodes that never called submit_patch')
    ap.add_argument('--mask-errors', default=','.join(MASK_CLASSES),
                    help='comma list of rejected-call classes to mask (empty = none): ' + ', '.join(MASK_CLASSES))
    ap.add_argument('--tokenizer', default=None, help='tokenizer.json (default: next to --template)')
    ap.add_argument('--regress', action='append', default=[], help='regress_check.py output (repeatable)')
    ap.add_argument('--require-regress-check', action='store_true',
                    help='drop passing episodes without an ok regression check (default: keep unchecked ones)')
    a = ap.parse_args()
    mask_classes = [c for c in a.mask_errors.split(',') if c]
    unknown = set(mask_classes) - set(MASK_CLASSES)
    if unknown:
        ap.error(f'unknown --mask-errors classes: {sorted(unknown)}')
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(a.tokenizer or Path(a.template).parent / 'tokenizer.json'))

    def cut_off(t: dict) -> bool:
        r = '\n'.join(t.get('reasoning') or [])
        return bool(r) and len(tok.encode(r, add_special_tokens=False).ids) >= a.thinking_budget - a.cutoff_margin

    import yaml

    class _Loader(yaml.SafeLoader):
        pass
    _Loader.add_constructor('!include', lambda loader, node: loader.construct_scalar(node))
    agent = yaml.load((Path(a.bundle) / 'agent.yaml').read_text(), Loader=_Loader)
    tool_names = list(agent.get('tools') or [])
    all_tools = {t['function']['name']: t for t in json.load(open(a.tools_json))}
    tools = [all_tools[n] for n in tool_names if n in all_tools]
    render = load_template(Path(a.template))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. collect sessions
    sessions = []
    for run in a.runs:
        rp = Path(run) / 'results.jsonl'
        if not rp.exists():
            continue
        for l in rp.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get('resolved') is None:
                continue
            d = Path(run) / f"s{r['seed']}" / r['instance_id']
            tp = d / 'traces' / f"trace_{r['instance_id']}.json"
            if not tp.exists():
                continue
            pp = d / 'patch.diff'
            sessions.append({'run': run, 'task': r['instance_id'], 'seed': r['seed'], 'resolved': bool(r['resolved']),
                             'trace': tp, 'patch': pp.read_text() if pp.exists() else None, 'tool_calls': r.get('tool_calls')})
    report = {'sessions': len(sessions), 'passing': sum(s['resolved'] for s in sessions), 'drops': Counter(), 'kept_episodes': 0,
              'rows': 0, 'pairs': 0, 'tasks_with_rows': 0, 'cut_by_compaction': 0, 'cutoff_turns_masked': 0,
              'episodes_with_cutoff': 0, 'capped_out': 0, 'malformed_turns_masked': Counter()}

    regress = {}
    for rp in a.regress:
        for l in Path(rp).read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                regress[(r['run'], r['task'], r['seed'])] = r
    report['regress_checked'] = Counter()

    # 2. episodes
    episodes = []
    for s in sessions:
        ep = episode_from_trace(json.load(open(s['trace'])))
        if ep is None:
            report['drops']['unparseable'] += 1
            continue
        s['episode'] = ep
        ep['completion_tokens'] = sum((t.get('metrics') or {}).get('completion_tokens', 0) for t in ep['turns'] if 'nudge' not in t)
        episodes.append(s)

    # 3. SFT rows from passing episodes
    src_drops = defaultdict(Counter)
    by_task = defaultdict(list)
    for s in episodes:
        if s['resolved']:
            reason, keep = check_episode(s['episode'], s['patch'], a)
            if not reason and (a.regress or a.require_regress_check):
                rc = regress.get((str(Path(s['run']).resolve()), s['task'], s['seed']))
                report['regress_checked'][rc['status'] if rc else 'missing'] += 1
                if rc and rc['status'] == 'regressed':
                    reason = 'regression'
                elif a.require_regress_check and (not rc or rc['status'] != 'ok'):
                    reason = 'regress_unchecked'
            if reason:
                report['drops'][reason] += 1
                src_drops[s['run']][reason] += 1
                report.setdefault('drop_examples', {}).setdefault(reason, [])
                if len(report['drop_examples'][reason]) < 5:
                    files = [str(c['args'].get('filepath') or '') for t in s['episode']['turns'] if 'nudge' not in t
                             for c in t['calls'] if c['name'] in ('edit_file', 'write_file')]
                    report['drop_examples'][reason].append({'task': s['task'], 'seed': s['seed'], 'edited': files[:6]})
                continue
            s['keep'] = keep
            if keep < len(s['episode']['turns']):
                report['cut_by_compaction'] += 1
            by_task[s['task']].append(s)
    rows = []
    kept = []
    for task, ss in by_task.items():
        ss.sort(key=lambda s: s['episode']['completion_tokens'])
        report['capped_out'] += max(0, len(ss) - a.per_task)
        for s in ss[a.per_task:]:
            src_drops[s['run']]['capped_out'] += 1
        for s in ss[:a.per_task]:
            report['kept_episodes'] += 1
            kept.append(s)
            ep = s['episode']
            turns = [t for t in ep['turns'][:s['keep']]]
            n_turn = 0
            ep_cut = False
            for k, t in enumerate(turns):
                if 'nudge' in t:
                    continue
                if t['calls'] and 'Path traversal detected' in (t.get('observation') or ''):
                    report['drops']['row_path_traversal_turn'] += 1
                    continue
                pc = completion_of(render, ep, k, tools)
                if pc is None:
                    report['drops']['render_mismatch'] += 1
                    continue
                prompt, completion = pc
                if len(prompt) + len(completion) > a.max_chars:
                    report['drops']['too_long_row'] += 1
                    continue
                n_turn += 1
                train = not cut_off(t)
                if not train:
                    report['cutoff_turns_masked'] += 1
                    ep_cut = True
                bad = malformed(t, mask_classes)
                if bad:
                    report['malformed_turns_masked'][bad] += 1
                    train = False
                rows.append({'task': task, 'seed': s['seed'], 'turn': k, 'n_turns': len(turns), 'prompt': prompt, 'completion': completion,
                             'tool': (t['calls'][0]['name'] if t['calls'] else 'final'), 'run': s['run'], 'train': train})
            report['episodes_with_cutoff'] += ep_cut
    with (out / 'sft.jsonl').open('w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    report['rows'] = len(rows)
    report['rows_trained'] = sum(r['train'] for r in rows)
    report['tasks_with_rows'] = len({r['task'] for r in rows})
    report['rows_by_tool'] = dict(Counter(r['tool'] for r in rows))

    # breakdowns: per source (run dir) and per repo
    def n_calls(s):
        return sum(len(t['calls']) for t in s['episode']['turns'][:s['keep']] if 'nudge' not in t)
    by_src = {}
    for run in a.runs:
        ss = [s for s in sessions if s['run'] == run]
        ks = [s for s in kept if s['run'] == run]
        rs = [r for r in rows if r['run'] == run]
        calls = [n_calls(s) for s in ks]
        by_src[run] = {'sessions': len(ss), 'passing': sum(s['resolved'] for s in ss), 'drops': dict(src_drops[run]),
                       'kept_episodes': len(ks), 'tasks_with_rows': len({r['task'] for r in rs}), 'rows': len(rs),
                       'rows_trained': sum(r['train'] for r in rs), 'calls_p50': pct(calls, 0.5), 'calls_p90': pct(calls, 0.9)}
    report['by_source'] = by_src
    by_repo = defaultdict(lambda: {'tasks': set(), 'kept_episodes': 0, 'rows': 0, 'rows_trained': 0, 'sources': set()})
    for s in kept:
        d = by_repo[repo_of(s['task'])]
        d['kept_episodes'] += 1
        d['sources'].add(Path(s['run']).name)
    for r in rows:
        d = by_repo[repo_of(r['task'])]
        d['tasks'].add(r['task'])
        d['rows'] += 1
        d['rows_trained'] += r['train']
    report['by_repo'] = {k: {'tasks': len(v['tasks']), 'kept_episodes': v['kept_episodes'], 'rows': v['rows'],
                             'rows_trained': v['rows_trained'], 'row_share': round(v['rows'] / max(1, len(rows)), 4),
                             'sources': sorted(v['sources'])}
                         for k, v in sorted(by_repo.items(), key=lambda kv: -kv[1]['rows'])}
    report['repos_with_rows'] = len(by_repo)
    allc = [n_calls(s) for s in kept]
    report['kept_calls'] = {'p50': pct(allc, 0.5), 'p90': pct(allc, 0.9), 'max': max(allc) if allc else None}

    # 4. preference pairs: a pass and a fail of the same task, first turn where the rendered prompts agree and the completions differ
    pairs = []
    fails = defaultdict(list)
    for s in episodes:
        if not s['resolved']:
            fails[s['task']].append(s)
    for task, ss in by_task.items():
        for sp in ss[:a.per_task]:
            for sf in fails.get(task, [])[:2]:
                ep_p, ep_f = sp['episode'], sf['episode']
                for k in range(min(sp['keep'], len(ep_f['turns']))):
                    if 'nudge' in ep_p['turns'][k] or 'nudge' in ep_f['turns'][k]:
                        break
                    pc_p, pc_f = completion_of(render, ep_p, k, tools), completion_of(render, ep_f, k, tools)
                    if pc_p is None or pc_f is None or pc_p[0] != pc_f[0]:
                        break
                    pr_p, c_p = pc_p
                    c_f = pc_f[1]
                    if c_p != c_f and not cut_off(ep_p['turns'][k]) and not malformed(ep_p['turns'][k], mask_classes):
                        if len(pr_p) + max(len(c_p), len(c_f)) <= a.max_chars:
                            pairs.append({'task': task, 'turn': k, 'prompt': pr_p, 'chosen': c_p, 'rejected': c_f,
                                          'seed_pass': sp['seed'], 'seed_fail': sf['seed']})
                        break
    with (out / 'pairs.jsonl').open('w') as f:
        for r in pairs:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    report['pairs'] = len(pairs)
    report['drops'] = dict(report['drops'])
    report['malformed_turns_masked'] = dict(report['malformed_turns_masked'])
    report['regress_checked'] = dict(report['regress_checked'])
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
