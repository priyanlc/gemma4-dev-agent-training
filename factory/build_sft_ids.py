#!/usr/bin/env python
"""SFT rows straight from the served token ids (SFT round 3, changes 1, 3, 4 and 6).

rollout.py (since 16 Nov) logs every model call to s<seed>/<task>/llm_calls.jsonl.gz with vLLM's prompt_token_ids
and generated token_ids. A row here is exactly what the server saw and what the model produced, so no chat template
is re-rendered: the ADK identity line, vLLM's content-part rendering, whitespace inside kept thoughts and the
compaction summary in later prompts are all as served.

Per passing session (results.jsonl resolved=true):
  drop   no log or a call without ids; a nudge (from the trace); no submit_patch call; turn-cap error; regression
         (with --regress, regress_check.py output); more than --max-calls tool calls; a patch that adds a scratch
         file (repro*, reproduce*, debug*, ... or any new .py at the repository root)
  cut    after the first call that emits submit_patch (change 6: repeated submits are never trained)
  calls  agent calls only (tools offered); ADK's compaction summary calls are left out
  mask   a call whose reply hit max tokens (finish_reason length), or whose thought is within --cutoff-margin
         tokens of --thinking-budget, stays as context with no loss
  pack   consecutive calls where the next prompt starts with this prompt + reply are packed into one sequence with
         one labelled span per call; elsewhere a new sequence starts (kept thoughts and compaction break the chain)
Per task at most --per-task episodes, fewest tool calls first (check_pattern ranking when --pattern is given).

Writes <out>/rows.jsonl ({input_ids, spans, task, seed, run, calls}) for train_lora.py --sft, and <out>/report.json
with counts and format checks: every labelled span must end with <|tool_response> (tool call) or <turn|> (text).

Usage: build_sft_ids.py --runs results/full-shell36/iter1 results/full-shell36/iter3 --tokenizer tokenizer.json \
                        --out data/r3/sft [--regress regress.jsonl] [--pattern pattern.jsonl] [--limit-sessions 50]
"""
import argparse, gzip, json, re
from collections import Counter, defaultdict
from pathlib import Path

STRAY = re.compile(r'(^|/)(repro|reproduce|debug|scratch|tmp|check_|verify)[^/]*$')


def trees_of(pg, max_len):
    """Trunk-plus-branches layout of one episode's calls [(prompt_ids, reply_ids, train)].

    Each prompt is an exact prefix of the next one until a compaction rewrites the history, so a run of calls fits in
    one trunk (the prompt of the run's last call) with each reply as a branch starting where its own prompt ends. A
    branch sees only trunk[:start] and itself, at positions start, start+1, ..., so it is computed exactly as the row
    prompt + reply. A run is closed when the next prompt does not extend the trunk or the row would pass max_len."""
    trees, run = [], []

    def close():
        if run and any(t for _, _, t in run):
            trunk = run[-1][0]
            trees.append({'trunk': trunk, 'branches': [[len(p), g, t] for p, g, t in run]})
    for p, g, t in pg:
        if run:
            last = run[-1][0]
            size = len(p) + sum(len(x[1]) for x in run) + len(g)
            if p[:len(last)] != last or size > max_len:
                close(); run = []
        run.append((p, g, t))
    close()
    for tr in trees:  # every branch's prompt is the trunk's prefix by construction
        assert all(s <= len(tr['trunk']) for s, _, _ in tr['branches'])
    return trees


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--per-task', type=int, default=2)
    ap.add_argument('--max-calls', type=int, default=36)
    ap.add_argument('--thinking-budget', type=int, default=2048)
    ap.add_argument('--cutoff-margin', type=int, default=32)
    ap.add_argument('--max-len', type=int, default=16384, help='a packed sequence is closed before it would pass this')
    ap.add_argument('--regress', action='append', default=[])
    ap.add_argument('--max-tree-len', type=int, default=32768, help='trunk + all branches of one tree row')
    ap.add_argument('--require-regress-check', action='store_true', help='drop passes without an ok or no_scope regress row')
    ap.add_argument('--pattern', default=None, help='check_pattern.py --out file: rank pattern episodes first')
    ap.add_argument('--limit-sessions', type=int, default=0, help='only the first N sessions of each run (in results.jsonl order)')
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    TR, EOT, CH_OPEN, CH_CLOSE = (tok.token_to_id(t) for t in ('<|tool_response>', '<turn|>', '<|channel>', '<channel|>'))
    regress = {}
    for p in a.regress:
        for l in open(p):
            r = json.loads(l); regress[(Path(r['run']).name, r['task'], str(r['seed']))] = r['status']
    pattern = {}
    if a.pattern:
        for l in open(a.pattern):
            r = json.loads(l); pattern[(r['task'], str(r['seed']))] = bool(r['pattern'] or r['pattern_changed'])

    rep = Counter(); drops = Counter(); fmt = Counter(); eps = defaultdict(list)
    for run in a.runs:
        lines = [json.loads(l) for l in open(Path(run) / 'results.jsonl') if l.strip()]
        if a.limit_sessions:
            lines = lines[:a.limit_sessions]
        for r in lines:
            rep['sessions'] += 1
            if not r.get('resolved'):
                continue
            rep['passing'] += 1
            task, seed = r['instance_id'], str(r['seed'])
            d = Path(run) / f's{seed}' / task
            lp, tp = d / 'llm_calls.jsonl.gz', d / 'traces' / f'trace_{task}.json'
            if not lp.exists():
                drops['no_log'] += 1; continue
            if 'turns budget' in (r.get('error') or ''):
                drops['turn_cap'] += 1; continue
            st = regress.get((Path(run).name, task, seed))
            if st == 'regressed':
                drops['regression'] += 1; continue
            if a.require_regress_check and st not in ('ok', 'no_scope'):
                drops['regress_unchecked'] += 1; continue
            pp = d / 'patch.diff'
            new_files = re.findall(r'^diff --git a/(\S+) b/\S+\nnew file mode', pp.read_text(), re.M) if pp.exists() else []
            if any(STRAY.search(f) or ('/' not in f and f.endswith('.py')) for f in new_files):
                drops['stray_new_file'] += 1; continue  # a repro or scratch script left in the patch teaches diff pollution
            trace = json.load(open(tp)) if tp.exists() else {'steps': []}
            users = [s for s in trace['steps'] if s.get('source') == 'user']
            if len(users) > 1:
                drops['nudge'] += 1; continue
            calls = [json.loads(l) for l in gzip.open(lp, 'rt')]
            rep['summary_calls'] += sum(not c.get('tools_sha') for c in calls)
            calls = [c for c in calls if c.get('tools_sha')]
            if any(not (c.get('prompt_token_ids') and c.get('token_ids')) for c in calls):
                drops['missing_ids'] += 1; continue
            names = [[tc['function']['name'] for tc in (c.get('reply') or {}).get('tool_calls') or []] for c in calls]
            first_submit = next((i for i, n in enumerate(names) if 'submit_patch' in n), None)
            if first_submit is None:
                drops['no_submit'] += 1; continue
            n_tools = sum(len([x for x in n if x != 'submit_patch']) for n in names[:first_submit + 1])
            if n_tools > a.max_calls:
                drops['too_many_calls'] += 1; continue
            rep['cut_after_submit'] += len(calls) - first_submit - 1
            calls = calls[:first_submit + 1]
            seqs, cur, pg = [], None, []
            for c in calls:
                p, g = c['prompt_token_ids'], c['token_ids']
                train = c.get('finish_reason') != 'length'
                if CH_CLOSE in g:
                    i0 = g.index(CH_OPEN) if CH_OPEN in g else 0
                    if g.index(CH_CLOSE) - i0 >= a.thinking_budget - a.cutoff_margin:
                        train = False
                elif c.get('finish_reason') == 'length' or (CH_OPEN in g):
                    train = False  # opened a thought and never closed it
                if not train:
                    rep['masked_calls'] += 1
                last = g[-1] if g else None
                fmt['ends_tool_response' if last == TR else 'ends_turn_end' if last == EOT else 'ends_other'] += 1
                if cur and p[:len(cur['input_ids'])] == cur['input_ids'] and len(p) + len(g) <= a.max_len:
                    rep['packed_calls'] += 1
                    cur['input_ids'] = p + g
                else:
                    if cur:
                        seqs.append(cur)
                    rep['sequence_starts'] += 1
                    cur = {'input_ids': p + g, 'spans': []}
                if train:
                    cur['spans'].append((len(p), len(p) + len(g)))
                pg.append((p, g, train))
            seqs.append(cur)
            seqs = [s for s in seqs if s['spans']]
            eps[task].append({'run': str(run), 'task': task, 'seed': seed, 'calls': n_tools, 'seqs': seqs, 'trees': trees_of(pg, a.max_tree_len),
                              'rank': (0 if pattern.get((task, seed)) else 1, n_tools)})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    n_rows = n_tok = n_lab = n_trees = n_tree_tok = 0
    with open(out / 'rows.jsonl', 'w') as f, open(out / 'rows_tree.jsonl', 'w') as ft:
        for task, lst in eps.items():
            lst.sort(key=lambda e: e['rank'])
            rep['capped_out'] += max(0, len(lst) - a.per_task)
            for e in lst[:a.per_task]:
                rep['kept_episodes'] += 1
                meta = {'task': task, 'seed': e['seed'], 'run': e['run'], 'calls': e['calls']}
                for s in e['seqs']:
                    f.write(json.dumps({'input_ids': s['input_ids'], 'spans': s['spans'], **meta}) + '\n')
                    n_rows += 1; n_tok += len(s['input_ids']); n_lab += sum(b - a_ for a_, b in s['spans'])
                for t in e['trees']:
                    ft.write(json.dumps({**t, **meta}) + '\n')
                    n_trees += 1; n_tree_tok += len(t['trunk']) + sum(len(b[1]) for b in t['branches'])
    rep.update(rows=n_rows, tokens=n_tok, labelled_tokens=n_lab, tasks=len(eps), trees=n_trees, tree_tokens=n_tree_tok)
    report = {'counts': rep, 'drops': drops, 'span_end_format': fmt}
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
