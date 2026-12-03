"""Build a session-level and step-level dataset from harness traces (ATIF) + results.jsonl + patch.diff + gold patches.
Usage (on the pod): python3 build_dataset.py --root /workspace/gemma4 --out data/trace-dataset
"""
import argparse, glob, json, os, re, hashlib, collections
from multiprocessing import Pool

TEST_RE = re.compile(r'(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$')
CONFIG_RE = re.compile(r'(^|/)(pytest\.ini|tox\.ini|setup\.cfg|pyproject\.toml|setup\.py|noxfile\.py|\.coveragerc|Makefile)$')
DIFF_FILE_RE = re.compile(r'^diff --git a/(\S+) b/(\S+)', re.M)
TESTCOUNT_RE = re.compile(r'(\d+) (passed|failed|error|errors)')

def norm(p):
    if not p: return ''
    p = p.strip().strip('"\'')
    for pre in ('/workspace/', './'):
        if p.startswith(pre): p = p[len(pre):]
    return p

PLUS_FILE_RE = re.compile(r'^\+\+\+ b/(\S+)', re.M)

def diff_files(text):
    fs = {m.group(2) for m in DIFF_FILE_RE.finditer(text or '')} | {m.group(1) for m in PLUS_FILE_RE.finditer(text or '')}
    return sorted(f for f in fs if f != '/dev/null')

def src_of(fs):
    py = [f for f in fs if f.endswith('.py') and not TEST_RE.search(f)]
    return py or [f for f in fs if not TEST_RE.search(f)]

def diff_lines(text):
    a = r = 0
    for l in (text or '').splitlines():
        if l.startswith('+') and not l.startswith('+++'): a += 1
        elif l.startswith('-') and not l.startswith('---'): r += 1
    return a, r

def cmd_class(c):
    c = c.strip()
    if re.search(r'\bpytest\b|unittest|\btox\b|nox\b', c):
        return 'test'
    if re.search(r'\bsed\s+-i|\bpatch\b\s+-p|>\s*[\w./-]+\.py\b(?!.*\bpython)|\btee\b', c) and not c.startswith('cat <<') :
        return 'shell_edit'
    if re.match(r'cat\s*<<|cat\s*>', c): return 'write_script'
    if re.match(r'(git\s+)?grep|rg\b|ag\b|find\b|ls\b|tree\b', c): return 'search'
    if re.match(r'(cat|head|tail|sed\s+-n|nl|wc|awk)\b', c): return 'read'
    if re.match(r'python3?\b', c): return 'python'
    if re.match(r'git\s+(diff|status|log|show|stash|checkout)', c): return 'git'
    if re.match(r'(pip|uv)\b', c): return 'pip'
    if re.match(r'(rm|mv|cp|mkdir|touch|chmod)\b', c): return 'fs'
    return 'other'

def shell_written_files(c):
    out = set()
    for m in re.finditer(r'(?:^|[;&|\s])(?:cat\s*<<\s*[\'"]?\w+[\'"]?\s*>|>|>>|tee\s+(?:-a\s+)?)\s*([\w./-]+)', c):
        out.add(norm(m.group(1)))
    for m in re.finditer(r'sed\s+-i\S*\s+(?:-e\s+)?(?:\'[^\']*\'|"[^"]*"|\S+)\s+([\w./-]+)', c):
        out.add(norm(m.group(1)))
    return {f for f in out if f and not f.startswith('/dev/') and not f.startswith('/tmp') and not f.startswith('tmp/')}

def obs_json(o):
    c = (o or {}).get('content')
    if isinstance(c, dict): return c
    try: return json.loads(c)
    except Exception: return {'raw': str(c)[:200]}

def analyse(job):
    src, row, root, gold = job
    tr = row.get('trace') or ''
    if tr and not tr.startswith('/'): tr = os.path.join(root, tr)
    sess = {'source': src, 'instance_id': row['instance_id'], 'seed': row.get('seed'), 'resolved': row.get('resolved'),
            'tool_calls_reported': row.get('tool_calls'), 'seconds': row.get('seconds'), 'error': (row.get('error') or '')[:300]}
    g = gold.get(row['instance_id'])
    if g:
        sess.update(gold_files=g['files'], gold_src_files=g['src_files'], gold_add=g['add'], gold_del=g['del'], gold_nfiles=len(g['files']),
                    n_fail_to_pass=g['f2p'], repo=g['repo'], pool=g['pool'])
    steps = []
    if not tr or not os.path.exists(tr):
        sess['trace_missing'] = True
        return sess, steps
    try: t = json.load(open(tr))
    except Exception:
        sess['trace_bad'] = True; return sess, steps
    sdir = os.path.dirname(os.path.dirname(tr))
    patch = ''
    pf = os.path.join(sdir, 'patch.diff')
    if os.path.exists(pf): patch = open(pf, errors='ignore').read()
    tf = os.path.join(sdir, 'test_output.txt')
    test_out = open(tf, errors='ignore').read()[-4000:] if os.path.exists(tf) else ''
    S = t.get('steps', [])
    t0 = None
    for s in S:
        if s.get('source') == 'system' and s.get('extra', {}).get('event_type') == 'system_instruction':
            t0 = s['extra'].get('elapsed_s'); sess['system_hash'] = hashlib.sha256((s.get('message') or '').encode()).hexdigest()[:8]
        if s.get('source') == 'user' and s.get('extra', {}).get('event_type') == 'task_prompt':
            m = re.search(r'Time allowance: ([\d.]+) minutes', s.get('message') or ''); sess['time_allowance_min'] = float(m.group(1)) if m else None
            m = re.search(r'Tool calls allowance: (\d+)', s.get('message') or ''); sess['calls_allowance'] = int(m.group(1)) if m else None
    t0 = t0 or 0.0
    prev = t0; paid = 0; seq = []
    reads = collections.Counter(); read_lines = 0; edited = []; edit_fail = 0; err = collections.Counter()
    tests = 0; bare_tests = 0; last_test = None; submits = 0; submit_ok_patch = None; nudges = 0; text_turns = 0
    pt_prev = None; compactions = 0; max_pt = 0; comp_tok = 0; thought_chars = []; malformed = 0
    first_edit = first_gold_touch = first_gold_edit = None; calls_seen = []
    shell_writes = set(); test_edits = set(); cfg_edits = set(); trunc_out = 0; cmd_timeouts = 0; repeats = 0
    gold_set = set(g['src_files']) if g else set()
    for i, s in enumerate(S):
        ev = s.get('extra', {}).get('event_type')
        if s.get('source') == 'system' and ev == 'continuation_nudge': nudges += 1
        if s.get('source') != 'agent' or not s.get('metrics'): continue
        m = s['metrics']; pt = m.get('prompt_tokens') or 0; ct = m.get('completion_tokens') or 0
        max_pt = max(max_pt, pt); comp_tok += ct
        if pt_prev and pt < 0.75 * pt_prev: compactions += 1
        pt_prev = pt
        msg = s.get('message') or ''; thought_chars.append(len(msg))
        tcs = s.get('tool_calls') or []
        if not tcs:
            text_turns += 1
            steps.append({'k': len(steps), 'tool': None, 'pt': pt, 'ct': ct, 'thought_chars': len(msg)})
            continue
        tc = tcs[0]; name = tc['function_name']; a = tc.get('arguments') or {}
        tcall = tc.get('extra', {}).get('elapsed_s', prev); ob = s.get('observation') or {}
        tobs = ob.get('extra', {}).get('elapsed_s', tcall)
        oj = obs_json(ob); status = oj.get('status') if isinstance(oj, dict) else None
        etype = None
        if isinstance(oj, dict) and (status == 'error' or 'error' in oj):
            etype = oj.get('error_type') or ('missing_args' if 'mandatory input parameters' in str(oj.get('error', '')) else 'other_error')
            if etype == 'FileEditError':
                em = oj.get('error_message', '')
                etype = 'old_string_not_found' if 'not found' in em else ('multiple_matches' if 'multiple' in em.lower() or 'occurrences' in em.lower() else 'FileEditError')
            err[etype] += 1
            if etype == 'missing_args': malformed += 1
            if etype == 'TimeoutExceeded': cmd_timeouts += 1
        free = name in ('submit_patch', 'get_status')
        if not free and etype != 'BudgetExceeded': paid += 1
        key = name + json.dumps(a, sort_keys=True)[:400]
        if key in calls_seen[-6:]: repeats += 1
        calls_seen.append(key)
        cls = None; files = []
        if name == 'run_command':
            c = a.get('command', '') or ''
            cls = cmd_class(c)
            if cls == 'test':
                tests += 1
                if re.search(r'\bpytest\s*(-\w+\s*)*($|[;&|])', c) or re.search(r'unittest discover', c): bare_tests += 1
                out = (oj.get('stdout') or '') + (oj.get('details', {}) or {}).get('stdout', '') if isinstance(oj, dict) else ''
                cnt = dict((k, int(n)) for n, k in TESTCOUNT_RE.findall(out))
                last_test = 'pass' if cnt.get('passed') and not cnt.get('failed') and not cnt.get('error') and not cnt.get('errors') else ('fail' if cnt else 'unknown')
            sw = shell_written_files(c)
            if sw:
                shell_writes |= sw; files = sorted(sw)
                if cls not in ('test',) and any(f.endswith('.py') and not TEST_RE.search(f) for f in sw) and not any(x in c for x in ('cat <<', 'cat >')):
                    cls = 'shell_edit'
            out = (oj.get('stdout') or '') if isinstance(oj, dict) else ''
            if len(out) >= 4900: trunc_out += 1
        elif name == 'read_file':
            f = norm(a.get('filepath') or a.get('path')); files = [f]; reads[f] += 1
            try: read_lines += int(a.get('end_line', 0)) - int(a.get('start_line', 0))
            except Exception: pass
        elif name in ('edit_file', 'write_file'):
            f = norm(a.get('filepath') or a.get('path')); files = [f]
            if etype is None:
                edited.append(f)
                if TEST_RE.search(f): test_edits.add(f)
                if CONFIG_RE.search(f): cfg_edits.add(f)
            elif name == 'edit_file': edit_fail += 1
        elif name == 'submit_patch':
            submits += 1
            if isinstance(oj, dict): submit_ok_patch = oj.get('patch_size')
        is_edit = (name in ('edit_file', 'write_file') and etype is None and not TEST_RE.search(files[0]) and files[0].endswith('.py') and '/tmp' not in files[0]) or cls == 'shell_edit'
        if is_edit and first_edit is None: first_edit = paid
        touched = set(files)
        if name == 'run_command' and gold_set:
            c = a.get('command', '')
            touched |= {gf for gf in gold_set if gf in c or os.path.basename(gf) in c}
        if gold_set and touched & gold_set and first_gold_touch is None: first_gold_touch = paid
        if gold_set and is_edit and set(files) & gold_set and first_gold_edit is None: first_gold_edit = paid
        seq.append(name if name != 'run_command' else 'rc:' + (cls or 'other'))
        steps.append({'k': len(steps), 'paid_idx': paid if not free else None, 'tool': name, 'cls': cls, 'files': files[:3], 'status': status, 'etype': etype,
                      'pt': pt, 'ct': ct, 'thought_chars': len(msg), 'model_s': round(max(0, tcall - prev), 2), 'tool_s': round(max(0, tobs - tcall), 2)})
        prev = tobs
    pfiles = diff_files(patch); pa, pr = diff_lines(patch)
    src_p = [f for f in pfiles if not TEST_RE.search(f) and not CONFIG_RE.search(f)]
    stray = [f for f in pfiles if not f.endswith('.py') or re.search(r'(^|/)(repro|reproduce|debug|test_fix|check|verify|scratch)[^/]*\.py$', f)]
    model_s = sum(x.get('model_s', 0) for x in steps); tool_s = sum(x.get('tool_s', 0) for x in steps)
    last_edit_idx = max([x['paid_idx'] for x in steps if x.get('tool') in ('edit_file', 'write_file') and x.get('etype') is None and x.get('paid_idx')] or [0]) or None
    sess.update(dict(paid_calls=paid, model_calls=len(steps), seq=' '.join(seq), model_s=round(model_s, 1), tool_s=round(tool_s, 1),
        max_prompt_tokens=max_pt, completion_tokens=comp_tok, thought_chars_sum=sum(thought_chars), thought_chars_max=max(thought_chars or [0]),
        compactions=compactions, nudges=nudges, text_turns=text_turns, malformed_calls=malformed, edit_failures=edit_fail, errors=dict(err),
        cmd_timeouts=cmd_timeouts, truncated_outputs=trunc_out, repeat_calls=repeats,
        n_read_calls=sum(reads.values()), distinct_read_files=len(reads), repeat_reads=sum(v - 1 for v in reads.values() if v > 1), read_lines=read_lines,
        n_tests=tests, bare_tests=bare_tests, last_test=last_test, submits=submits, submitted=submits > 0, final_patch_size=submit_ok_patch,
        first_edit_call=first_edit, last_edit_call=last_edit_idx, first_gold_touch_call=first_gold_touch, first_gold_edit_call=first_gold_edit,
        edited_files=sorted(set(edited))[:10], shell_written=sorted(shell_writes)[:10], test_file_edits=sorted(test_edits), config_edits=sorted(cfg_edits),
        patch_files=pfiles, patch_src_files=src_p, patch_add=pa, patch_del=pr, stray_files=stray,
        patch_hits_gold=bool(gold_set & set(pfiles)) if gold_set else None, patch_covers_gold=(gold_set <= set(pfiles)) if gold_set else None,
        hit_call_cap=bool(err.get('BudgetExceeded')) or (sess.get('calls_allowance') and paid >= sess['calls_allowance']),
        hit_time_cap=('timeout' in (row.get('error') or '').lower() or 'exceeded session' in (row.get('error') or '').lower()),
        grader_tail=test_out[-600:]))
    for x in steps: x['sid'] = f"{src}|{row['instance_id']}|{row.get('seed')}"
    return sess, steps

def load_gold(root):
    gold = {}
    for pool in ('iter1', 'val', 'iter3'):
        for l in open(f'{root}/data/factory/{pool}/tasks.jsonl'):
            r = json.loads(l); fs = diff_files(r['patch']); a, d = diff_lines(r['patch'])
            f2p = r.get('FAIL_TO_PASS'); f2p = json.loads(f2p) if isinstance(f2p, str) else (f2p or [])
            gold[r['instance_id']] = dict(files=fs, src_files=src_of(fs), add=a, **{'del': d}, f2p=len(f2p), repo=r['repo'], pool=pool)
    pt = f'{root}/data/public_tasks.jsonl'
    if os.path.exists(pt):
        for l in open(pt):
            r = json.loads(l); fs = diff_files(r['patch']); a, d = diff_lines(r['patch'])
            iid = r['instance_id']; key = iid.split('__')[-1].replace('-', '_') if '__' in iid else iid
            short = r['repo'].split('/')[-1] + '_' + iid.rsplit('-', 1)[-1]
            f2p = r.get('FAIL_TO_PASS'); f2p = json.loads(f2p) if isinstance(f2p, str) else (f2p or [])
            for k in {iid, short}:
                gold[k] = dict(files=fs, src_files=src_of(fs), add=a, **{'del': d}, f2p=len(f2p), repo=r['repo'], pool='public')
    return gold

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default='/workspace/gemma4'); ap.add_argument('--out', default='data/trace-dataset')
    ap.add_argument('--workers', type=int, default=28); a = ap.parse_args()
    os.chdir(a.root); gold = load_gold(a.root); os.makedirs(a.out, exist_ok=True)
    jobs = []; srcinfo = {}
    for d in sorted(glob.glob('results/iter1/*') + glob.glob('results/iter2/*')):
        rf = os.path.join(d, 'results.jsonl')
        if not os.path.exists(rf): continue
        src = d.split('/', 1)[1]
        b = os.path.join(d, 'bundle')
        info = {}
        if os.path.exists(b + '/agent.yaml'):
            ay = open(b + '/agent.yaml').read(); m = re.search(r'^adapter:\s*(\S+)', ay, re.M); info['adapter'] = m.group(1) if m else None
            info['prompt'] = hashlib.sha256(open(b + '/prompts/system.md', 'rb').read()).hexdigest()[:8]
        srcinfo[src] = info
        for l in open(rf):
            try: r = json.loads(l)
            except Exception: continue
            jobs.append((src, r, a.root, gold))
    with Pool(a.workers) as p: res = p.map(analyse, jobs, chunksize=8)
    with open(f'{a.out}/sessions.jsonl', 'w') as fs, open(f'{a.out}/steps.jsonl', 'w') as ft:
        for sess, steps in res:
            sess.update({'src_' + k: v for k, v in srcinfo.get(sess['source'], {}).items()})
            fs.write(json.dumps(sess) + '\n')
            for x in steps: ft.write(json.dumps(x) + '\n')
    print('sessions', len(res), 'steps', sum(len(s) for _, s in res), 'missing traces', sum(1 for s, _ in res if s.get('trace_missing')), 'gold', sum(1 for s, _ in res if s.get('gold_files')))

if __name__ == '__main__': main()
