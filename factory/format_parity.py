#!/usr/bin/env python
"""Token-for-token check of build_sft rows against what the server actually saw (SFT round 3, change 1).

Needs rollouts made with the llm_calls log (rollout.py since 16 Nov): s<seed>/<task>/llm_calls.jsonl.gz holds every
request the harness sent (messages, tools, sampling kwargs) and the reply with its usage. For each logged session:

  prompt   the server's own tokenisation of the logged request (POST /tokenize, same messages, tools and
           chat_template_kwargs) against build_sft's rendering of the trace for the same turn, tokenised with the
           served tokenizer.json. Also the server's count against usage.prompt_tokens of the real call.
  complete build_sft's completion for the turn plus its stop token (<|tool_response> after a tool call, else <turn|>)
           against usage.completion_tokens of the real call.
  chain    train_lora.py (episode mode) needs each turn's prompt to start with the previous prompt + completion; an
           episode where it does not is dropped from training. Counted per episode.

Turns after the first compaction are skipped for the prompt check (build_sft cuts there); summary calls (no tools)
are counted and listed. Prints totals and the first mismatches with decoded context.

Usage:
  python factory/format_parity.py results/full-shell36/iter1 --template chat_template.jinja \
      --tokenizer tokenizer.json --bundle bundles/shell36-8min --server http://HOST:PORT [--limit 20] [--all]
"""
import argparse, gzip, json, os, sys, urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_sft import completion_of, episode_from_trace, load_template, to_messages  # noqa: E402


def post(url, body, key):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json',
                                 **({'Authorization': f'Bearer {key}'} if key else {})})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--template', required=True)
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--bundle', required=True)
    ap.add_argument('--tools-json', default=str(Path(__file__).resolve().parent / 'tools_openai.json'))
    ap.add_argument('--server', default=os.environ.get('OPENAI_BASE_URL', '').removesuffix('/v1'))
    ap.add_argument('--limit', type=int, default=0, help='sessions to check (0 = all)')
    ap.add_argument('--all', action='store_true', help='include failed sessions (default: resolved only)')
    ap.add_argument('--use-logged-system', action='store_true', help='render with the system prompt the server was sent')
    ap.add_argument('--parts', default='', help='roles whose string content is rendered as a text-part list, e.g. system,user,assistant,tool')
    ap.add_argument('--show', type=int, default=5, help='mismatches to print in full')
    a = ap.parse_args()
    import yaml
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    stop_tr, stop_eot = tok.token_to_id('<|tool_response>'), tok.token_to_id('<turn|>')
    render = load_template(Path(a.template))
    if a.parts:  # vLLM hands string contents to an "openai"-format template as [{"type": "text", "text": ...}]
        _render = render
        roles = set(a.parts.split(','))

        def render(messages, tools, add_generation_prompt):
            msgs = [dict(m, content=[{'type': 'text', 'text': m['content']}]) if m.get('role') in roles and isinstance(m.get('content'), str) else m
                    for m in messages]
            return _render(msgs, tools, add_generation_prompt)

    class L(yaml.SafeLoader):
        pass
    L.add_constructor('!include', lambda l, n: l.construct_scalar(n))
    names = list(yaml.load((Path(a.bundle) / 'agent.yaml').read_text(), Loader=L).get('tools') or [])
    allt = {t['function']['name']: t for t in json.load(open(a.tools_json))}
    tools = [allt[n] for n in names if n in allt]
    key = os.environ.get('OPENAI_API_KEY')

    c = Counter(); shown = 0; comp_diff = Counter(); srv_vs_usage = Counter()
    for run in a.runs:
        for line in open(Path(run) / 'results.jsonl'):
            r = json.loads(line)
            if not (a.all or r.get('resolved')):
                continue
            d = Path(run) / f"s{r['seed']}" / r['instance_id']
            lp, tp = d / 'llm_calls.jsonl.gz', d / 'traces' / f"trace_{r['instance_id']}.json"
            if not (lp.exists() and tp.exists()):
                c['no_log'] += 1; continue
            if a.limit and c['sessions'] >= a.limit:
                break
            c['sessions'] += 1
            calls = [json.loads(l) for l in gzip.open(lp, 'rt')]
            summaries = [x for x in calls if not x.get('tools_sha')]
            calls = [x for x in calls if x.get('tools_sha')]
            c['summary_calls'] += len(summaries); c['sessions_with_summary'] += bool(summaries)
            ep = episode_from_trace(json.load(open(tp)))
            turns = [t for t in ep['turns'] if 'nudge' not in t] if ep else []
            if not ep or ep['nudges']:
                c['skip_nudge_or_unparseable'] += 1; continue
            sys_logged = calls[0]['messages'][0].get('content') if calls and calls[0]['messages'][0].get('role') == 'system' else None
            if isinstance(sys_logged, str) and sys_logged != ep['system']:
                c['system_differs'] += 1
                if a.use_logged_system:
                    ep['system'] = sys_logged
            if len(turns) != len(calls):
                c['turns_ne_calls'] += 1
            prev_text, chain_ok = None, True
            first_summary_t = summaries[0]['t'] if summaries else float('inf')
            for k, call in enumerate(calls[:len(turns)]):
                pc = completion_of(render, ep, k, tools)
                if pc is None:
                    c['render_prefix_fail'] += 1; chain_ok = False; continue
                prompt, comp = pc
                if prev_text is not None and not prompt.startswith(prev_text):
                    chain_ok = False
                prev_text = prompt + comp
                local = enc(prompt)
                us = call.get('usage') or {}
                ce = enc(comp) + ([stop_tr] if comp.rstrip().endswith('<tool_call|>') else [] if comp.rstrip().endswith('<turn|>') else [stop_eot])
                if us.get('completion_tokens') is not None:
                    comp_diff[len(ce) - us['completion_tokens']] += 1
                if call['t'] > first_summary_t:
                    c['turns_after_summary'] += 1; continue
                kw = call.get('kwargs') or {}
                body = {'model': call['model'].split('/', 1)[-1], 'messages': call['messages'], 'add_generation_prompt': True,
                        'add_special_tokens': False,
                        'chat_template_kwargs': (kw.get('extra_body') or {}).get('chat_template_kwargs') or {}}
                body['tools'] = call.get('tools') or tools
                try:
                    server = post(a.server + '/tokenize', body, key)['tokens']
                except Exception as e:
                    c['tokenize_error'] += 1
                    if shown < a.show:
                        print('tokenize error', r['instance_id'], k, repr(e)[:300]); shown += 1
                    continue
                c['turns_checked'] += 1
                if us.get('prompt_tokens') is not None:
                    srv_vs_usage[len(server) - us['prompt_tokens']] += 1
                if server == local:
                    c['prompt_equal'] += 1
                else:
                    c['prompt_differs'] += 1
                    i = next((j for j, (x, y) in enumerate(zip(server, local)) if x != y), min(len(server), len(local)))
                    if shown < a.show:
                        shown += 1
                        print(f"--- {r['instance_id']} s{r['seed']} turn {k}: server {len(server)} local {len(local)}, first diff at {i}")
                        print('  server:', repr(tok.decode(server[max(0, i - 30):i + 30], skip_special_tokens=False)))
                        print('  local :', repr(tok.decode(local[max(0, i - 30):i + 30], skip_special_tokens=False)))
            c['episodes_chain_ok' if chain_ok else 'episodes_chain_broken'] += 1
    print(json.dumps(c, indent=1))
    print('server /tokenize minus usage.prompt_tokens:', dict(sorted(srv_vs_usage.items())))
    print('local completion+stop minus usage.completion_tokens:', dict(sorted(comp_diff.items())))


if __name__ == '__main__':
    main()
