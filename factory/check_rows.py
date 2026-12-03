#!/usr/bin/env python
"""Format check of build_sft_ids.py rows before training: decode every labelled span and the prompt end before it.

A span (one model reply) must: start inside a thought (prompt ends `<|channel>thought\n`) or open one (prompt ends
`<|turn>model\n`, reply starts `<|channel>thought`); close that thought exactly once; carry no second `<|channel>`;
hold exactly one tool call (`<|tool_call>` ... `<tool_call|>`); end with `<|tool_response>`. Also counted: replies with
an empty thought, replies whose thought starts with `://`, and rows longer than --max-len.

Usage: check_rows.py data/r3-sample/sft/rows.jsonl --tokenizer tokenizer.json [--show 3]
"""
import argparse, json
from collections import Counter


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('rows')
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--max-len', type=int, default=16384)
    ap.add_argument('--show', type=int, default=3)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    dec = lambda ids: tok.decode(ids, skip_special_tokens=False)
    c, shown = Counter(), 0
    for line in open(a.rows):
        r = json.loads(line)
        ids = r['input_ids']
        c['rows'] += 1
        c['rows_over_max_len'] += len(ids) > a.max_len
        for s, e in r['spans']:
            c['spans'] += 1
            before, reply = dec(ids[max(0, s - 8):s]), dec(ids[s:e])
            in_thought = before.endswith('<|channel>thought\n')
            body = reply if in_thought else reply.removeprefix('<|channel>thought\n') if reply.startswith('<|channel>thought') else None
            problems = []
            if body is None:
                problems.append('no_thought_opening')
                body = reply
            if body.count('<channel|>') != 1:
                problems.append('thought_close_count')
            if '<|channel>' in body:
                problems.append('second_channel')
            if reply.count('<|tool_call>') != 1 or reply.count('<tool_call|>') != 1:
                problems.append('tool_call_count')
            if not reply.endswith('<tool_call|><|tool_response>'):
                problems.append('bad_end')
            thought = body.split('<channel|>')[0]
            c['empty_thought'] += not thought.strip()
            c['thought_starts_slashes'] += thought.lstrip().startswith('://')
            for p in problems:
                c[p] += 1
            c['spans_ok' if not problems else 'spans_bad'] += 1
            if problems and shown < a.show:
                shown += 1
                print(r['task'], problems, repr(before[-40:]), '|', repr(reply[:200]), '…', repr(reply[-80:]))
    print(json.dumps(c, indent=1))


if __name__ == '__main__':
    main()
