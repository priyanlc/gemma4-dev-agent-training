#!/usr/bin/env python
"""Train the LoRA adapter (LoRA plan step 7) on the SFT rows from build_sft.py, against the served W4A16 checkpoint
dequantised to bf16, with the loss on completion tokens only.

  train_lora.py --sft data/iter1/sft/sft.jsonl --base /opt/policy/models/gemma-4-31b-it-qat-w4a16-ct \
                --out adapters/iter1 [--r 16 --alpha 8 --lr 1e-4 --epochs 2 --max-len 16384 --accum 16]

Design: the multimodal class is loaded so PEFT's keys carry `language_model.` like the competition's sample adapter;
LoRA targets only the language model's seven projections; a plain training loop (AdamW, cosine, bf16, gradient
checkpointing) computes the loss in token chunks through lm_head so the 262k-vocabulary logits of a 16k-token row
are never materialised at once.  Writes adapter_config.json, adapter_model.safetensors and train_report.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path


THOUGHT_OPEN, THOUGHT_CLOSE = '<|channel>thought\n', '<channel|>'


def stray_marker(comp: str) -> bool:
    """A completion's thought carries channel markup as text: a second `<|channel>` or `<channel|>`, or a thought that
    starts with `://` (iter2 wrote `://thought` at the start of 62 thoughts in 14 Kaggle tasks; the base model never
    does).  Turn 0's completion opens with the thought marker itself; later turns' prompts end with it."""
    body = comp[len(THOUGHT_OPEN):] if comp.startswith(THOUGHT_OPEN) else comp
    return '<|channel>' in body or comp.count(THOUGHT_CLOSE) > 1 or body.lstrip().startswith('://')


def load_rows(path: Path, max_len: int, tok, limit: int = 0, per_turn: bool = False):
    """Rows to train on.  Default: one sequence per episode with every assistant turn as a labelled span (the
    per-turn rows of one episode are prefixes of each other, so the last row's text is the whole episode and
    each completion's token span is found by tokenising the growing prefix).  --per-turn keeps one row per turn.

    How a turn ends must match the served chat template.  A tool-call turn ends `<tool_call|>` and the model then
    emits `<|tool_response>` (a stop token; the template renders `<tool_call|><|tool_response>response:...`), so that
    token is the turn's last target: in an episode it is the first token of the next prompt's gap, labelled in place;
    after the episode's last tool call it is appended.  Only a final text turn ends with `<turn|>`.  Appending
    `<turn|>` after every tool call (iter1, iter2) trained a sequence the server never shows and taught the adapter
    to end its turn empty after each tool result (harness nudges)."""
    raw = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if raw and 'trunk' in raw[0]:  # build_sft_ids.py rows_tree.jsonl: trunk plus one branch per reply
        rows = []
        for r in raw:
            ids, spans, branches = list(r['trunk']), [], []
            for start, g, train in r['branches']:
                if not train:
                    continue  # nothing attends to a branch but itself, so an untrained one is simply left out
                spans.append((len(ids), len(ids) + len(g)))
                branches.append((start, len(g), True))
                ids += g
            if spans and len(ids) <= max_len:
                rows.append({'input_ids': ids, 'spans': spans, 'tree': True, 'trunk_len': len(r['trunk']),
                             'branches': branches, 'task': r.get('task'), 'seed': r.get('seed'), 'turns': len(spans)})
        return rows[:limit] if limit else rows
    if raw and 'input_ids' in raw[0]:  # build_sft_ids.py: served token ids with labelled spans, used as they are
        rows = [{'input_ids': r['input_ids'], 'spans': [tuple(s) for s in r['spans']], 'task': r.get('task'), 'seed': r.get('seed'),
                 'turns': len(r['spans'])}
                for r in raw if len(r['input_ids']) <= max_len and r['spans']]
        return rows[:limit] if limit else rows
    eot = tok.convert_tokens_to_ids('<turn|>')
    tool_resp = tok.convert_tokens_to_ids('<|tool_response>')

    def ends_tool_call(comp: str) -> bool:
        return comp.rstrip().endswith('<tool_call|>')

    def malformed(comp: str) -> bool:  # a turn-end straight after a tool call cannot come from the template
        return '<tool_call|><turn|>' in comp

    def labelled_len(c_ids: list[int]) -> int:
        # a text turn's target stops at its <turn|>; the newline the template writes after it is context
        return len(c_ids) - c_ids[::-1].index(eot) if eot in c_ids else len(c_ids)

    rows = []
    if per_turn:
        for r in raw:
            if not r.get('train', True) or malformed(r['completion']) or stray_marker(r['completion']):
                continue  # cut-off thoughts and stray channel markup are never targets
            p_ids = tok(r['prompt'], add_special_tokens=False)['input_ids']
            c_ids = tok(r['completion'], add_special_tokens=False)['input_ids']
            if ends_tool_call(r['completion']):
                c_ids = c_ids + [tool_resp]
            elif not r['completion'].rstrip().endswith('<turn|>'):
                c_ids = c_ids + [eot]
            if 0 < len(c_ids) and len(p_ids) + len(c_ids) <= max_len:
                rows.append({'input_ids': p_ids + c_ids, 'spans': [(len(p_ids), len(p_ids) + (len(c_ids) if ends_tool_call(r['completion']) else labelled_len(c_ids)))], 'task': r.get('task')})
            if limit and len(rows) >= limit:
                break
        return rows
    groups = {}
    for r in raw:
        groups.setdefault((r.get('run'), r.get('task'), r.get('seed')), []).append(r)
    for key, turns in groups.items():
        turns.sort(key=lambda r: r['turn'])
        ids, spans, ok = [], [], True
        pending = None  # index in spans of a tool-call turn whose closing <|tool_response> is not labelled yet
        text_so_far = ''
        for r in turns:
            if not r['prompt'].startswith(text_so_far) or malformed(r['completion']):
                ok = False
                break
            # context between the previous completion and this prompt's end (tool response, thought opener)
            gap = r['prompt'][len(text_so_far):]
            gap_ids = tok(gap, add_special_tokens=False)['input_ids'] if gap else []
            if pending is not None:
                if not gap_ids or gap_ids[0] != tool_resp:
                    ok = False  # rendering differs from the template; never train on a guessed boundary
                    break
                s_, e = spans[pending]
                spans[pending] = (s_, e + 1)  # the gap's leading <|tool_response> closes the tool-call turn
                pending = None
            ids += gap_ids
            start = len(ids)
            comp = r['completion']
            c_ids = tok(comp, add_special_tokens=False)['input_ids']
            tool_turn = ends_tool_call(comp)
            if not tool_turn and not comp.rstrip().endswith('<turn|>'):
                c_ids = c_ids + [eot]
            ids += c_ids
            if r.get('train', True) and not stray_marker(comp):  # cut-off or marked-up thoughts: context, no loss
                spans.append((start, start + (len(c_ids) if tool_turn else labelled_len(c_ids))))
                if tool_turn:
                    pending = len(spans) - 1
            text_so_far = r['prompt'] + comp
        if ok and pending is not None:  # episode ends on a tool call: its stop token is the last target
            ids.append(tool_resp)
            s_, e = spans[pending]
            spans[pending] = (s_, e + 1)
        if not ok or not spans:
            continue
        if len(ids) > max_len:
            # keep the longest prefix of whole turns that fits
            spans = [sp for sp in spans if sp[1] <= max_len]
            if not spans:
                continue
            ids = ids[:spans[-1][1]]
        rows.append({'input_ids': ids, 'spans': spans, 'task': key[1], 'turns': len(spans)})
        if limit and len(rows) >= limit:
            break
    return rows


def loss_targets(r):
    """(source positions, target positions): the hidden state at each source predicts the token at its target.
    A plain row predicts each span token from the token before it. In a tree row a branch's first token is predicted
    from the last token of its prompt, trunk[start - 1], and the rest from the branch's own previous token."""
    src, tgt = [], []
    if not r.get('tree'):
        for s_, e in r['spans']:
            src += range(s_ - 1, e - 1); tgt += range(s_, e)
        return src, tgt
    o = r['trunk_len']
    for start, n, train in r['branches']:
        if train:
            src += [start - 1] + list(range(o, o + n - 1)); tgt += range(o, o + n)
        o += n
    return src, tgt


def tree_inputs(r, window: int, device, additive: bool = False):
    """Position ids and per-layer-type attention masks for a tree row. Trunk tokens attend causally within the trunk.
    A branch token at position start + j attends to trunk[:start] and to its own branch up to itself, and to nothing
    else, so it sees exactly the served prompt + reply. Sliding layers also drop keys `window` or more positions back
    (masking_utils.sliding_window_overlay: kv > q - window). additive=True gives 0 / -inf float masks for eager
    attention instead of True-means-attend boolean masks."""
    import torch
    T, L = r['trunk_len'], len(r['input_ids'])
    pos = torch.empty(L, dtype=torch.long)
    owner = torch.full((L,), -1, dtype=torch.long)
    limit = torch.empty(L, dtype=torch.long)
    pos[:T] = torch.arange(T)
    limit[:T] = torch.arange(1, T + 1)
    o = T
    for b, (start, n, _) in enumerate(r['branches']):
        pos[o:o + n] = torch.arange(start, start + n)
        owner[o:o + n] = b
        limit[o:o + n] = start
        o += n
    pos, owner, limit = pos.to(device), owner.to(device), limit.to(device)
    qo, ko, qp, kp = owner[:, None], owner[None, :], pos[:, None], pos[None, :]
    full = ((ko == -1) & (kp < limit[:, None])) | ((ko == qo) & (ko != -1) & (kp <= qp))
    slide = full & (qp - kp < window)
    masks = {'full_attention': full, 'sliding_attention': slide}
    if additive:
        masks = {k: torch.zeros(m.shape, dtype=torch.bfloat16, device=device).masked_fill_(~m, float('-inf')) for k, m in masks.items()}
    return pos, {k: m[None, None] for k, m in masks.items()}


def make_row_loss(lm, head, softcap, chunk: int, window: int, additive: bool):
    """Loss over one row's labelled tokens (plain or tree), computed in token chunks through lm_head so the
    262k-vocabulary logits are never materialised for a whole row. row_loss(r) -> (mean loss, count);
    row_loss(r, reduce=False) -> per-token losses in loss_targets order."""
    import torch
    import torch.nn.functional as F

    def chunk_loss(hc, lc):
        logits = head(hc).float()
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return F.cross_entropy(logits, lc, reduction='none')

    def row_loss(r, reduce=True):
        ids = torch.tensor(r['input_ids'], device='cuda').unsqueeze(0)
        if r.get('tree'):
            pos, masks = tree_inputs(r, window, 'cuda', additive)
            hidden = lm(input_ids=ids, attention_mask=masks, position_ids=pos[None]).last_hidden_state[0]
        else:
            hidden = lm(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state[0]
        src, tgt = loss_targets(r)
        h = hidden[torch.tensor(src, device='cuda')]
        labels = ids[0, torch.tensor(tgt, device='cuda')]
        per = torch.cat([torch.utils.checkpoint.checkpoint(chunk_loss, h[s:s + chunk], labels[s:s + chunk], use_reentrant=False)
                         for s in range(0, h.shape[0], chunk)])
        if not reduce:
            return per
        return per.sum() / max(1, per.numel()), per.numel()
    return row_loss


def format_check(rows, specials, tok=None) -> dict:
    """Count how labelled spans end.  A served tool-call turn ends `<tool_call|><|tool_response>`; `<turn|>` right
    after `<tool_call|>` never occurs at serving time, so any such pair means the rows were built wrongly.  With `tok`,
    also count labelled spans whose decoded text carries stray channel markup (see stray_marker)."""
    tc_end, eot, tr = specials['<tool_call|>'], specials['<turn|>'], specials['<|tool_response>']
    out = {'spans_ending_tool_response': 0, 'spans_ending_turn_end': 0, 'spans_ending_other': 0, 'tool_call_then_turn_end': 0,
           'spans_with_stray_marker': 0}
    for r in rows:
        ids = r['input_ids']
        out['tool_call_then_turn_end'] += sum(1 for i in range(len(ids) - 1) if ids[i] == tc_end and ids[i + 1] == eot)
        for s_, e in r['spans']:
            if tok is not None and stray_marker(tok.decode(ids[s_:e], skip_special_tokens=False)):
                out['spans_with_stray_marker'] += 1
            last = ids[e - 1]
            key = 'spans_ending_tool_response' if last == tr else 'spans_ending_turn_end' if last == eot else 'spans_ending_other'
            out[key] += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sft', required=True)
    ap.add_argument('--base', required=True, help='local dir of the W4A16 checkpoint (compressed-tensors)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--r', type=int, default=16)
    ap.add_argument('--alpha', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--epochs', type=float, default=2)
    ap.add_argument('--max-len', type=int, default=16384)
    ap.add_argument('--accum', type=int, default=16, help='rows per optimiser step (micro-batch is 1 row)')
    ap.add_argument('--warmup', type=float, default=0.03)
    ap.add_argument('--eval-frac', type=float, default=0.05)
    ap.add_argument('--eval-tasks', type=int, default=0,
                    help='hold back every row of N whole tasks instead of --eval-frac random rows (rows of one episode '
                         'share their prompts, so a row split leaks); needs rows with a task field')
    ap.add_argument('--eval-every', type=int, default=0, help='held-back loss every N optimiser steps (0: before and after only)')
    ap.add_argument('--chunk', type=int, default=2048, help='tokens per lm_head/loss chunk')
    ap.add_argument('--limit', type=int, default=0, help='use only the first N rows (smoke test)')
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--save-every', type=int, default=50)
    ap.add_argument('--dry-run', action='store_true', help='tokenise and report, load no model')
    ap.add_argument('--per-turn', action='store_true', help='one row per assistant turn instead of one per episode')
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, AutoModelForImageTextToText
    from transformers.utils.quantization_config import CompressedTensorsConfig

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.base)
    rows = load_rows(Path(a.sft), a.max_len, tok, a.limit, a.per_turn)
    random.shuffle(rows)
    eval_tasks = []
    if a.eval_tasks:
        tasks = sorted({r.get('task') for r in rows})
        if None in tasks:
            raise SystemExit('--eval-tasks needs a task field on every row')
        eval_tasks = sorted(random.Random(a.seed).sample(tasks, min(a.eval_tasks, len(tasks) - 1)))
        held = set(eval_tasks)
        eval_rows, train_rows = [r for r in rows if r['task'] in held], [r for r in rows if r['task'] not in held]
        (out / 'eval_tasks.txt').write_text('\n'.join(eval_tasks) + '\n')
        print(f'held back {len(eval_tasks)} of {len(tasks)} tasks (list in {out}/eval_tasks.txt)', flush=True)
    else:
        n_eval = max(1, int(len(rows) * a.eval_frac)) if len(rows) > 20 else 0
        eval_rows, train_rows = rows[:n_eval], rows[n_eval:]
    n_tokens = sum(len(r['input_ids']) for r in train_rows)
    print(f'rows: {len(train_rows)} train, {len(eval_rows)} eval; {n_tokens / 1e6:.1f}M tokens; '
          f'median row {sorted(len(r["input_ids"]) for r in rows)[len(rows) // 2] if rows else 0} tokens', flush=True)

    specials = {t: tok.convert_tokens_to_ids(t) for t in ('<bos>', '<turn|>', '<|turn>', '<|tool_call>', '<tool_call|>', '<|tool_response>', '<|channel>', '<channel|>', '<|think|>')}
    print('special token ids:', specials, 'unk:', tok.unk_token_id, flush=True)
    fmt = format_check(rows, specials, tok)
    print('turn-end format:', fmt, flush=True)
    if fmt['tool_call_then_turn_end']:
        raise SystemExit('format error: <turn|> follows <tool_call|>; the served template never renders that')
    if fmt['spans_with_stray_marker']:
        raise SystemExit('format error: a labelled thought carries channel markup as text (stray marker)')
    if a.dry_run:
        lens = sorted(len(r['input_ids']) for r in rows)
        lab = [sum(e - s_ for s_, e in r['spans']) for r in rows]
        print(json.dumps({'rows': len(rows), 'tokens': sum(lens), 'labelled_tokens': sum(lab), 'row_tokens_p50': lens[len(lens) // 2] if lens else 0,
                          'row_tokens_max': lens[-1] if lens else 0, 'spans_per_row_p50': sorted(len(r['spans']) for r in rows)[len(rows) // 2] if rows else 0,
                          'special_ok': all(v not in (None, tok.unk_token_id) for v in specials.values()), 'turn_end_format': fmt}, indent=1))
        return 0
    print('loading base (dequantised to bf16)...', flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        a.base, dtype=torch.bfloat16, device_map='cuda',
        quantization_config=CompressedTensorsConfig(run_compressed=False))
    model.config.use_cache = False
    cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.0, bias='none', task_type='CAUSAL_LM',
                     target_modules=r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)')
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    lm = model.base_model.model.model.language_model
    head = model.base_model.model.lm_head
    softcap = getattr(model.base_model.model.config.get_text_config(), 'final_logit_softcapping', None)

    text_cfg = model.base_model.model.config.get_text_config()
    attn_impl = getattr(text_cfg, '_attn_implementation', None) or getattr(model.config, '_attn_implementation', None)
    print('attention implementation:', attn_impl, 'sliding window:', text_cfg.sliding_window, flush=True)
    row_loss = make_row_loss(lm, head, softcap, a.chunk, text_cfg.sliding_window, attn_impl == 'eager')

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train_rows) / a.accum)
    total_steps = a.max_steps or math.ceil(steps_per_epoch * a.epochs)
    warm = max(1, int(total_steps * a.warmup))

    def lr_at(step):
        if step < warm:
            return a.lr * (step + 1) / warm
        prog = (step - warm) / max(1, total_steps - warm)
        return a.lr * 0.5 * (1 + math.cos(math.pi * prog))

    def evaluate():
        if not eval_rows:
            return None
        model.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for r in eval_rows:
                l, c = row_loss(r)
                tot += l.item() * c
                cnt += c
        model.train()
        return tot / max(1, cnt)

    history, evals = [], []
    model.train()
    step, seen, run_loss, run_n, epoch = 0, 0, 0.0, 0, 0
    ev0 = evaluate()
    print(f'eval loss before training: {ev0}', flush=True)
    evals.append({'step': 0, 'eval_loss': ev0})
    order = list(range(len(train_rows)))
    while step < total_steps:
        if epoch:  # a full pass ended: keep that adapter for the paired eval
            model.save_pretrained(str(out / f'epoch{epoch}'))
            print(f'saved {out}/epoch{epoch} at step {step}', flush=True)
        epoch += 1
        random.shuffle(order)
        for i in order:
            loss, _ = row_loss(train_rows[i])
            (loss / a.accum).backward()
            run_loss += loss.item()
            run_n += 1
            seen += 1
            if seen % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                for g in opt.param_groups:
                    g['lr'] = lr_at(step)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0 or step == 1:
                    print(f'step {step}/{total_steps} loss {run_loss / run_n:.4f} lr {lr_at(step):.2e} '
                          f'{(time.time() - t0) / 60:.1f} min', flush=True)
                    history.append({'step': step, 'loss': run_loss / run_n, 'lr': lr_at(step)})
                    run_loss, run_n = 0.0, 0
                if a.eval_every and step % a.eval_every == 0 and step < total_steps:
                    ev = evaluate()
                    evals.append({'step': step, 'eval_loss': ev})
                    print(f'step {step} eval loss {ev}', flush=True)
                if step % a.save_every == 0:
                    model.save_pretrained(str(out))
                if step >= total_steps:
                    break
    ev1 = evaluate()
    print(f'eval loss after training: {ev1}', flush=True)
    evals.append({'step': step, 'eval_loss': ev1})
    model.save_pretrained(str(out))

    # checks: key names, coverage, size
    from safetensors import safe_open
    st = out / 'adapter_model.safetensors'
    with safe_open(str(st), 'pt') as f:
        keys = list(f.keys())
    bad = [k for k in keys if '.language_model.' not in k]
    pairs = len({re.sub(r'\.lora_[AB]\.weight$', '', k) for k in keys})
    report = {
        'base': a.base, 'rows_train': len(train_rows), 'rows_eval': len(eval_rows), 'tokens_train': n_tokens,
        'r': a.r, 'alpha': a.alpha, 'lr': a.lr, 'epochs': a.epochs, 'accum': a.accum, 'max_len': a.max_len,
        'steps': step, 'eval_loss_before': ev0, 'eval_loss_after': ev1, 'evals': evals, 'eval_tasks': eval_tasks, 'history': history,
        'adapter_bytes': st.stat().st_size, 'tensor_count': len(keys), 'module_pairs': pairs,
        'keys_without_language_model_prefix': len(bad), 'sample_key': keys[0] if keys else None,
        'sft_sha256': hashlib.sha256(Path(a.sft).read_bytes()).hexdigest()[:16],
        'minutes': round((time.time() - t0) / 60, 1),
    }
    (out / 'train_report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != 'history'}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
