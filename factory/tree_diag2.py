#!/usr/bin/env python
"""Which attention path gives the right LoRA gradients? (SFT round 3, 16 Nov, follows tree_diag.py.)

tree_diag.py: identical runs agree (gradient difference 1-2%), but one row through the plain path (attention_mask of
ones) and the same row as a one-branch tree (explicit boolean masks + position_ids) differ by 89% in gradient and 3% in
loss, and a whole episode as a tree has gradient norm 255 against 820 as separate rows. The eager run died (memory).

Here on short inputs, so every backend fits: the first two calls of one episode, as two separate rows and as a
two-branch mini tree. Each layout runs under the default SDPA dispatch and under each forced SDPA backend
(MATH, EFFICIENT_ATTENTION, FLASH_ATTENTION, CUDNN_ATTENTION; a backend that cannot run is recorded as an error),
then with eager attention. Reference = separate rows with the MATH backend (plain PyTorch matmul + softmax).
Reported per run: summed loss, gradient norm, and relative difference and float64 cosine against the reference.

Usage: python tree_diag2.py --sep rows.jsonl --tree rows_tree.jsonl --base <model> --out diag2.json
"""
import argparse, contextlib, json, time
from collections import defaultdict
from pathlib import Path

from train_lora import load_rows, make_row_loss


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sep', required=True)
    ap.add_argument('--tree', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--chunk', type=int, default=2048)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='tree_diag2.json')
    a = ap.parse_args()

    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText
    from transformers.utils.quantization_config import CompressedTensorsConfig
    torch.manual_seed(a.seed)

    sep, tree = defaultdict(list), defaultdict(list)
    for r in load_rows(Path(a.sep), 10 ** 9, None):
        sep[(r['task'], str(r.get('seed')))].append(r)
    for r in load_rows(Path(a.tree), 10 ** 9, None):
        tree[(r['task'], str(r.get('seed')))].append(r)
    # the episode whose first tree has the shortest first-two-calls prefix
    best = None
    for k, ts in tree.items():
        t = ts[0]
        tb = [b for b in t['branches'] if b[2]]
        if k not in sep or len(tb) < 2:
            continue
        (s0, n0, _), (s1, n1, _) = tb[:2]
        rows = sorted(sep[k], key=lambda r: r['spans'][0][0])[:2]
        if [r['spans'][0][0] for r in rows] != [s0, s1]:
            continue
        size = s1 + n0 + n1
        if best is None or size < best[0]:
            best = (size, k, t, rows, (s0, n0), (s1, n1))
    size, k, t, rows, (s0, n0), (s1, n1) = best
    # branch tokens from the separate rows (exact by construction)
    g0 =rows[0]['input_ids'][s0:s0 + n0]; g1 = rows[1]['input_ids'][s1:s1 + n1]
    mini = {'input_ids': rows[1]['input_ids'][:s1] + g0 + g1, 'tree': True, 'trunk_len': s1,
            'branches': [(s0, n0, True), (s1, n1, True)], 'spans': []}
    assert rows[1]['input_ids'][:s0] == rows[0]['input_ids'][:s0]
    print('episode', k, 'rows', [len(r['input_ids']) for r in rows], 'mini tree', len(mini['input_ids']), flush=True)

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(a.base, dtype=torch.bfloat16, device_map='cuda',
                                                        quantization_config=CompressedTensorsConfig(run_compressed=False))
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=8, lora_dropout=0.0, bias='none', task_type='CAUSAL_LM',
                                             target_modules=r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'))
    g = torch.Generator(device='cuda').manual_seed(a.seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if 'lora_B' in n:
                p.copy_(torch.randn(p.shape, generator=g, device='cuda', dtype=torch.float32).mul_(0.01).to(p.dtype))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.train()
    lm = model.base_model.model.model.language_model
    head = model.base_model.model.lm_head
    cfg = model.base_model.model.config.get_text_config()
    softcap = getattr(cfg, 'final_logit_softcapping', None)
    print(f'model ready in {(time.time() - t0) / 60:.1f} min; attention {cfg._attn_implementation}', flush=True)
    params = [p for p in model.parameters() if p.requires_grad]

    def run(rs, row_loss, backends=None):
        model.zero_grad(set_to_none=True)
        tot = 0.0
        ctx = sdpa_kernel(backends) if backends else contextlib.nullcontext()
        with ctx:  # forward and backward (checkpoint recompute) under the same backend
            for r in rs:
                per = row_loss(r, reduce=False)
                per.sum().backward()
                tot += float(per.detach().float().sum())
        v = torch.cat([p.grad.detach().double().flatten() for p in params if p.grad is not None]).cpu()
        model.zero_grad(set_to_none=True)
        return tot, v

    rep = {'episode': list(k), 'rows': [len(r['input_ids']) for r in rows], 'mini_tree': len(mini['input_ids']), 'runs': {}}
    ref = None

    def log(name, f):
        nonlocal ref
        try:
            loss, v = f()
        except Exception as e:
            rep['runs'][name] = {'error': f'{type(e).__name__}: {str(e)[:200]}'}
            print(name, rep['runs'][name], flush=True)
            torch.cuda.empty_cache()
            return
        if ref is None:
            ref = (loss, v)
        d = {'loss': loss, 'norm': float(v.norm()), 'rel_vs_ref': float((v - ref[1]).norm() / ref[1].norm()),
             'cos_vs_ref': float(v @ ref[1] / (v.norm() * ref[1].norm())), 'loss_vs_ref': loss - ref[0]}
        rep['runs'][name] = d
        print(name, json.dumps(d), flush=True)
        torch.cuda.empty_cache()

    sdpa = make_row_loss(lm, head, softcap, a.chunk, cfg.sliding_window, False)
    B = {'math': [SDPBackend.MATH], 'efficient': [SDPBackend.EFFICIENT_ATTENTION], 'flash': [SDPBackend.FLASH_ATTENTION],
         'cudnn': [SDPBackend.CUDNN_ATTENTION]}
    log('sep_math', lambda: run(rows, sdpa, B['math']))       # reference
    log('sep_math_again', lambda: run(rows, sdpa, B['math']))
    log('tree_math', lambda: run([mini], sdpa, B['math']))
    log('sep_default', lambda: run(rows, sdpa))
    log('tree_default', lambda: run([mini], sdpa))
    for name in ('efficient', 'flash', 'cudnn'):
        log(f'sep_{name}', lambda: run(rows, sdpa, B[name]))
        log(f'tree_{name}', lambda: run([mini], sdpa, B[name]))
    try:
        model.set_attn_implementation('eager')
    except Exception as e:
        print('set_attn_implementation failed:', e, flush=True)
        for c in (model.config, model.base_model.model.config, cfg):
            c._attn_implementation = 'eager'
    print('attention now', cfg._attn_implementation, flush=True)
    eager = make_row_loss(lm, head, softcap, a.chunk, cfg.sliding_window, True)
    log('sep_eager', lambda: run(rows, eager))
    log('tree_eager', lambda: run([mini], eager))
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print('done', flush=True)


if __name__ == '__main__':
    main()
