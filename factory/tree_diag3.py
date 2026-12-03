#!/usr/bin/env python
"""Which LoRA gradients are right? A finite-difference check (SFT round 3, 16 Nov, follows tree_diag2.py).

tree_diag2.py on two short rows: every attention path gives a different gradient (MATH, the default EFFICIENT kernel,
eager; separate rows or a mini tree), up to cosine 0.58 between exact methods, and the EFFICIENT kernel with an
explicit tree mask gives a norm 80x larger. Run-to-run agreement says nothing about correctness, so measure it.

For each method m: compute its gradient g_m, take the unit direction d = g_m / |g_m|, and measure the true slope of the
loss along d by central finite differences, (L(theta + eps d) - L(theta - eps d)) / (2 eps), with L computed on the
separate rows under the MATH backend without gradients (LoRA weights are float32, so the step is not lost to bf16).
A correct gradient predicts its own slope: slope ~= |g_m|. The reference MATH gradient's prediction g_ref . d is
reported beside it. Several eps values show where rounding noise (small eps) and curvature (large eps) set in.

Usage: python tree_diag3.py --sep rows.jsonl --tree rows_tree.jsonl --base <model> --out diag3.json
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
    ap.add_argument('--eps', type=float, nargs='+', default=[1e-3, 3e-3, 1e-2])
    ap.add_argument('--out', default='tree_diag3.json')
    ap.add_argument('--whole', type=int, default=0,
                    help='use a whole episode (largest whose trees all fit in N tokens) instead of the first two calls')
    ap.add_argument('--methods', nargs='+', default=['sep_math', 'sep_efficient', 'tree_math', 'tree_efficient', 'sep_eager', 'tree_eager'])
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
    best = None  # same choice as tree_diag2: the shortest first-two-calls prefix
    for k, ts in tree.items():
        tb = [b for b in ts[0]['branches'] if b[2]]
        if k not in sep or len(tb) < 2:
            continue
        (s0, n0, _), (s1, n1, _) = tb[:2]
        rows = sorted(sep[k], key=lambda r: r['spans'][0][0])[:2]
        if [r['spans'][0][0] for r in rows] != [s0, s1]:
            continue
        if best is None or s1 + n0 + n1 < best[0]:
            best = (s1 + n0 + n1, k, rows, (s0, n0), (s1, n1))
    _, k, rows, (s0, n0), (s1, n1) = best
    g0 = rows[0]['input_ids'][s0:s0 + n0]; g1 = rows[1]['input_ids'][s1:s1 + n1]
    mini = {'input_ids': rows[1]['input_ids'][:s1] + g0 + g1, 'tree': True, 'trunk_len': s1,
            'branches': [(s0, n0, True), (s1, n1, True)], 'spans': []}
    trees = [mini]
    if a.whole:  # whole episode: all its separate rows against all its trees
        fit = [k_ for k_ in tree if k_ in sep and all(len(t['input_ids']) <= a.whole for t in tree[k_])]
        k = max(fit, key=lambda k_: sum(len(t['input_ids']) for t in tree[k_]))
        rows, trees = sep[k], tree[k]
    print('episode', k, 'rows', [len(r['input_ids']) for r in rows], 'trees', [len(t['input_ids']) for t in trees], flush=True)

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
    params = [p for p in model.parameters() if p.requires_grad]
    print(f'model ready in {(time.time() - t0) / 60:.1f} min; lora dtypes {sorted({str(p.dtype) for p in params})}', flush=True)
    MATH = [SDPBackend.MATH]

    def grad(rs, row_loss, backends):
        model.zero_grad(set_to_none=True)
        with (sdpa_kernel(backends) if backends else contextlib.nullcontext()):
            for r in rs:
                row_loss(r, reduce=False).sum().backward()
        v = [p.grad.detach().float().clone() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32) for p in params]
        model.zero_grad(set_to_none=True)
        return v

    def loss_at(row_loss):
        with torch.no_grad(), sdpa_kernel(MATH):
            return sum(float(row_loss(r, reduce=False).double().sum()) for r in rows)

    def shift(d, s):
        with torch.no_grad():
            for p, x in zip(params, d):
                p.add_(x.to(p.dtype), alpha=s)

    def dot(u, v):
        return sum(float((x.double() * y.double()).sum()) for x, y in zip(u, v))

    sdpa = make_row_loss(lm, head, softcap, a.chunk, cfg.sliding_window, False)
    grads = {}
    EFF = [SDPBackend.EFFICIENT_ATTENTION]
    for name, (rs, backends) in {'sep_math': (rows, MATH), 'sep_efficient': (rows, EFF),
                                 'tree_math': (trees, MATH), 'tree_efficient': (trees, EFF)}.items():
        if name in a.methods:
            grads[name] = grad(rs, sdpa, backends)
            print('gradient', name, 'done', flush=True)
    if {'sep_eager', 'tree_eager'} & set(a.methods):
        try:
            model.set_attn_implementation('eager')
            eager = make_row_loss(lm, head, softcap, a.chunk, cfg.sliding_window, True)
            for name, rs in (('sep_eager', rows), ('tree_eager', trees)):
                if name in a.methods:
                    grads[name] = grad(rs, eager, None)
                    print('gradient', name, 'done', flush=True)
            model.set_attn_implementation('sdpa')
        except Exception as e:
            print('eager failed:', type(e).__name__, str(e)[:200], flush=True)
    print('attention for finite differences:', cfg._attn_implementation, flush=True)

    L0 = loss_at(sdpa)
    ref = grads.get('sep_math') or next(iter(grads.values()))
    rep = {'episode': list(k), 'loss0': L0, 'eps': a.eps, 'methods': {}}
    print('loss0', L0, flush=True)
    for name, gm in grads.items():
        norm = dot(gm, gm) ** 0.5
        d = [x / norm for x in gm]
        slopes = {}
        for eps in a.eps:
            shift(d, eps); lp = loss_at(sdpa)
            shift(d, -2 * eps); lm_ = loss_at(sdpa)
            shift(d, eps)
            slopes[str(eps)] = (lp - lm_) / (2 * eps)
        rep['methods'][name] = {'norm': norm, 'ref_predicts': dot(ref, d), 'fd_slope': slopes}
        print(name, json.dumps(rep['methods'][name]), flush=True)
    rep['loss0_after'] = loss_at(sdpa)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print('done; loss after all shifts', rep['loss0_after'], flush=True)


if __name__ == '__main__':
    main()
