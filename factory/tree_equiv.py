#!/usr/bin/env python
"""Equivalence test: trunk-plus-branches rows against separate rows (SFT round 3).

build_sft_ids.py writes every episode twice: rows.jsonl (one row per model call: served prompt + reply) and
rows_tree.jsonl (one trunk per run of calls, each reply a branch that sees only its own prompt). Training on the
tree layout is only allowed if it gives the same losses and the same gradients as the separate rows.

For each chosen episode, with the same model and the same LoRA weights (B initialised at random so the adapter
changes activations and both A and B get gradients):
  losses     per-token loss of every reply, separate rows vs tree branches
  gradients  LoRA gradient of the summed loss over the episode, both layouts (relative difference and cosine)
Two controls:
  floor      one separate row computed by both code paths (plain causal mask, and as a one-branch tree with explicit
             masks): the difference bf16 kernels make on their own
  negative   the first tree with every branch start moved back one token: a deliberate mask and position bug that
             the test has to catch

Pass: every reply's loss and the gradients agree with the separate rows about as closely as the floor does, and
the negative control differs by far more.

Usage (GPU, inside the training image):
  python factory/tree_equiv.py --sep data/sft/rows.jsonl --tree data/sft/rows_tree.jsonl \
      --base models/gemma-4-31b-it-qat-w4a16-ct --episodes 3 --max-tree-tokens 14000 --out tree_equiv.json
"""
import argparse, json, time
from collections import defaultdict
from pathlib import Path

from train_lora import load_rows, make_row_loss


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sep', required=True)
    ap.add_argument('--tree', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--episodes', type=int, default=3)
    ap.add_argument('--max-tree-tokens', type=int, default=14000, help='skip episodes with a tree row longer than this (memory)')
    ap.add_argument('--chunk', type=int, default=2048)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='tree_equiv.json')
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText
    from transformers.utils.quantization_config import CompressedTensorsConfig
    torch.manual_seed(a.seed)

    sep, tree = defaultdict(list), defaultdict(list)
    for r in load_rows(Path(a.sep), 10 ** 9, None):
        sep[(r['task'], str(r.get('seed')))].append(r)
    for r in load_rows(Path(a.tree), 10 ** 9, None):
        tree[(r['task'], str(r.get('seed')))].append(r)
    # episodes whose tree rows all fit; prefer ones with two trunks (a compaction) first
    cands = [k for k in tree if k in sep and all(len(t['input_ids']) <= a.max_tree_tokens for t in tree[k])]
    cands.sort(key=lambda k: (-len(tree[k]), sum(len(t['input_ids']) for t in tree[k])))
    chosen = cands[:a.episodes]
    print('episodes:', [(k, len(tree[k]), [len(t['input_ids']) for t in tree[k]], len(sep[k])) for k in chosen], flush=True)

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
    impl = getattr(cfg, '_attn_implementation', None) or getattr(model.config, '_attn_implementation', None)
    print(f'model ready in {(time.time() - t0) / 60:.1f} min; attention {impl}; sliding window {cfg.sliding_window}', flush=True)
    row_loss = make_row_loss(lm, head, getattr(cfg, 'final_logit_softcapping', None), a.chunk, cfg.sliding_window, impl == 'eager')
    params = [p for p in model.parameters() if p.requires_grad]

    def grads():
        v = torch.cat([p.grad.detach().float().flatten() for p in params if p.grad is not None]).cpu()
        model.zero_grad(set_to_none=True)
        return v

    def branch_losses(r, per):
        out, i = {}, 0
        for start, n, train in r['branches']:
            if train:
                out[start] = per[i:i + n]
                i += n
        return out

    report = {'episodes': []}
    for k in chosen:
        model.zero_grad(set_to_none=True)
        ls = {}
        for r in sep[k]:
            per = row_loss(r, reduce=False)
            per.sum().backward()
            ls[r['spans'][0][0]] = per.detach().float().cpu()
        gs = grads()
        lt = {}
        for r in tree[k]:
            per = row_loss(r, reduce=False)
            per.sum().backward()
            lt.update({s: v.detach().float().cpu() for s, v in branch_losses(r, per).items()})
        gt = grads()
        common = sorted(set(ls) & set(lt))
        tok_diff = max(float((ls[s] - lt[s]).abs().max()) for s in common)
        sum_rel = max(float(abs(ls[s].sum() - lt[s].sum()) / max(1e-6, float(ls[s].sum()))) for s in common)
        ep = {'task': k[0], 'seed': k[1], 'replies': len(common), 'missing': sorted(set(ls) ^ set(lt)),
              'trees': len(tree[k]), 'tree_tokens': sum(len(t['input_ids']) for t in tree[k]),
              'row_tokens': sum(len(r['input_ids']) for r in sep[k]),
              'max_token_loss_diff': tok_diff, 'max_reply_loss_rel_diff': sum_rel,
              'loss_sep': float(sum(v.sum() for v in ls.values())), 'loss_tree': float(sum(v.sum() for v in lt.values())),
              'grad_rel_diff': float((gt - gs).norm() / gs.norm()), 'grad_cosine': float(torch.nn.functional.cosine_similarity(gt, gs, dim=0))}
        report['episodes'].append(ep)
        print(json.dumps(ep), flush=True)

    # floor: one separate row through both code paths
    k = chosen[0]
    r = sep[k][len(sep[k]) // 2]
    s0, e0 = r['spans'][0]
    as_tree = {'input_ids': r['input_ids'], 'spans': [(s0, e0)], 'tree': True, 'trunk_len': s0, 'branches': [(s0, e0 - s0, True)]}
    with torch.no_grad():
        p1, p2 = row_loss(r, reduce=False).float().cpu(), row_loss(as_tree, reduce=False).float().cpu()
    report['floor'] = {'max_token_loss_diff': float((p1 - p2).abs().max()), 'reply_loss_rel_diff': float(abs(p1.sum() - p2.sum()) / p1.sum())}
    # negative control: every branch start one token early
    t = tree[k][0]
    bad = dict(t, branches=[(s - 1, n, tr) for s, n, tr in t['branches']])
    with torch.no_grad():
        good, wrong = row_loss(t, reduce=False).float().cpu(), row_loss(bad, reduce=False).float().cpu()
    report['negative'] = {'max_token_loss_diff': float((good - wrong).abs().max()), 'loss_rel_diff': float(abs(good.sum() - wrong.sum()) / good.sum())}
    worst = max(e['max_reply_loss_rel_diff'] for e in report['episodes'])
    report['verdict'] = ('PASS' if worst <= max(5 * report['floor']['reply_loss_rel_diff'], 2e-3)
                         and all(e['grad_cosine'] > 0.999 for e in report['episodes'])
                         and report['negative']['loss_rel_diff'] > 10 * max(worst, 1e-4) else 'FAIL')
    print(json.dumps({k: v for k, v in report.items() if k != 'episodes'}, indent=1), flush=True)
    Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
