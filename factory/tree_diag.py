#!/usr/bin/env python
"""Diagnose tree_equiv.py's gradient failure (SFT round 3, 16 Nov).

tree_equiv found the losses of tree rows and separate rows equal (episode totals within 0.25%) but the LoRA gradients
far apart (cosine 0.18 / 0.76 / 0.19). Two explanations:
  noise   the bf16 backward is that noisy even for identical inputs, so cosine > 0.999 was the wrong bar
  kernel  SDPA's backward with an explicit boolean mask computes wrong gradients
On one episode (all trees <= --max-tree-tokens), with the same LoRA weights throughout:
  1 noise floor   separate rows twice, tree rows twice (SDPA): gradient cosine of identical runs
  2 one row       one separate row via the plain path and as a one-branch tree, with gradients (SDPA)
  3 tree vs sep   SDPA again, with the cosine split by layer type (sliding / full) and by module
  4 eager         separate rows and tree rows with eager attention (additive masks), and eager vs SDPA separate rows
Reading: if 1 is near 1 and 4's tree-vs-sep is near 1, SDPA's masked backward is at fault (train trees with eager);
if 1 is already far from 1, the bar was wrong and the layouts agree as well as identical runs do.

Usage (GPU, training image): python tree_diag.py --sep rows.jsonl --tree rows_tree.jsonl --base <model> --out diag.json
"""
import argparse, json, re, time
from collections import defaultdict
from pathlib import Path

from train_lora import load_rows, make_row_loss


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sep', required=True)
    ap.add_argument('--tree', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--max-tree-tokens', type=int, default=9000)
    ap.add_argument('--chunk', type=int, default=2048)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='tree_diag.json')
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText
    from transformers.utils.quantization_config import CompressedTensorsConfig
    torch.manual_seed(a.seed)

    sep, tree = defaultdict(list), defaultdict(list)
    for r in load_rows(Path(a.sep), 10 ** 9, None):
        sep[(r['task'], str(r.get('seed')))].append(r)
    for r in load_rows(Path(a.tree), 10 ** 9, None):
        tree[(r['task'], str(r.get('seed')))].append(r)
    cands = [k for k in tree if k in sep and all(len(t['input_ids']) <= a.max_tree_tokens for t in tree[k])]
    cands.sort(key=lambda k: -sum(len(t['input_ids']) for t in tree[k]))
    k = cands[0]
    print('episode', k, 'trees', [len(t['input_ids']) for t in tree[k]], 'rows', len(sep[k]), flush=True)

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
    print(f'model ready in {(time.time() - t0) / 60:.1f} min; attention {cfg._attn_implementation}; '
          f'dropout {getattr(cfg, "attention_dropout", None)}', flush=True)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    layer_types = cfg.layer_types

    def group_of(n):
        m = re.search(r'layers\.(\d+)\..*?(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)', n)
        return layer_types[int(m.group(1))].split('_')[0], m.group(2)

    def run(rows, row_loss):
        model.zero_grad(set_to_none=True)
        tot = 0.0
        for r in rows:
            per = row_loss(r, reduce=False)
            per.sum().backward()
            tot += float(per.detach().float().sum())
        gs = {n: p.grad.detach().float().flatten().cpu() for n, p in named if p.grad is not None}
        model.zero_grad(set_to_none=True)
        return tot, gs

    def cos(g1, g2, keys=None):
        keys = keys or sorted(g1)
        v1 = torch.cat([g1[n] for n in keys]); v2 = torch.cat([g2[n] for n in keys])
        return {'cos': float(F.cosine_similarity(v1, v2, dim=0)), 'rel': float((v1 - v2).norm() / v1.norm()),
                'norm1': float(v1.norm()), 'norm2': float(v2.norm())}

    def split(g1, g2):
        by = defaultdict(list)
        for n in g1:
            lt, mod = group_of(n)
            by[f'layer:{lt}'].append(n); by[f'module:{mod}'].append(n)
        return {grp: round(cos(g1, g2, ns)['cos'], 4) for grp, ns in sorted(by.items())}

    rep = {'episode': list(k)}
    sdpa = make_row_loss(lm, head, softcap, a.chunk, cfg.sliding_window, False)

    def log(name, d):
        rep[name] = d
        print(name, json.dumps(d), flush=True)

    # 1 noise floor
    ls1, gs1 = run(sep[k], sdpa); ls2, gs2 = run(sep[k], sdpa)
    log('1_sep_vs_sep_sdpa', {**cos(gs1, gs2), 'loss1': ls1, 'loss2': ls2})
    lt1, gt1 = run(tree[k], sdpa); lt2, gt2 = run(tree[k], sdpa)
    log('1_tree_vs_tree_sdpa', {**cos(gt1, gt2), 'loss1': lt1, 'loss2': lt2})
    # 2 one row, plain vs one-branch tree
    r = sep[k][len(sep[k]) // 2]
    s0, e0 = r['spans'][0]
    as_tree = {'input_ids': r['input_ids'], 'spans': [(s0, e0)], 'tree': True, 'trunk_len': s0, 'branches': [(s0, e0 - s0, True)]}
    lp, gp = run([r], sdpa); lq, gq = run([as_tree], sdpa)
    log('2_row_plain_vs_onebranch_sdpa', {**cos(gp, gq), 'loss1': lp, 'loss2': lq, 'row_tokens': len(r['input_ids'])})
    # 3 tree vs sep, split
    log('3_sep_vs_tree_sdpa', {**cos(gs1, gt1), 'loss_sep': ls1, 'loss_tree': lt1, 'split': split(gs1, gt1)})
    # 4 eager
    try:
        model.set_attn_implementation('eager')
    except Exception as e:
        print('set_attn_implementation failed:', e, flush=True)
        for c in (model.config, model.base_model.model.config, cfg):
            c._attn_implementation = 'eager'
    print('attention now', cfg._attn_implementation, flush=True)
    eager = make_row_loss(lm, head, softcap, a.chunk, cfg.sliding_window, True)
    le, ge = run(sep[k], eager)
    log('4_sep_eager_vs_sep_sdpa', {**cos(gs1, ge), 'loss_sdpa': ls1, 'loss_eager': le})
    lte, gte = run(tree[k], eager)
    log('4_sep_vs_tree_eager', {**cos(ge, gte), 'loss_sep': le, 'loss_tree': lte, 'split': split(ge, gte)})
    log('4_tree_eager_vs_sep_sdpa', cos(gs1, gte))
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print('done', flush=True)


if __name__ == '__main__':
    main()
