"""Does vLLM apply our Gemma 4 31B LoRA adapters fully?  vLLM-vs-PEFT fidelity test for the GPU pod.

AE Studio's gemma-4-31B-it-GRPO-math-lora card (2026) reports that vLLM 0.28 runtime LoRA recovers only ~75-80% of
a Gemma 4 adapter's effect, mostly in the attention projections.  The scorer serves base + adapter through vLLM
0.19.1 runtime LoRA (no merging possible), and GRPO samples through the same path, so an under-applied adapter would
both weaken any gain at scoring time and grow the sampler/trainer mismatch as training moves the adapter.

Method: real agent turns from a GRPO rollout (exact prompt + reply token ids) are scored token by token four ways,
vLLM base / vLLM adapter (offline engine, prompt log-probs, W4A16 Marlin, TP1) and PEFT base / PEFT adapter (the
trainer's path: W4A16 dequantised to bf16).  Per reply token, dv = vA - vB and dp = pA - pB; the fidelity is the
slope of dv on dp through the origin (1 = full effect, ~0.75 = the AE finding).  Kernel noise between the two paths
is independent of dp, so it widens the slope's spread without biasing it; the x4 adapter (lora_B scaled by 4)
raises the signal and checks linearity, attn/mlp-only copies say where any shortfall sits.

Phases, each its own process (the 31B does not fit twice in 96 GB):
  prepare  (train venv)  pick turns, write derived adapters          -> OUT/seqs.jsonl, OUT/adapters/
  vllm     (policy venv) offline vLLM prompt log-probs, no server    -> OUT/vllm.jsonl
  peft     (train venv)  PEFT log-probs                              -> OUT/peft.jsonl
  report   (any python)  slopes and mismatch                         -> OUT/report.md, OUT/report.json
run_fidelity.sh chains them after the 31B pilot and restores the serving vLLM afterwards.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import shutil
import time
from pathlib import Path

MODEL_DIR = "/opt/policy/models/gemma-4-31b-it-qat-w4a16-ct"
SFT_ADAPTER = Path("/workspace/adapters/r3-e2")   # SFT round 3, r16/a8, all seven projections, 152 steps at 1e-4


def adapters(out: Path) -> dict:
    return json.loads((out / "adapters.json").read_text())


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


# ---------------------------------------------------------------- prepare

def prepare(a):
    import torch
    from safetensors.torch import load_file, save_file

    out = Path(a.out)
    (out / "adapters").mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    turns = []
    for g in sorted(Path(a.run).glob("rollouts/step000/s*/*/llm_calls.jsonl.gz")):
        with gzip.open(g, "rt") as f:
            for line in f:
                r = json.loads(line)
                p, c = r.get("prompt_token_ids"), r.get("token_ids")
                if r.get("tools_sha") and p and c and len(c) >= a.min_reply and len(p) + len(c) <= a.max_len:
                    turns.append({"src": f"{g.parent.parent.name}/{g.parent.name}", "prompt_ids": p, "completion_ids": c})
    picked = rng.sample(turns, min(a.n, len(turns)))
    with open(out / "seqs.jsonl", "w") as f:
        for i, t in enumerate(picked):
            f.write(json.dumps({"i": i, **t}) + "\n")
    print(f"{len(picked)} turns of {len(turns)} eligible, {sum(len(t['completion_ids']) for t in picked)} reply tokens")

    sd = load_file(str(SFT_ADAPTER / "adapter_model.safetensors"))
    cfg = json.loads((Path(a.model) / "config.json").read_text())
    full = {i for i, t in enumerate(cfg.get("text_config", cfg)["layer_types"]) if t == "full_attention"}
    layer = lambda k: int(k.split(".layers.")[1].split(".")[0])  # noqa: E731
    # the 10 global layers have k_eq_v (no v_proj, values = keys) and 512-wide heads: the likeliest place for a
    # serving-side LoRA mapping to differ from PEFT's
    variants = {"attn": lambda k: "self_attn" in k, "mlp": lambda k: ".mlp." in k, "x4": lambda k: True,
                "attn_global": lambda k: "self_attn" in k and layer(k) in full,
                "attn_local": lambda k: "self_attn" in k and layer(k) not in full}
    for name, keep in variants.items():
        d = out / "adapters" / f"r3e2_{name}"
        d.mkdir(exist_ok=True)
        shutil.copyfile(SFT_ADAPTER / "adapter_config.json", d / "adapter_config.json")  # volume refuses chmod
        new = {}
        for k, v in sd.items():
            if "lora_B" in k:
                v = v * 4 if name == "x4" else (v if keep(k) else torch.zeros_like(v))
            new[k] = v.contiguous()
        save_file(new, str(d / "adapter_model.safetensors"))
    ads = {"r3e2": str(SFT_ADAPTER), **{f"r3e2_{n}": str(out / "adapters" / f"r3e2_{n}") for n in variants}}
    steps = sorted(Path(a.run).glob("adapters/step_*"))
    if steps and steps[-1].name != "step_000":   # step_000 is the zero-initialised adapter
        ads["grpo_" + steps[-1].name] = str(steps[-1])
    (out / "adapters.json").write_text(json.dumps(ads, indent=1) + "\n")
    print("adapters:", ", ".join(ads))


# ---------------------------------------------------------------- vllm

def run_vllm(a):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    out = Path(a.out)
    seqs = read_jsonl(out / "seqs.jsonl")
    ads = adapters(out)
    # prompt log-probs materialise [prefill tokens x 262k vocab] in fp32 outside vLLM's memory budget: at 0.85 a
    # 12k-token turn needed 9.6 GiB more than was left (19 Nov), so keep the budget low and the prefill chunks small
    llm = LLM(model=a.model, enable_lora=True, max_lora_rank=16, max_loras=1, max_cpu_loras=len(ads),
              max_model_len=a.max_len + 8, gpu_memory_utilization=0.55, enable_prefix_caching=False,
              enable_chunked_prefill=True, max_num_batched_tokens=2048, max_num_seqs=2)
    sp = SamplingParams(max_tokens=1, temperature=1.0, prompt_logprobs=0)
    prompts = [TokensPrompt(prompt_token_ids=s["prompt_ids"] + s["completion_ids"]) for s in seqs]
    with open(out / "vllm.jsonl", "w") as f:
        for j, name in enumerate([None, *ads]):
            t0 = time.time()
            req = LoRARequest(name, j, ads[name]) if name else None
            res = llm.generate(prompts, sp, lora_request=req, use_tqdm=False)
            for s, r in zip(seqs, res):
                ids, n = s["prompt_ids"] + s["completion_ids"], len(s["prompt_ids"])
                lps = []
                for pos in range(n, len(ids)):
                    e = r.prompt_logprobs[pos][ids[pos]]
                    lps.append(float(getattr(e, "logprob", e)))
                f.write(json.dumps({"i": s["i"], "adapter": name or "base", "lp": lps}) + "\n")
            print(f"vllm {name or 'base'}: {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- peft

def run_peft(a):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, CompressedTensorsConfig

    out = Path(a.out)
    seqs = read_jsonl(out / "seqs.jsonl")
    ads = adapters(out)
    base = AutoModelForImageTextToText.from_pretrained(   # exactly as grpo31b.py loads the policy
        a.model, dtype=torch.bfloat16, device_map="cuda", quantization_config=CompressedTensorsConfig(run_compressed=False))
    names = list(ads)
    model = PeftModel.from_pretrained(base, ads[names[0]], adapter_name=names[0])
    for n in names[1:]:
        model.load_adapter(ads[n], adapter_name=n)
    model.eval()

    @torch.inference_mode()
    def score(s):
        ids = torch.tensor([s["prompt_ids"] + s["completion_ids"]], device="cuda")
        m = len(s["completion_ids"])
        try:
            logits = model(input_ids=ids, logits_to_keep=m + 1).logits[0, :-1]
        except TypeError:
            logits = model(input_ids=ids).logits[0, -m - 1:-1]
        lp = torch.log_softmax(logits.float(), -1)
        return lp.gather(-1, ids[0, -m:, None])[:, 0].tolist()

    with open(out / "peft.jsonl", "w") as f:
        for name in [None, *names]:
            t0 = time.time()
            if name:
                model.set_adapter(name)
            for s in seqs:
                if name:
                    lps = score(s)
                else:
                    with model.disable_adapter():
                        lps = score(s)
                f.write(json.dumps({"i": s["i"], "adapter": name or "base", "lp": lps}) + "\n")
            print(f"peft {name or 'base'}: {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- report

def report(a):
    out = Path(a.out)
    get = {}
    for side in ("vllm", "peft"):
        for r in read_jsonl(out / f"{side}.jsonl"):
            get[(side, r["adapter"], r["i"])] = r["lp"]
    idx = sorted({i for (_, _, i) in get})

    def pairs(name):
        dv, dp, mb, ma, sv, sp = [], [], [], [], [], []
        for i in idx:
            vb, va, pb, pa = (get.get(k) for k in (("vllm", "base", i), ("vllm", name, i), ("peft", "base", i), ("peft", name, i)))
            if not (vb and va and pb and pa) or not len(vb) == len(va) == len(pb) == len(pa):
                continue
            dv += [x - y for x, y in zip(va, vb)]
            dp += [x - y for x, y in zip(pa, pb)]
            mb += [x - y for x, y in zip(vb, pb)]
            ma += [x - y for x, y in zip(va, pa)]
            sv.append(sum(va) - sum(vb))
            sp.append(sum(pa) - sum(pb))
        return dv, dp, mb, ma, sv, sp

    def slope(y, x):
        sxx = sum(v * v for v in x)
        return sum(u * v for u, v in zip(y, x)) / sxx if sxx else float("nan")

    def corr(y, x):
        n = len(x)
        if n < 3:
            return float("nan")
        mx, my = sum(x) / n, sum(y) / n
        sxy = sum((u - my) * (v - mx) for u, v in zip(y, x))
        sxx, syy = sum((v - mx) ** 2 for v in x), sum((u - my) ** 2 for u in y)
        return sxy / math.sqrt(sxx * syy) if sxx and syy else float("nan")

    def boot(y, x, n=1000):   # 90% interval of the token slope, resampling whole sequences is overkill here
        rng, k, vals = random.Random(0), len(x), []
        for _ in range(n):
            s = [rng.randrange(k) for _ in range(k)]
            vals.append(slope([y[j] for j in s], [x[j] for j in s]))
        vals.sort()
        return vals[int(0.05 * n)], vals[int(0.95 * n)]

    rows, lines = {}, ["| adapter | tokens | mean dp | slope dv/dp (90%) | corr | seq slope | mean abs(vB-pB) | mean abs(vA-pA) |",
                       "|---|---|---|---|---|---|---|---|"]
    for name in adapters(out):
        dv, dp, mb, ma, sv, sp = pairs(name)
        if not dp:
            continue
        lo, hi = boot(dv, dp)
        r = {"tokens": len(dp), "mean_dp": sum(dp) / len(dp), "mean_abs_dp": sum(map(abs, dp)) / len(dp),
             "slope": slope(dv, dp), "slope_90": [lo, hi], "corr": corr(dv, dp), "seq_slope": slope(sv, sp),
             "base_mismatch": sum(map(abs, mb)) / len(mb), "adapter_mismatch": sum(map(abs, ma)) / len(ma)}
        rows[name] = r
        lines.append(f"| {name} | {r['tokens']} | {r['mean_dp']:+.4f} | {r['slope']:.3f} ({lo:.3f}-{hi:.3f}) | "
                     f"{r['corr']:.3f} | {r['seq_slope']:.3f} | {r['base_mismatch']:.4f} | {r['adapter_mismatch']:.4f} |")
    (out / "report.json").write_text(json.dumps(rows, indent=1) + "\n")
    text = "\n".join([
        f"# vLLM vs PEFT LoRA fidelity ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})", "",
        f"{len(idx)} agent turns from a 31B GRPO rollout, reply tokens only. slope 1 = vLLM applies the adapter's full",
        "effect; AE Studio reported ~0.75-0.8 on vLLM 0.28. abs(vB-pB) is the kernel/quantisation floor between the two",
        "paths; abs(vA-pA) is the sampler/trainer mismatch with the adapter on (AE gated at 0.009 nats/token).", "",
        *lines, ""])
    (out / "report.md").write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["prepare", "vllm", "peft", "report"])
    ap.add_argument("--out", default="/workspace/grpo/fidelity")
    ap.add_argument("--model", default=MODEL_DIR, help="the W4A16 QAT checkpoint (local copy, or /workspace/models/...)")
    ap.add_argument("--run", default="/opt/grpo/runs/grpo31b-pilot-1119")
    ap.add_argument("--n", type=int, default=48, help="agent turns to score")
    ap.add_argument("--min-reply", type=int, default=48, help="minimum reply tokens of a turn")
    ap.add_argument("--max-len", type=int, default=12288, help="maximum prompt + reply tokens")
    a = ap.parse_args()
    {"prepare": prepare, "vllm": run_vllm, "peft": run_peft, "report": report}[a.phase](a)


if __name__ == "__main__":
    main()
