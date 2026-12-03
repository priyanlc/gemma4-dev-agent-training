"""Step 3 spike for the GRPO pilot: does an adapter trained through the multimodal 12B class reach vLLM, and do the
rollout rows the trainer would see decode and score correctly?  Runs in the gemma4-grpo image (see run_spike.sh).

  A. build the LoRA exactly as the notebook does and save step_000 (B = 0); list its key names
  B. hot-load it into vLLM; greedy output must equal the base model's
  C. perturb lora_B, save and load it as spike_rand: vLLM's greedy output must change, and the trainer's log-probs on
     vLLM's tokens must sit much closer to vLLM's with the adapter on than off (proves the weights attach, not just load)
     -- if C fails, retry with the `language_model.` prefix stripped from the keys
  D. one harness episode through step_000 on a train task, then the decoded-batch check from evaluate_pilot

Writes runs/<run>/spike.json and prints a PASS/FAIL line per check.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
WORK = Path.home() / "gemma4"
MODEL_DIR = WORK / "models/gemma-4-12b-it-qat-w4a16-ct"
VLLM = "http://127.0.0.1:8000"
SERVED = "gemma-4-12b-it-qat-w4a16-ct"
RUN = WORK / "grpo/runs" / ("spike-" + time.strftime("%m%d-%H%M"))
PARTS = os.environ.get("SPIKE_PARTS", "ABCD")          # e.g. "AC" = build + attach only
B_STD = float(os.environ.get("SPIKE_B_STD", "0.02"))   # std of the random lora_B used by check C
out = {"run": str(RUN), "parts": PARTS, "b_std": B_STD}


def post(path, body, timeout=300):
    req = urllib.request.Request(VLLM + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def report(name, ok, detail=""):
    out.setdefault("checks", {})[name] = {"ok": bool(ok), "detail": detail}
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    (RUN / "spike.json").write_text(json.dumps(out, indent=1, default=str))


def complete(model_name, prompt, n=48):
    """Greedy completion from vLLM: token ids and their log-probs (no prompt_logprobs)."""
    code, body = post("/v1/completions", {"model": model_name, "prompt": prompt, "max_tokens": n, "temperature": 0,
                                          "logprobs": 1, "return_tokens_as_token_ids": True})
    assert code == 200, body[:500]
    lp = json.loads(body)["choices"][0]["logprobs"]
    ids = [int(t.split(":", 1)[1]) for t in lp["tokens"]]
    return ids, lp["token_logprobs"]


@torch.no_grad()
def trainer_logprobs(model, tok, prompt, ids):
    p = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids
    c = torch.tensor([ids])
    x = torch.cat([p, c], 1).to(model.device)
    logits = model(input_ids=x, logits_to_keep=c.shape[1] + 1).logits[0, :-1].float()
    return torch.log_softmax(logits, -1).gather(1, c[0].to(model.device)[:, None])[:, 0].cpu()


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "adapters").mkdir(exist_ok=True)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer, CompressedTensorsConfig
    from grpo_pilot import PilotConfig, load_adapter, unload_adapter

    # ---- A: build and save
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map="cuda", quantization_config=CompressedTensorsConfig(run_compressed=False))
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=8, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
    model.eval()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    out["load_seconds"] = round(time.time() - t0)
    out["gpu_gib_allocated"] = round(torch.cuda.memory_allocated() / 2**30, 1)
    d0 = RUN / "adapters/step_000"
    model.save_pretrained(str(d0))
    keys = sorted(load_file(str(d0 / "adapter_model.safetensors")).keys())
    out["adapter_keys"] = {"n": len(keys), "first": keys[:3], "last": keys[-2:],
                           "mb": round((d0 / "adapter_model.safetensors").stat().st_size / 2**20, 1)}
    report("A_build_save", trainable > 0 and keys, f"{trainable / 1e6:.1f}M trainable, {len(keys)} tensors, "
           f"{out['gpu_gib_allocated']} GiB, load {out['load_seconds']} s, key {keys[0]}")

    cfg = SimpleNamespace(work=WORK, vllm=VLLM, vllm_runs_mount="/runs")
    prompt = tok.apply_chat_template([{"role": "user", "content": "Write a Python function that returns the n-th "
                                       "Fibonacci number, then explain it in two sentences."}],
                                     tokenize=False, add_generation_prompt=True)
    base_ids, base_lp = complete(SERVED, prompt)

    # ---- B: zero adapter loads and changes nothing
    if "B" in PARTS:
        try:
            load_adapter(cfg, "step_000", d0)
            ids0, _ = complete("step_000", prompt)
            report("B_load_zero_adapter", ids0 == base_ids, f"greedy tokens equal to base: {ids0 == base_ids}")
        except Exception as e:  # noqa: BLE001
            report("B_load_zero_adapter", False, f"load failed: {e} {getattr(e, 'read', lambda: b'')()[:300]}")
    if "C" in PARTS:
        check_attach(model, tok, cfg, prompt, base_ids)
    if "D" in PARTS:
        check_rollout(model, tok, cfg, "B" in PARTS, d0)
    print("spike done ->", RUN / "spike.json", flush=True)


def check_attach(model, tok, cfg, prompt, base_ids):
    """C: a non-zero adapter must attach. Passes when vLLM's log-probs on its own greedy tokens sit much closer to the
    trainer's with the adapter on than off, and the adapter moves the trainer's log-probs enough for that to mean
    something (hf_on_off_shift). A random lora_B of std B_STD stands in for a trained adapter."""
    from grpo_pilot import load_adapter, unload_adapter
    g = torch.Generator().manual_seed(0)
    for n, p in model.named_parameters():
        if "lora_B" in n:
            p.data.copy_((torch.randn(p.shape, generator=g) * B_STD).to(p.dtype))

    def attach_check(name, d):
        load_adapter(cfg, name, d)
        ids, lp = complete(name, prompt)
        on = trainer_logprobs(model, tok, prompt, ids)
        with model.disable_adapter():
            off = trainer_logprobs(model, tok, prompt, ids)
        v = torch.tensor(lp)
        gap_on, gap_off = (on - v).abs().mean().item(), (off - v).abs().mean().item()
        shift = (on - off).abs().mean().item()
        ok = shift > 0.05 and gap_on < 0.5 * gap_off
        return ok, {"tokens_changed": ids != base_ids,
                    "first_diff": next((i for i, (a, b) in enumerate(zip(ids, base_ids)) if a != b), None),
                    "hf_on_off_shift": round(shift, 4), "gap_adapter_on": round(gap_on, 4),
                    "gap_adapter_off": round(gap_off, 4), "text": tok.decode(ids)[:160]}

    d1 = RUN / "adapters/spike_rand"
    model.save_pretrained(str(d1))
    ok, det = attach_check("spike_rand", d1)
    out["attach"] = det
    report("C_adapter_attaches", ok, json.dumps(det)[:400])
    unload_adapter(cfg, "spike_rand")
    if not ok:  # retry with the multimodal prefix stripped
        d2 = RUN / "adapters/spike_rand_text"
        d2.mkdir(exist_ok=True)
        sd = load_file(str(d1 / "adapter_model.safetensors"))
        save_file({k.replace(".language_model.", "."): v for k, v in sd.items()}, str(d2 / "adapter_model.safetensors"))
        (d2 / "adapter_config.json").write_text((d1 / "adapter_config.json").read_text())
        ok2, det2 = attach_check("spike_rand_text", d2)
        out["attach_stripped"] = det2
        report("C2_adapter_attaches_prefix_stripped", ok2, json.dumps(det2)[:400])
        unload_adapter(cfg, "spike_rand_text")


def check_rollout(model, tok, cfg, loaded, d0):
    """D: one harness episode through step_000, then the decoded-batch check (zero adapter: trainer = base)."""
    from evaluate_pilot import check_batch
    from grpo_pilot import PilotConfig, load_adapter, unload_adapter
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.zero_()
    if not loaded:
        load_adapter(cfg, "step_000", d0)
    pc = PilotConfig(work=WORK, run=RUN, base_bundle=WORK / "bundles/shell36-S1-12b", factory_root=WORK / "data/factory/iter1",
                     max_minutes=30, concurrency=2)
    pc.adapter = "step_000"
    task = (WORK / "grpo/ids/train64.txt").read_text().split()[0]
    t0 = time.time()
    try:
        df = check_batch(SimpleNamespace(processing_class=tok, model=model), pc, [task], episodes=1)
        out["check_batch"] = df.to_dict(orient="records")
        good = len(df) > 0 and bool(df.reply_has_tool_call.all()) and bool(df.prompt_roundtrip_exact.all())
        report("D_rollout_and_decoded_batch", good,
               f"{task}: {len(df)} rows in {round(time.time() - t0)} s, roundtrip {df.prompt_roundtrip_exact.all()}, "
               f"tool_call {df.reply_has_tool_call.all()}")
        # informational: how often TRL's sequence-mask IS correction (clip 3.0) would drop a row
        report("D2_sampler_trainer_gap", not bool(df.masked_by_is.any()),
               f"mean |logp gap| {df.mean_abs_logp_gap.mean():.4f}, seq ratios {[round(x, 3) for x in df.seq_ratio]}")
    except Exception as e:  # noqa: BLE001
        report("D_rollout_and_decoded_batch", False, f"{type(e).__name__}: {e}"[:600])
    unload_adapter(cfg, "step_000")


if __name__ == "__main__":
    main()
