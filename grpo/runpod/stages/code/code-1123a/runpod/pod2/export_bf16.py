"""Dequantise the served W4A16 QAT checkpoint to a plain bf16 checkpoint for Unsloth (16-bit LoRA on the same weights
the scorer serves; Unsloth's bnb 4-bit would be a different quantisation).  Same load path as grpo31b.py, on CPU.
save_pretrained cannot be used: it tries to re-apply the compressed-tensors conversion on save and fails, so the
state dict is written directly in 5 GB shards with a plain config (no quantization_config), then reloaded and compared.
Run with the TRL train venv:  python -I export_bf16.py"""
import json, shutil, time
from pathlib import Path
import torch
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText, CompressedTensorsConfig

SRC, DST = Path("/opt/policy/models/gemma-4-31b-it-qat-w4a16-ct"), Path("/opt/models/gemma-4-31b-it-qat-bf16")
t0 = time.time()
m = AutoModelForImageTextToText.from_pretrained(SRC, dtype=torch.bfloat16, device_map="cpu",
                                                quantization_config=CompressedTensorsConfig(run_compressed=False))
print(f"loaded + decompressed in {time.time() - t0:.0f} s", flush=True)
sd, seen, tied = {}, {}, []
LEFTOVER = ("weight_scale", "weight_shape", "weight_zero_point", "weight_packed", "weight_g_idx")  # compressed-tensors buffers
for k, v in m.state_dict().items():
    if k.endswith(LEFTOVER):
        continue
    ptr = v.untyped_storage().data_ptr()
    if ptr in seen:  # tied weights (lm_head = embed_tokens): safetensors refuses shared storage
        tied.append((k, seen[ptr]))
        continue
    seen[ptr] = k
    sd[k] = v.detach().to(torch.bfloat16).contiguous()
print(f"{len(sd)} tensors, tied skipped: {tied}", flush=True)
DST.mkdir(parents=True, exist_ok=True)
shards, cur, size, wmap = [], {}, 0, {}
for k, v in sd.items():
    n = v.numel() * v.element_size()
    if cur and size + n > 5 * 2**30:
        shards.append(cur); cur, size = {}, 0
    cur[k] = v; size += n
shards.append(cur)
for i, sh in enumerate(shards, 1):
    name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
    save_file(sh, str(DST / name), metadata={"format": "pt"})
    wmap.update(dict.fromkeys(sh, name))
total = sum(v.numel() * v.element_size() for v in sd.values())
(DST / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": wmap}, indent=1))
cfg = json.loads((SRC / "config.json").read_text())
cfg.pop("quantization_config", None)
if isinstance(cfg.get("text_config"), dict):
    cfg["text_config"].pop("quantization_config", None)
cfg["torch_dtype"] = cfg["dtype"] = "bfloat16"
(DST / "config.json").write_text(json.dumps(cfg, indent=2))
for f in SRC.iterdir():
    if f.suffix in (".json", ".jinja") and f.name not in ("config.json", "model.safetensors.index.json"):
        shutil.copyfile(f, DST / f.name)
print(f"saved {len(shards)} shards, {total / 2**30:.1f} GiB in {time.time() - t0:.0f} s", flush=True)
ref = {k: v for k, v in sd.items() if k.endswith(".weight") and (".layers.0.mlp." in k or ".layers.5.self_attn.q_proj" in k or "embed_tokens" in k)}
del m, sd
m2 = AutoModelForImageTextToText.from_pretrained(DST, dtype=torch.bfloat16, device_map="cpu")
sd2 = m2.state_dict()
bad = [k for k, v in ref.items() if k not in sd2 or not torch.equal(sd2[k], v)]
extra = [k for k in sd2 if k.endswith(LEFTOVER)]
print(f"leftover buffers after reload: {len(extra)}", flush=True)
print(f"round-trip check: {len(ref)} tensors, mismatched {len(bad)} {bad[:3]}", flush=True)
print("EXPORT_OK" if not bad and ref and not extra else "EXPORT_MISMATCH", flush=True)
