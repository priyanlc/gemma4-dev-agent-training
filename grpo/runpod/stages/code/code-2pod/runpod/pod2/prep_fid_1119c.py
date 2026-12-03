"""Fidelity inputs for the 1119c step-4 GRPO adapter: same 48 turns as the 19 Nov test, adapter as trained plus
lora_B x4 / x16 copies (the trained adapter is small, so its effect sits near the vLLM-vs-PEFT noise floor), and the
19 Nov r3e2_mlp copy as a control that should reproduce slope 0.987."""
import json, shutil
from pathlib import Path
from safetensors.torch import load_file, save_file

SRC = Path("/workspace/grpo/runs/RTX6000-pilot-grpo31b-1119c/adapters/step_004")
OLD, OUT = Path("/workspace/grpo/fidelity"), Path("/workspace/grpo/fidelity-1119c")
(OUT / "adapters").mkdir(parents=True, exist_ok=True)
shutil.copyfile(OLD / "seqs.jsonl", OUT / "seqs.jsonl")
sd = load_file(str(SRC / "adapter_model.safetensors"))
ads = {"grpo_s004": str(SRC)}
for m in (4, 16):
    d = OUT / "adapters" / f"grpo_s004_x{m}"
    d.mkdir(exist_ok=True)
    shutil.copyfile(SRC / "adapter_config.json", d / "adapter_config.json")
    save_file({k: (v * m if "lora_B" in k else v).contiguous() for k, v in sd.items()}, str(d / "adapter_model.safetensors"))
    ads[f"grpo_s004_x{m}"] = str(d)
ads["r3e2_mlp"] = json.loads((OLD / "adapters.json").read_text())["r3e2_mlp"]
(OUT / "adapters.json").write_text(json.dumps(ads, indent=1) + "\n")
print(json.dumps(ads, indent=1))
