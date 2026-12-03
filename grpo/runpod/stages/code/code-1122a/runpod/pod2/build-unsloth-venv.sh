#!/bin/bash
# Unsloth trainer venv on pod 2's local disk, separate from /opt/grpo/train-venv (TRL 1.18.1 pins stay untouched).
# Torch first from the cu128 index (same as the serving/train venvs), then Unsloth with whatever TRL/PEFT it pins.
set -e
V=/opt/unsloth-venv
export UV_LINK_MODE=copy
uv venv --python 3.12 $V
uv pip install --python $V/bin/python torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $V/bin/python unsloth unsloth_zoo compressed-tensors==0.15.0.1 wandb==0.31.0
$V/bin/python -c "import torch,trl,peft,transformers;print('OK torch',torch.__version__,'trl',trl.__version__,'peft',peft.__version__,'transformers',transformers.__version__)"
$V/bin/pip list 2>/dev/null | grep -i -E "^(unsloth|unsloth.zoo|trl|peft|transformers|bitsandbytes|xformers|triton|accelerate|datasets) " || uv pip list --python $V/bin/python | grep -i -E "unsloth|trl|peft|transformers|bitsandbytes|xformers|triton|accelerate|datasets"
