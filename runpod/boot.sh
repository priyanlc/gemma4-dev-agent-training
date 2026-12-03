#!/usr/bin/env bash
# RunPod GPU pod boot for the Gemma 4 policy server (LoRA plan v2, step 2).
# Idempotent: builds /workspace/policy/venv from the scorer's wheelhouse once, downloads the model once, then serves.
# Expects a network volume mounted at /workspace holding /workspace/wheelhouse/*.whl (the 43 Kaggle wheels).
# Env (template): TP (tensor parallel, default = GPU count), API_KEY (optional), MAX_LORA_RANK (32), LORA_MODULES
# ("name=/workspace/adapters/name ..." optional), PORT (8000).
set -euo pipefail
[ -f /workspace/policy/env ] && . /workspace/policy/env   # API_KEY, TP, LORA_MODULES... when the template did not set them
ROOT=/workspace/policy
# The venv and the served copy of the weights live on the pod's local disk: network volumes (S3-backed FUSE on some
# datacenters) are too slow for a venv and for vLLM's weight loading. /workspace keeps the persistent originals.
LOCAL=${POLICY_LOCAL:-/opt/policy}
VENV=$LOCAL/venv
MODEL_ID=${MODEL_ID:-google/gemma-4-31b-it-qat-w4a16-ct}
MODEL_DIR=/workspace/models/${MODEL_ID##*/}
MODEL_LOCAL=$LOCAL/models/${MODEL_ID##*/}
WHEELHOUSE=/workspace/wheelhouse
LOG=/workspace/policy/logs; mkdir -p "$LOG" "$ROOT"
exec > >(tee -a "$LOG/boot.log") 2>&1
echo "=== boot $(date -u) host $(hostname) gpus: $(nvidia-smi -L | wc -l)"

mkdir -p "$LOCAL"
if [ ! -x "$VENV/bin/python" ] || [ ! -f "$VENV/.installed" ]; then
  echo "=== installing venv on $LOCAL (per pod lifetime, ~10 min)"
  rm -rf "$VENV"; python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  # 1. vLLM 0.19.1 with its full dependency tree (torch 2.10.0 cu128 etc.) from PyPI
  "$VENV/bin/pip" install -q "vllm==0.19.1"
  # 2. the scorer's exact wheels on top (cutlass excluded, as the Kaggle run-locally notebook does), no deps
  tmp=$(mktemp -d); for w in "$WHEELHOUSE"/*.whl; do n=$(basename "$w"); case "$n" in *cutlass*) continue;; esac
    case "$n" in *cu128*) n=${n/cu128/+cu128}; n=${n/++cu128/+cu128};; esac; ln -sf "$w" "$tmp/$n"; done
  "$VENV/bin/pip" install -q --no-deps --force-reinstall "$tmp"/*.whl
  "$VENV/bin/pip" install -q "litellm==1.83.14" "huggingface_hub[cli]"
  "$VENV/bin/python" -c "import vllm, transformers, compressed_tensors; print('vllm', vllm.__version__, 'transformers', transformers.__version__)"
  touch "$VENV/.installed"
fi

if [ ! -f "$MODEL_DIR/config.json" ]; then
  echo "=== downloading $MODEL_ID to the volume (one-off, 23 GB)"
  if [ -x "$VENV/bin/hf" ]; then HFCLI="$VENV/bin/hf"; else HFCLI="$VENV/bin/huggingface-cli"; fi   # hf is the new CLI
  "$HFCLI" download "$MODEL_ID" --local-dir "$MODEL_DIR" ${HF_TOKEN:+--token "$HF_TOKEN"} || true   # the hf CLI can exit non-zero after a complete download
  [ -f "$MODEL_DIR/config.json" ] && [ -f "$MODEL_DIR/model.safetensors" ] || { echo "download failed"; exit 1; }
fi
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  echo "=== copying the weights to local disk"
  mkdir -p "$MODEL_LOCAL"; cp -r "$MODEL_DIR"/. "$MODEL_LOCAL"/
fi
export MODEL_LOCAL VENV

exec bash "$(dirname "$0")/serve.sh"
