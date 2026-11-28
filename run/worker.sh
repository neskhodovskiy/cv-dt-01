#!/usr/bin/env bash
set -euo pipefail
exec > >(tee run.log) 2>&1
# Network volume persists independently of the Pod. Fail rather than cache on ephemeral disk.
mountpoint -q /workspace
export HF_HOME=/workspace/cache/huggingface
export TORCH_HOME=/workspace/cache/torch
export PIP_CACHE_DIR=/workspace/cache/pip
mkdir -p "$HF_HOME" "$TORCH_HOME" "$PIP_CACHE_DIR"
echo "Persistent caches: HF_HOME=$HF_HOME TORCH_HOME=$TORCH_HOME PIP_CACHE_DIR=$PIP_CACHE_DIR"
echo "Downloading dataset"
curl -fL --retry 3 -o dataset.zip -- "${2:-https://files.nom.ua/synthetic.zip}"
mkdir -p dataset
unzip -oq dataset.zip 'queries/*.png' 'candidates/*.png' -d dataset
rm dataset.zip
python3.12 -m venv .runpod-venv
source .runpod-venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-runpod.txt nbclient==0.10.2 nbformat==5.10.4
python -m pip check
python -m ipykernel install --sys-prefix --name research
python -u run/execute_notebook.py "${1:-}"
