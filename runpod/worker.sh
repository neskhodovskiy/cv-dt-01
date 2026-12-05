#!/usr/bin/env bash
set -euo pipefail
# Keep authentication scoped to the notebook and its kernel, not dependency or dataset setup.
hf_token_for_notebook="${HF_TOKEN:-}"
unset HF_TOKEN
exec > >(tee run.log) 2>&1
# Network volume persists independently of the Pod. Fail rather than cache on ephemeral disk.
mountpoint -q /workspace
export HF_HOME=/workspace/cache/huggingface
export TORCH_HOME=/workspace/cache/torch
export PIP_CACHE_DIR=/workspace/cache/pip
mkdir -p "$HF_HOME" "$TORCH_HOME" "$PIP_CACHE_DIR"
if [[ "${5:-}" == "1" ]]; then
    unset RESEARCH_CACHE_DIR
else
    export RESEARCH_CACHE_DIR=/workspace/cache/research-results
    mkdir -p "$RESEARCH_CACHE_DIR"
fi
echo "Persistent caches: HF_HOME=$HF_HOME TORCH_HOME=$TORCH_HOME PIP_CACHE_DIR=$PIP_CACHE_DIR"
echo "Research result cache: ${RESEARCH_CACHE_DIR:-disabled}"
echo "Preparing dataset"
dataset_url="${2:-https://files.nom.ua/uavisloc_rgb_512_386.zip}"
python3.12 runpod/prepare_dataset.py --dataset-url "$dataset_url" --cache-dir /workspace/cache/datasets
# The notebook dataset cell then sees this set is prepared and does not download another one.
export RESEARCH_DATASET_URL="$dataset_url"
python3.12 -m venv .runpod-venv
source .runpod-venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-runpod.txt nbclient==0.10.2 nbformat==5.10.4
python -m pip check
python -m ipykernel install --sys-prefix --name research
if [[ -n "$hf_token_for_notebook" ]]; then
    export HF_TOKEN="$hf_token_for_notebook"
fi
unset hf_token_for_notebook
python -u runpod/execute_notebook.py "${1:-}" "${3:-}" "${4:-}"
