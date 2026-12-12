#!/usr/bin/env bash
# Виконується на Pod-і runpod_demo.py: середовище курсової (CUDA) і demo.py на запакованому наборі.
# $1 — аргументи demo.py (рядок).
set -euo pipefail
cd /tmp/demo
exec > >(tee run.log) 2>&1
mountpoint -q /workspace
export HF_HOME=/workspace/cache/huggingface TORCH_HOME=/workspace/cache/torch PIP_CACHE_DIR=/workspace/cache/pip
mkdir -p "$HF_HOME" "$TORCH_HOME" "$PIP_CACHE_DIR"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements-runpod.txt
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# shellcheck disable=SC2086
python -u demo.py --data data --out demo_out ${1:-}
