#!/usr/bin/env bash
set -euo pipefail
exec > >(tee run.log) 2>&1
python3.12 -m venv .runpod-venv
source .runpod-venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-runpod.txt nbclient==0.10.2 nbformat==5.10.4
python -m pip check
python -m ipykernel install --sys-prefix --name research
python -u run/execute_notebook.py "${1:-}"
