"""Execute the cloned notebook on CUDA in a real Jupyter kernel."""
import json
import re
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
import torch

assert torch.cuda.is_available(), "CUDA is not available on this Pod"
print("GPU:", torch.cuda.get_device_name(0), flush=True)
notebook = nbformat.read("image_matching_research.ipynb", as_version=4)
for cell in notebook.cells:
    if cell.cell_type == "code" and re.search(r'^DEVICE\s*=', cell.source, re.M):
        cell.source = re.sub(r'^DEVICE\s*=.*$', 'DEVICE = "cuda"', cell.source, flags=re.M)
        if len(sys.argv) > 1 and sys.argv[1]:
            cell.source = re.sub(r'^LIMIT\s*=.*$', f'LIMIT = {int(sys.argv[1])}', cell.source, flags=re.M)
        if len(sys.argv) > 2 and sys.argv[2]:
            cell.source, count = re.subn(r'^SEGFORMER_MODEL\s*=.*$',
                                         lambda _: f'SEGFORMER_MODEL = {sys.argv[2]!r}',
                                         cell.source, flags=re.M)
            if count != 1:
                raise RuntimeError("Expected exactly one SEGFORMER_MODEL configuration")
        if len(sys.argv) > 3 and sys.argv[3]:
            classes = json.loads(sys.argv[3])
            cell.source, count = re.subn(r'^SAM3_CLASSES\s*=.*$',
                                         lambda _: f"SAM3_CLASSES = {classes!r}", cell.source, flags=re.M)
            if count != 1:
                raise RuntimeError("Expected exactly one SAM3_CLASSES configuration")
        if len(sys.argv) > 4 and sys.argv[4]:
            alpha = float(sys.argv[4])
            if not 0 <= alpha <= 1:
                raise ValueError("ALPHA must be between 0 and 1")
            cell.source, count = re.subn(r'^ALPHA\s*=.*$',
                                         lambda _: f"ALPHA = {alpha!r}", cell.source, flags=re.M)
            if count != 1:
                raise RuntimeError("Expected exactly one ALPHA configuration")
        break
else:
    raise RuntimeError("Notebook DEVICE configuration not found")

client = NotebookClient(notebook, kernel_name="research", timeout=5400,
                        on_cell_start=lambda cell, cell_index: print("START", cell_index, cell.id, flush=True),
                        on_cell_executed=lambda cell, cell_index, execute_reply: print("DONE", cell_index, execute_reply["content"]["status"], flush=True))
try:
    client.execute()
finally:
    nbformat.write(notebook, "executed.ipynb")
for filename in ("results.json", "results_report.html"):
    assert Path(filename).stat().st_size > 0, f"Missing artifact: {filename}"
