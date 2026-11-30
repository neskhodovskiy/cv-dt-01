"""Atomically publish partial or complete research artifacts."""
import json
import os
import tempfile
from pathlib import Path


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as out:
            temporary = Path(out.name)
            out.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_report(data, path='results_report.html'):
    from jinja2 import Environment, FileSystemLoader, select_autoescape
    env = Environment(loader=FileSystemLoader('.'), autoescape=select_autoescape(['html']))
    atomic_text(path, env.get_template('results_report_template.html').render(data=data))


if __name__ == '__main__':
    write_report(json.loads(Path('results.json').read_text(encoding='utf-8')))
