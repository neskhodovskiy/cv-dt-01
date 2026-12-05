"""Підготовка датасету з files.nom.ua для ноутбука (обгортка над runpod/prepare_dataset.py)."""
import importlib.util
import json
import os
from pathlib import Path

DATASET_ROOT = Path("dataset")
# На RunPod датасет уже підготовлено (з кешем архівів на мережевому томі) за адресою з --dataset-url;
# worker.sh передає її цією змінною, щоб ноутбук не завантажував інший набір.
URL_OVERRIDE = "RESEARCH_DATASET_URL"


def _prepare_module():
    # Завантаження за шляхом: ім'я runpod збігається з однойменним pip-пакетом.
    path = Path(__file__).resolve().parents[1] / "runpod" / "prepare_dataset.py"
    spec = importlib.util.spec_from_file_location("prepare_dataset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepared_url(root=DATASET_ROOT):
    """Адреса архіву, з якого підготовлено dataset/, або None (немає metadata.json чи зображень)."""
    metadata = root / "metadata.json"
    if not metadata.is_file() or not any((root / "queries").glob("*.png")):
        return None
    return json.loads(metadata.read_text(encoding="utf-8")).get("url")


def ensure_dataset(url, root=DATASET_ROOT):
    """Завантажує й розпаковує архів у dataset/, якщо там ще не цей набір. Повертає використану адресу.

    ``url=None`` — власний датасет, уже покладений у dataset/: нічого не завантажується.
    """
    url = os.environ.get(URL_OVERRIDE) or url
    if url is None:
        print(f"DATASET_URL = None: використовується наявний датасет у {root}/")
        return None
    if prepared_url(root) == url:
        print(f"Датасет уже підготовлено: {url}")
        return url
    # Попередні зображення замінюються, тож набори не змішуються.
    _prepare_module().prepare(url)
    return url
