"""Спільна інфраструктура експерименту: датасет, dev/test, метрики, кеш і збереження результатів."""
import json
import os
import platform
import re
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch

from research_cache import ResultCache, hardware_identity
from research_report import atomic_text, write_report
from research_stats import make_split, split_metrics

CANDIDATES_PER_QUERY = 10
METRICS = ("Top-1", "Top-3", "Top-5", "MRR")
NOTEBOOK_PATH = Path("image_matching_research.ipynb")
# Пакети, версії яких входять до ключів кешу результатів.
BASE_CACHE_PACKAGES = ("torch", "torchvision", "numpy", "pillow")
SEG_CACHE_PACKAGES = (*BASE_CACHE_PACKAGES, "transformers", "huggingface-hub", "safetensors", "tokenizers", "scipy")
REPORTED_PACKAGES = ("torch", "torchvision", "opencv-python", "transformers", "numpy", "lomatch")


def collect_settings(namespace):
    """Параметри з першої комірки ноутбука: усі глобальні імена ВЕЛИКИМИ літерами."""
    return SimpleNamespace(**{name: value for name, value in namespace.items()
                              if name.isupper() and not name.startswith("_")})


def validate_settings(cfg):
    """Перевірка параметрів до запуску моделей, щоб помилка не з'явилася через години обчислень."""
    assert 1 <= cfg.LIMIT
    assert cfg.ALPHA_VALUES and all(0 <= alpha <= 1 for alpha in cfg.ALPHA_VALUES)
    assert len(set(cfg.ALPHA_VALUES)) == len(cfg.ALPHA_VALUES)
    assert cfg.FUSION_WEIGHTS and all(w > 0 for w in cfg.FUSION_WEIGHTS)
    assert cfg.GATE_THRESHOLDS and all(t >= 1 for t in cfg.GATE_THRESHOLDS)
    assert cfg.EVIDENCE_THRESHOLDS and cfg.EVIDENCE_WEIGHTS and all(w > 0 for w in cfg.EVIDENCE_WEIGHTS)
    assert cfg.LOGIT_L2 >= 0 and cfg.LOGIT_FOLDS >= 2
    assert 8 <= cfg.MASK_SIZE <= 1024
    assert cfg.LAYOUT_SCALES and all(0 < s <= 1 for s in cfg.LAYOUT_SCALES)
    assert cfg.LAYOUT_ANGLES and 0 < cfg.LAYOUT_MIN_OVERLAP <= 1
    assert set(cfg.STRENGTH_LIGHTGLUE) <= {"ALIKED", "SuperPoint"}
    if cfg.CONFIRMATION:
        assert 1 <= cfg.SHORTLIST_K < cfg.SHORTLIST_BASELINE_K <= CANDIDATES_PER_QUERY


def configure_runtime(cfg):
    """Вибирає пристрій, вмикає детермінізм PyTorch/cuDNN і фіксує зерна генераторів."""
    if cfg.DETERMINISTIC:
        # Має бути задано до першої операції cuBLAS: детерміновані операції на CUDA.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if cfg.DEVICE == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        name = cfg.DEVICE
    if cfg.DETERMINISTIC:
        # warn_only: операції без детермінованої реалізації попереджають, а не зупиняють прогін.
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(cfg.SEED)
    cv2.setRNGSeed(cfg.SEED)
    return torch.device(name)


def load_groups(query_dir, candidate_dir, limit):
    """Перші ``limit`` груп (запит, 10 кандидатів) з перевіркою імен; правильний кандидат має суфікс _r."""
    # Набори до 999 запитів мають імена s001…, більші — s0001…
    digits = 3 if (query_dir / "s001.png").is_file() else 4
    groups = []
    for i in range(1, limit + 1):
        query = query_dir / f"s{i:0{digits}}.png"
        candidates = sorted(candidate_dir.glob(f"c{i:0{digits}}_*.png"))
        assert query.is_file(), f"Відсутній {query}"
        assert len(candidates) == CANDIDATES_PER_QUERY, f"Запит {query.name}: потрібно 10 кандидатів"
        assert all(re.fullmatch(fr"c{i:0{digits}}_[0-9]{{2}}(?:_r)?\.png", c.name) for c in candidates)
        assert {int(c.stem.split("_")[1]) for c in candidates} == set(range(1, CANDIDATES_PER_QUERY + 1))
        assert sum(c.stem.endswith("_r") for c in candidates) == 1
        groups.append((query, candidates))
    return groups


def is_correct(path):
    return path.name.endswith("_r.png")


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def timing(seconds):
    """Середній, медіанний і 95-й перцентиль часу на пару (мс) та загальний час (с)."""
    a = np.asarray(seconds)
    return {"mean_ms": float(a.mean() * 1000), "median_ms": float(np.median(a) * 1000),
            "p95_ms": float(np.percentile(a, 95) * 1000), "total_s": float(a.sum()),
            "pairs": len(a)}


def match_counts(points):
    """Кількість відповідностей кожної пари: початковий бал точкового матчера."""
    return [[len(pair[0]) for pair in row] for row in points]


def metric_delta(item, reference):
    """Різниця агрегованих метрик двох оцінених методів (item − reference)."""
    return {k: item["metrics"][k] - reference["metrics"][k] for k in item["metrics"]}


def table(methods):
    """Зведена таблиця: метрики, Top-1/MRR на dev і test, час."""
    def split_columns(item):
        parts = item.get("split_metrics", {})
        return {f"{k} ({part})": parts.get(part, {}).get(k) for part in ("dev", "test") for k in ("Top-1", "MRR")}
    return pd.DataFrame({name: {**v["metrics"], **split_columns(v), **v["timing"]}
                         for name, v in methods.items()}).T


class Experiment:
    """Стан прогону: групи запитів, розбиття dev/test, кеш результатів і словник ``results``.

    ``results`` після кожного етапу записується у ``RESULTS_PATH`` (JSON) та HTML-звіт.
    """

    def __init__(self, cfg, device, groups=None, notebook_path=None):
        validate_settings(cfg)
        self.cfg, self.device = cfg, device
        self.groups = groups if groups is not None else load_groups(cfg.QUERY_DIR, cfg.CANDIDATE_DIR, cfg.LIMIT)
        names = [query.name for query, _ in self.groups]
        self.split = make_split(names, cfg.DEV_FRACTION, cfg.SPLIT_SEED)
        self.dev_queries = [q for q in names if self.split[q] == "dev"]
        self.test_queries = [q for q in names if self.split[q] == "test"]
        if not self.dev_queries or not self.test_queries:
            print("Увага: dev або test порожні; вибір і перевірка значущості будуть неповними. Збільште LIMIT.")

        # Маски для векторних обчислень: правильний кандидат (запити × кандидати), dev і test (запити).
        self.correct = np.array([[is_correct(c) for c in candidates] for _, candidates in self.groups])
        self.dev_mask = np.array([self.split[q] == "dev" for q in names])
        self.test_mask = np.array([self.split[q] == "test" for q in names])
        self.image_names = [p.name for query, candidates in self.groups for p in (query, *candidates)]

        metadata_path = cfg.QUERY_DIR.parent / "metadata.json"
        self.dataset_metadata = (json.loads(metadata_path.read_text(encoding="utf-8"))
                                 if metadata_path.is_file() else {})
        self.results = self._initial_results()

        # Кеш завершених етапів вмикається змінною RESEARCH_CACHE_DIR (на RunPod — мережевий том).
        cache_dir = os.environ.get("RESEARCH_CACHE_DIR")
        self.cache = ResultCache(cache_dir, self.groups, self.dataset_metadata, cfg.SEED,
                                 hardware_identity(torch, device) if cache_dir else {},
                                 Path(notebook_path or NOTEBOOK_PATH))
        self.results["result_cache"] = {}
        self.results["run_status"] = "partial"
        self.results["stage_progress"] = {}

    def _initial_results(self):
        cfg, device = self.cfg, self.device
        metadata = self.dataset_metadata
        dataset = {
            "url": metadata.get("url"),
            "archive_bytes": metadata.get("archive_bytes"),
            "archive_sha256": metadata.get("archive_sha256"),
            "query_dir": str(cfg.QUERY_DIR),
            "candidate_dir": str(cfg.CANDIDATE_DIR),
            "available_queries": sum(1 for p in cfg.QUERY_DIR.glob("*.png") if p.is_file()),
            "available_candidates": sum(1 for p in cfg.CANDIDATE_DIR.glob("*.png") if p.is_file()),
            "evaluated_queries": len(self.groups),
            "evaluated_pairs": sum(len(candidates) for _, candidates in self.groups),
            "candidates_per_query": CANDIDATES_PER_QUERY,
        }
        config = {
            "queries": cfg.LIMIT, "candidates_per_query": CANDIDATES_PER_QUERY, "seed": cfg.SEED,
            "device": str(device), "platform": platform.platform(), "alpha_values": list(cfg.ALPHA_VALUES),
            "fusion_weights": list(cfg.FUSION_WEIGHTS), "gate_thresholds": list(cfg.GATE_THRESHOLDS),
            "logit_l2": cfg.LOGIT_L2, "logit_folds": cfg.LOGIT_FOLDS, "mask_size": cfg.MASK_SIZE,
            "semantic_excluded_classes": list(cfg.SEMANTIC_EXCLUDED_CLASSES),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "deterministic": cfg.DETERMINISTIC, "loma_mixed_precision": cfg.LOMA_MIXED_PRECISION,
            "dev_fraction": cfg.DEV_FRACTION, "split_seed": cfg.SPLIT_SEED,
            "dev_queries": len(self.dev_queries), "test_queries": len(self.test_queries),
            "bootstrap_samples": cfg.BOOTSTRAP_SAMPLES, "significance_level": cfg.SIGNIFICANCE_LEVEL,
            "stability_repeats": cfg.STABILITY_REPEATS, "stability_limit": cfg.STABILITY_LIMIT,
            "segformer_model": cfg.SEGFORMER_MODEL,
            "sam3_classes": cfg.SAM3_CLASSES,
            "query_dir": str(cfg.QUERY_DIR), "candidate_dir": str(cfg.CANDIDATE_DIR),
            "versions": {p: package_version(p) for p in REPORTED_PACKAGES},
        }
        return {"config": config,
                "dataset": dataset,
                "split": {"dev": self.dev_queries, "test": self.test_queries},
                "run_timing": {"started_at_utc": cfg.RUN_STARTED_UTC,
                               "download_s": metadata.get("download_s"),
                               "extract_s": metadata.get("extract_s"),
                               "stages_s": {}},
                "stage1": {}, "stage2": {}, "stage3": {}, "stage4": {}}

    # --- Збереження результатів ---------------------------------------------------------

    def save(self, report=True):
        """Атомарно записує results.json і, за потреби, HTML-звіт."""
        self.results["run_timing"]["notebook_elapsed_s"] = time.perf_counter() - self.cfg.RUN_STARTED
        self.results["run_timing"]["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        path = self.cfg.RESULTS_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_text(path, json.dumps(self.results, ensure_ascii=False, indent=2, allow_nan=False))
        if report:
            write_report(self.results, path.with_name("results_report.html"))

    @contextmanager
    def stage(self, name):
        """Вимірює тривалість етапу та зберігає результати після його успішного завершення."""
        started = time.perf_counter()
        yield
        self.results["run_timing"]["stages_s"][name] = time.perf_counter() - started
        self.save()

    def complete(self):
        self.results["run_status"] = "complete"
        self.save()
        return self.cfg.RESULTS_PATH.with_name("results_report.html").resolve()

    # --- Кеш результатів ----------------------------------------------------------------

    def cache_key(self, stage, parameters, markers, packages, files=()):
        """Ключ кешу етапу: параметри, код позначених комірок і модулів, версії пакетів.

        Код цього модуля входить до кожного ключа, як раніше код спільної комірки.
        """
        return self.cache.key(stage, parameters, markers, packages, (Path("pipeline/experiment.py"), *files))

    def cache_load(self, stage, key, validator):
        data, record = self.cache.load(stage, key, validator)
        self.results["result_cache"][stage] = record
        print(f"{stage}: result cache {record['status']}")
        return data

    def cache_store(self, stage, key, data):
        record = self.cache.store(stage, key, data)
        self.results["result_cache"][stage] = record
        if record.get("stored"):
            print(f"{stage}: result cached")

    # --- Вимірювання часу ---------------------------------------------------------------

    def sync(self):
        """Чекає завершення асинхронних обчислень GPU, щоб час був чесним."""
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def timed(self, fn, *args):
        """(результат, секунди) виклику ``fn(*args)``."""
        self.sync()
        start = time.perf_counter()
        value = fn(*args)
        self.sync()
        return value, time.perf_counter() - start

    def free_memory(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # --- Оцінка -------------------------------------------------------------------------

    def evaluate(self, scores, seconds):
        """Метрики методу за балами (запити × кандидати) і часом кожної пари.

        За однакових балів усі перестановки нічиєї рівноймовірні: метрики — математичні
        сподівання за можливими рангами правильного кандидата від rank_min до rank_max.
        """
        rows = []
        for index, ((query, candidates), values) in enumerate(zip(self.groups, scores)):
            values = np.asarray(values, dtype=float)
            if len(values) != len(candidates) or not np.isfinite(values).all():
                raise ValueError(f"Invalid scores for {query.name}")
            correct = next(j for j, c in enumerate(candidates) if is_correct(c))
            score = values[correct]
            rank_min = int(np.count_nonzero(values > score)) + 1
            rank_max = rank_min + int(np.count_nonzero(values == score)) - 1
            possible = np.arange(rank_min, rank_max + 1)
            metrics = {f"Top-{k}": float((possible <= k).mean()) for k in (1, 3, 5)}
            metrics["MRR"] = float((1 / possible).mean())
            order = sorted(range(len(candidates)), key=lambda j: (-values[j], candidates[j].name))
            rows.append({"query": query.name, "rank": float(possible.mean()),
                         "rank_min": rank_min, "rank_max": rank_max,
                         "metrics": metrics, "ranking": [candidates[j].name for j in order],
                         "total_s": float(sum(seconds[index * len(candidates):(index + 1) * len(candidates)])),
                         "scores": {c.name: float(s) for c, s in zip(candidates, values)}})
        return {"metrics": {k: float(np.mean([row["metrics"][k] for row in rows])) for k in METRICS},
                "split_metrics": split_metrics(rows, self.split),
                "timing": timing(seconds), "queries": rows}

    def query_names(self):
        return [query.name for query, _ in self.groups]
