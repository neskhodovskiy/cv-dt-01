"""Точкові матчери: LoMa-R (етап 1), MAGSAC (етап 2), відтворюваність (2.1), додаткові матчери (6.2)."""
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from matcher_runner import run_matches
from pipeline.experiment import BASE_CACHE_PACKAGES, is_correct
from research_cache import checkpoint_identity, matches_digest, pack_matches
from research_semantic import homography
from research_stats import score_agreement

MATCHER = "LoMa-R"
GEOMETRY = "LoMa-R + MAGSAC"
LOMA_KEYPOINTS = 2048
LOMA_FILTER_THRESHOLD = 0.1
LOMA_WEIGHTS = ("loma_R.pth",)
LOMA_PACKAGES = ("lomatch", "einops", "opencv-python")
LIGHTGLUE_WEIGHTS = {"SuperPoint": ("superpoint_v1.pth", "superpoint_lightglue_v0-1_arxiv.pth"),
                     "ALIKED": ("aliked-n16.pth", "aliked_lightglue_v0-1_arxiv.pth")}
# Код, від якого залежать кешовані відповідності та бали MAGSAC.
MATCHING_FILES = (Path("pipeline/matching.py"), Path("matcher_runner.py"))


@dataclass
class MatcherRun:
    """Відповідності матчера: points[запит][кандидат] = (точки запиту, точки кандидата), час кожної пари."""
    points: list
    seconds: np.ndarray
    cache_key: str = None
    digest: str = None

    def mean_matches(self):
        return float(np.mean([len(pair[0]) for row in self.points for pair in row]))


@dataclass
class GeometryRun:
    """Бали MAGSAC (кількість інлаєрів, запити × кандидати) і час геометрії кожної пари."""
    scores: list
    seconds: np.ndarray


def as_points(pair):
    return tuple(np.asarray(x, dtype=np.float32).reshape(-1, 2) for x in pair)


def loma_sources():
    import loma
    return sorted(Path(loma.__file__).parent.rglob("*.py"))


# --- Етап 1. LoMa-R ---------------------------------------------------------------------

def configure_loma(exp):
    """Конфігурація LoMa-R: 2048 ключових точок, поріг 0.1; за замовчуванням повністю float32."""
    import loma
    from loma import LoMaR
    from loma.device import device as loma_device

    if loma_device.type != exp.device.type:
        raise RuntimeError(f"LoMa-R uses {loma_device}; set DEVICE='auto' or select the same device.")
    mixed = exp.cfg.LOMA_MIXED_PRECISION
    config = LoMaR(num_keypoints=LOMA_KEYPOINTS, filter_threshold=LOMA_FILTER_THRESHOLD,
                   mp=mixed and exp.device.type == "cuda")
    if not mixed:
        # VGG-частина дескриптора lomatch вмикає autocast незалежно від mp.
        # Непідтримуваний тип float32 вимикає autocast, тож весь LoMa-R працює у float32.
        import loma.features
        loma.features.amp_dtype = torch.float32
        warnings.filterwarnings("ignore", message=".*autocast, but the target dtype is not supported.*")
    return config


def loma_factory(config):
    """Нова модель LoMa-R; повертає функцію match(шлях_запиту, шлях_кандидата)."""
    from loma import LoMa
    model = LoMa(config).eval()

    def match(a, b):
        return model.match(str(a), str(b))
    return match


def _loma_cache_key(exp, config):
    if not exp.cache.enabled:
        return None
    weights = checkpoint_identity(torch, LOMA_WEIGHTS)
    if weights is None:
        return None
    return exp.cache_key(
        "LoMa-R", {"num_keypoints": LOMA_KEYPOINTS, "filter_threshold": LOMA_FILTER_THRESHOLD, "weights": weights,
                   "mp": config.mp, "float32_descriptor": not exp.cfg.LOMA_MIXED_PRECISION},
        ("# cache-stage: common", "# cache-stage: loma"),
        (*BASE_CACHE_PACKAGES, *LOMA_PACKAGES),
        (*MATCHING_FILES, *loma_sources()),
    )


def run_loma(exp, config):
    """Відповідності LoMa-R для всіх пар: з кешу або з контрольними точками після кожного запиту."""
    key = _loma_cache_key(exp, config)
    cached = exp.cache_load("LoMa-R", key, exp.cache.validate_matches)
    if cached is not None:
        points, seconds = exp.cache.unpack_matches(cached)
    else:
        torch.manual_seed(exp.cfg.SEED)
        match = loma_factory(config)
        if key is None:
            key = _loma_cache_key(exp, config)  # Ваги могли з'явитися тільки після першого завантаження моделі.
        warmed = []

        def match_query(query, candidates):
            if not warmed:
                match(exp.groups[0][0], exp.groups[0][1][0])  # Прогрів (не входить у час)
                warmed.append(True)
            pairs, times = [], []
            for candidate in candidates:
                pair, elapsed = exp.timed(match, query, candidate)
                pairs.append(as_points(pair))
                times.append(elapsed)
            return pairs, times

        def progress(completed, resumed):
            exp.results["stage_progress"]["LoMa-R"] = {"completed": completed, "total": len(exp.groups),
                                                       "resumed": resumed}
            if completed % 50 == 0:
                exp.save(report=False)

        # Контрольні точки після кожного запиту: перерваний прогін продовжується, а не починається знову.
        with torch.inference_mode():
            points, seconds, _ = run_matches(exp.groups, "LoMa-R", match_query, exp.cache, key, tqdm, progress)
        del match
        exp.free_memory()
        if exp.cache.enabled:
            cached = pack_matches(points, seconds)
            exp.cache_store("LoMa-R", key if key == _loma_cache_key(exp, config) else None, cached)
    digest = matches_digest(cached) if cached is not None else None
    return MatcherRun(points, np.asarray(seconds, dtype=np.float64), key, digest)


# --- Етап 2. MAGSAC ---------------------------------------------------------------------

def geometric_score(pair):
    """Кількість інлаєрів гомографії USAC_MAGSAC (поріг 3 px, 2000 ітерацій, довіра 0.99)."""
    return int(homography(*pair)[1].sum())


def magsac_scores(exp, points):
    """Бали MAGSAC і час кожної пари; зерно OpenCV фіксується перед кожним проходом."""
    cv2.setRNGSeed(exp.cfg.SEED)
    scores, seconds = [], []
    for row in points:
        values = []
        for pair in row:
            value, elapsed = exp.timed(geometric_score, pair)
            values.append(value)
            seconds.append(elapsed)
        scores.append(values)
    return scores, np.asarray(seconds)


def run_magsac(exp, loma_run):
    """Геометрична перевірка відповідностей LoMa-R (кешується разом із ключем відповідностей)."""
    key = exp.cache_key(
        "MAGSAC", {"loma_key": loma_run.cache_key, "matches": loma_run.digest} if loma_run.digest else None,
        ("# cache-stage: common", "# cache-stage: geometry"),
        ("numpy", "opencv-python"),
        MATCHING_FILES,
    )
    cached = exp.cache_load("MAGSAC", key, exp.cache.validate_geometry)
    if cached is not None:
        scores, seconds = cached["scores"].tolist(), cached["seconds"]
    else:
        scores, seconds = magsac_scores(exp, tqdm(loma_run.points, desc=GEOMETRY))
        exp.cache_store("MAGSAC", key, {"scores": np.asarray(scores), "seconds": seconds})
    return GeometryRun(scores, np.asarray(seconds, dtype=np.float64))


# --- Етап 2.1. Відтворюваність ----------------------------------------------------------

def expected_top1(scores, groups):
    """Очікуваний Top-1 кожного запиту з урахуванням нічиїх."""
    hits = []
    for (query, candidates), values in zip(groups, scores):
        values = np.asarray(values, dtype=float)
        correct = values[next(j for j, c in enumerate(candidates) if is_correct(c))]
        hits.append(0.0 if (values > correct).any() else 1.0 / np.count_nonzero(values == correct))
    return np.asarray(hits)


def check_stability(exp, config, loma_run, geometry):
    """Повторює LoMa-R + MAGSAC на перших STABILITY_LIMIT запитах і порівнює з основним прогоном."""
    cfg = exp.cfg
    subset = exp.groups[:min(cfg.STABILITY_LIMIT, len(exp.groups))]
    n = len(subset)

    def agreement(reference, repeat):
        return score_agreement(reference, repeat, expected_top1(reference, subset), expected_top1(repeat, subset))

    reference_raw = np.asarray([[len(p[0]) for p in row] for row in loma_run.points[:n]])
    reference_geo = np.asarray(geometry.scores[:n])
    stability = exp.results["stability"] = {
        "queries": n, "repeats": cfg.STABILITY_REPEATS,
        "reference": exp.results["result_cache"].get("LoMa-R", {}).get("status", "computed"),
        "gpu": exp.results["config"]["gpu"], "runs": []}
    if cfg.STABILITY_REPEATS <= 0 or not n:
        return stability

    # MAGSAC повторно на тих самих відповідностях: чи детермінована сама геометрія.
    same_matches, _ = magsac_scores(exp, loma_run.points[:n])
    stability["magsac_same_matches"] = agreement(reference_geo, np.asarray(same_matches))
    for repeat in range(cfg.STABILITY_REPEATS):
        # Кожен повтор — нова модель LoMa-R з тим самим зерном.
        torch.manual_seed(cfg.SEED)
        match = loma_factory(config)
        with torch.inference_mode():
            points = [[as_points(match(query, candidate)) for candidate in candidates]
                      for query, candidates in tqdm(subset, desc=f"Повтор {repeat + 1}")]
        del match
        exp.free_memory()
        raw = np.asarray([[len(p[0]) for p in row] for row in points])
        geo, _ = magsac_scores(exp, points)
        stability["runs"].append({"LoMa-R": agreement(reference_raw, raw),
                                  "LoMa-R + MAGSAC": agreement(reference_geo, np.asarray(geo))})
    items = [item for run in stability["runs"] for item in run.values()]
    stability["max_top1_flip_fraction"] = max(item["top1_flip_fraction"] for item in items)
    stability["max_abs_top1_delta"] = max(abs(item["top1_delta"]) for item in items)
    return stability


def stability_table(stability):
    return pd.DataFrame({f"Повтор {r + 1}: {name}": item for r, run in enumerate(stability["runs"])
                         for name, item in run.items()}).T


# --- Етап 6.2. Додаткові матчери різної сили --------------------------------------------

@dataclass
class MatcherSpec:
    """Опис додаткового матчера: назва, етап кешу, фабрика (extract, match) і складові ключа кешу."""
    name: str
    stage: str
    factory: object
    params: dict
    weights: tuple
    packages: tuple
    sources: list


def extra_matcher_specs(exp, config):
    """Ослаблений LoMa-R (STRENGTH_LOMA_KEYPOINTS) та LightGlue з ALIKED / SuperPoint."""
    import lightglue
    from loma import LoMa, LoMaR
    from research_matchers import lightglue_matcher

    cfg = exp.cfg
    assert all(0 < k < config.num_keypoints for k in cfg.STRENGTH_LOMA_KEYPOINTS)

    def loma_strength(k):
        model = LoMa(LoMaR(num_keypoints=k, filter_threshold=config.filter_threshold, mp=config.mp)).eval()
        return (lambda path: path), (lambda a, b: as_points(model.match(str(a), str(b))))

    lightglue_sources = sorted(Path(lightglue.__file__).parent.glob("*.py"))
    specs = [MatcherSpec(f"LoMa-R ({k} точок)", f"LoMa-R-{k}", lambda k=k: loma_strength(k),
                         {"num_keypoints": k, "filter_threshold": config.filter_threshold, "mp": config.mp,
                          "float32_descriptor": not cfg.LOMA_MIXED_PRECISION},
                         LOMA_WEIGHTS, LOMA_PACKAGES, loma_sources())
             for k in cfg.STRENGTH_LOMA_KEYPOINTS]
    specs += [MatcherSpec(f"{name} + LightGlue", f"LightGlue-{name}",
                          lambda name=name: lightglue_matcher(name, exp.device, cfg.STRENGTH_LIGHTGLUE_KEYPOINTS),
                          {"features": name, "max_num_keypoints": cfg.STRENGTH_LIGHTGLUE_KEYPOINTS, "resize": 1024},
                          LIGHTGLUE_WEIGHTS[name], ("lightglue", "kornia", "opencv-python"), lightglue_sources)
              for name in cfg.STRENGTH_LIGHTGLUE]
    return specs


def _extra_cache_key(exp, spec):
    if not exp.cache.enabled:
        return None
    identity = checkpoint_identity(torch, spec.weights)
    if identity is None:
        return None
    return exp.cache_key(spec.stage, {**spec.params, "weights": identity},
                         ("# cache-stage: common", "# cache-stage: matchers"),
                         (*BASE_CACHE_PACKAGES, *spec.packages), (*MATCHING_FILES, *spec.sources))


def _compute_extra_matches(exp, spec):
    # Ознаки запиту обчислюються один раз на групу; їх час ділиться між кандидатами.
    torch.manual_seed(exp.cfg.SEED)
    extract, match = spec.factory()
    key = _extra_cache_key(exp, spec)  # Після створення моделі ваги вже завантажено.
    warmed = []

    def match_query(query, candidates):
        if not warmed:
            match(extract(exp.groups[0][0]), extract(exp.groups[0][1][0]))  # Прогрів
            warmed.append(True)
        query_features, query_elapsed = exp.timed(extract, query)
        pairs, times = [], []
        for candidate in candidates:
            candidate_features, extract_elapsed = exp.timed(extract, candidate)
            pair, match_elapsed = exp.timed(match, query_features, candidate_features)
            pairs.append(pair)
            times.append(extract_elapsed + match_elapsed + query_elapsed / len(candidates))
        return pairs, times

    with torch.inference_mode():
        points, seconds, _ = run_matches(exp.groups, spec.stage, match_query, exp.cache, key, tqdm)
    del extract, match
    exp.free_memory()
    return points, seconds, key


def run_extra_matchers(exp, config):
    """Відповідності й бали MAGSAC додаткових матчерів: {назва: (MatcherRun, GeometryRun)}."""
    runs = {}
    for spec in extra_matcher_specs(exp, config):
        key = _extra_cache_key(exp, spec)
        cached = exp.cache_load(spec.stage, key, exp.cache.validate_matches)
        if cached is not None:
            points, seconds = exp.cache.unpack_matches(cached)
        else:
            points, seconds, run_key = _compute_extra_matches(exp, spec)
            if exp.cache.enabled:
                exp.cache_store(spec.stage, run_key if key is None or run_key == key else None,
                                pack_matches(points, seconds))
        del cached
        seconds = np.asarray(seconds)
        scores, geo_seconds = magsac_scores(exp, points)
        # Час MAGSAC-бала включає час зіставлення.
        runs[spec.name] = (MatcherRun(points, seconds), GeometryRun(np.asarray(scores, float), seconds + geo_seconds))
    return runs
