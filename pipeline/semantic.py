"""Сегментація всередині зіставлення: семантична перевірка відповідностей (3.2.1),
вибір ключових точок за масками (3.2.2) і порівняння розташування класів без матчера (3.2.3)."""
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from pipeline.experiment import metric_delta, timing
from pipeline.matching import GEOMETRY, as_points, magsac_scores
from pipeline.segmentation import sam3_labels, segformer_labels
from research_semantic import LayoutBase, class_ids, prioritise_keypoints, semantic_scores
from research_stats import leader

MATCHER_VARIANTS = {"filtered_inliers": "семантичний фільтр", "consistent_inliers": "узгоджені інлаєри",
                    "excluded_inliers": "без нестабільних класів"}
SEGMENTATION_VARIANTS = {"warp_miou": "перенесення маски", "semantic_inlier_ratio": "частка узгоджених інлаєрів"}


@dataclass
class Segmenter:
    """Маски одного сегментатора та опис його класів для етапів 3.2.1–3.2.3 і 6.1."""
    name: str
    masks: dict      # {ім'я зображення: (зменшена карта класів, (висота, ширина))}
    labels: dict     # {номер класу: назва}
    unknown: int     # клас «фон/ігнорувати» або None
    excluded: list   # нестабільні (сезонні) класи з SEMANTIC_EXCLUDED_CLASSES
    times: list      # час сегментації кожної пари

    def covers(self, image_names):
        return all(name in self.masks for name in image_names)


# Моделі, у яких id2label у конфігурації не відповідає фактичному виходу (маски від цього не змінюються,
# тому поправка живе тут, а не в pipeline/segmentation.py, хеш якого входить у ключ кешу масок).
# IgorNer/segformer-b5-loveda видає сирі номери класів LoveDA, де 0 — «немає даних», а конфігурація
# підписує їх зі зсувом на один: вода виходить як «barren», забудова — як «road», дороги — як «water».
# Встановлено за масками кадрів UAV-VisLoc і за IoU 0,998 «background» у журналі навчання моделі
# (так поводиться лише клас «немає даних»). Індекс 6 охоплює рослинність загалом; окремого класу угідь немає.
LABEL_CORRECTIONS = {
    "IgorNer/segformer-b5-loveda": {0: "ignore", 1: "background", 2: "building", 3: "road",
                                    4: "water", 5: "barren", 6: "vegetation"},
}


def model_labels(model_id, revision):
    """{номер класу: назва} для SegFormer з урахуванням LABEL_CORRECTIONS."""
    if model_id in LABEL_CORRECTIONS:
        return dict(LABEL_CORRECTIONS[model_id])
    return segformer_labels(model_id, revision)


def unknown_label(labels):
    """Клас «фон/ігнорувати», якщо модель його має: такі пікселі не підтверджують і не спростовують клас.
    «ignore»/«unlabeled» мають перевагу над «background»."""
    for names in (("ignore", "unlabeled"), ("background",)):
        ids = class_ids(labels, names)
        if ids:
            return ids[0]
    return None


def describe_segmenters(exp, segformer, sam3):
    """{назва: Segmenter} для SegFormer і (якщо запускався) SAM3."""
    excluded = exp.cfg.SEMANTIC_EXCLUDED_CLASSES
    labels = model_labels(exp.cfg.SEGFORMER_MODEL, segformer.revision)
    segmenters = {"SegFormer": Segmenter("SegFormer", segformer.masks, labels, unknown_label(labels),
                                         class_ids(labels, excluded), segformer.times["SegFormer"])}
    if sam3.scores:
        labels = sam3_labels(exp.cfg.SAM3_CLASSES)
        segmenters["SAM3"] = Segmenter("SAM3", sam3.masks, labels, 0, class_ids(labels, excluded), sam3.times["SAM3"])
    return segmenters


# --- 3.2.1. Семантична перевірка відповідностей -----------------------------------------

@dataclass
class SemanticRun:
    seg_scores: dict   # бали сегментації для об'єднання 3.3
    seg_times: dict
    winner: str        # найкращий бал-матчер за dev


def _semantic_values(exp, segmenter, loma_run):
    """Семантичні ознаки кожної пари за класами кінцевих точок відповідностей LoMa-R."""
    values, seconds = [], []
    cv2.setRNGSeed(exp.cfg.SEED)
    for (query, candidates), row in tqdm(list(zip(exp.groups, loma_run.points)), desc=f"Семантика {segmenter.name}"):
        qmask, qhw = segmenter.masks[query.name]
        group_values = []
        for candidate, (a, b) in zip(candidates, row):
            cmask, chw = segmenter.masks[candidate.name]
            value, elapsed = exp.timed(semantic_scores, a, b, qmask, qhw, cmask, chw,
                                       segmenter.unknown, segmenter.excluded)
            group_values.append(value)
            seconds.append(elapsed)
        values.append(group_values)
    return values, np.asarray(seconds)


def run_semantic_verification(exp, segmenters, loma_run):
    """Бали-матчери (порівнюються з MAGSAC) і бали сегментації з класів кінцевих точок відповідностей."""
    results = exp.results
    geometry_item = results["stage2"][GEOMETRY]
    results["stage3_semantic"], results["semantic_config"], results["semantic_diagnostics"] = {}, {}, {}
    seg_scores, seg_times = {}, {}
    for model, segmenter in segmenters.items():
        if not segmenter.covers(exp.image_names):
            print(f"{model}: маски відсутні (кеш без масок); семантичну перевірку пропущено.")
            continue
        results["semantic_config"][model] = {
            "unknown_label": segmenter.unknown,
            "excluded_classes": {str(i): segmenter.labels[i] for i in segmenter.excluded}}
        values, seconds = _semantic_values(exp, segmenter, loma_run)

        def field(name):
            return np.asarray([[v[name] for v in row] for row in values], dtype=float)

        # Бали-матчери: час LoMa-R + сегментація + семантична перевірка.
        matcher_time = loma_run.seconds + seconds + np.asarray(segmenter.times)
        for name, label in MATCHER_VARIANTS.items():
            if name == "excluded_inliers" and not segmenter.excluded:
                continue
            item = exp.evaluate(field(name), matcher_time)
            item.update(kind="matcher", score=name, segmentation_method=model, semantic_timing=timing(seconds))
            item["delta_vs_geometry"] = metric_delta(item, geometry_item)
            results["stage3_semantic"][f"{GEOMETRY} + {model}: {label}"] = item

        # Бали сегментації: окремі методи для об'єднання 3.3.
        for name, label in SEGMENTATION_VARIANTS.items():
            key = f"{model} ({label})"
            seg_scores[key] = field(name).tolist()
            seg_times[key] = np.asarray(segmenter.times) + seconds
            item = exp.evaluate(seg_scores[key], seg_times[key])
            item.update(kind="segmentation", score=name, segmentation_method=model, semantic_timing=timing(seconds))
            results["stage3_semantic"][key] = item

        # Чи відрізняють семантичні ознаки правильного кандидата від інших (середні значення за парами).
        matches_count = np.maximum(field("matches"), 1)
        diagnostics = {"conflict_rate": field("conflicting_matches") / matches_count,
                       "agreement_rate": field("agreeing_matches") / matches_count,
                       "semantic_inlier_ratio": field("semantic_inlier_ratio"),
                       "warp_miou": field("warp_miou"), "warp_overlap": field("warp_overlap")}
        results["semantic_diagnostics"][model] = {
            name: {"correct": float(value[exp.correct].mean()), "other": float(value[~exp.correct].mean())}
            for name, value in diagnostics.items()}

    # Найкращий бал-матчер обирається лише за dev.
    matchers = {k: v for k, v in results["stage3_semantic"].items() if v["kind"] == "matcher"}
    winner = leader(matchers, split="dev") if matchers else None
    results["semantic_selection"] = {"split": "dev", "criterion": ["Top-1", "MRR", "Top-5"], "winner": winner}
    return SemanticRun(seg_scores, seg_times, winner)


def semantic_diagnostics_table(results):
    return pd.DataFrame({(m, k): v for m, d in results["semantic_diagnostics"].items() for k, v in d.items()}).T


# --- 3.2.2. Вибір ключових точок за сегментацією ----------------------------------------

def run_guided_keypoints(exp, segmenters, config, loma_run, geometry):
    """LoMa-R із ключовими точками, відібраними спершу поза нестабільними класами (маски GUIDED_SEGMENTER)."""
    from loma import LoMa
    from loma.loma import filter_matches, to_pixel_coords

    cfg, results = exp.cfg, exp.results
    assert cfg.KEYPOINT_POOL >= config.num_keypoints
    results["stage3_guided"], results["guided_diagnostics"] = {}, {}
    guided = segmenters.get(cfg.GUIDED_SEGMENTER)
    results["config"].update(guided_segmenter=cfg.GUIDED_SEGMENTER, keypoint_pool=cfg.KEYPOINT_POOL)
    if guided is None or not guided.covers(exp.image_names) or not guided.excluded:
        print(f"{cfg.GUIDED_SEGMENTER}: немає масок або нестабільних класів; етап пропущено.")
        return False

    torch.manual_seed(cfg.SEED)
    model = LoMa(config).eval()

    def features(path):
        # Те саме, що LoMa.detect_and_describe, але з більшого пулу та з пріоритетом стабільних класів.
        keypoints = model._detector.detect_from_path(str(path), num_keypoints=cfg.KEYPOINT_POOL)["keypoints"]
        chosen, stable = prioritise_keypoints(keypoints[0].float().cpu().numpy(), guided.masks[path.name][0],
                                              guided.excluded, config.num_keypoints)
        keypoints = keypoints[:, torch.as_tensor(chosen, device=keypoints.device)]
        descriptions = model._descriptor.describe_keypoints_from_path(str(path), keypoints)["descriptions"]
        with Image.open(path) as image:
            w, h = image.size
        return keypoints, descriptions, h, w, stable / max(len(chosen), 1)

    def match(fa, fb):
        ka, da, h1, w1, _ = fa
        kb, db, h2, w2, _ = fb
        m0, *_ = filter_matches(model(ka, kb, da, db)["scores"], config.filter_threshold)
        valid = m0[0] > -1
        i, j = torch.where(valid)[0], m0[0][valid]
        return as_points((to_pixel_coords(ka[0][i], h1, w1).cpu().numpy(),
                          to_pixel_coords(kb[0][j], h2, w2).cpu().numpy()))

    # Ознаки запиту обчислюються один раз на групу; їх час розподіляється між кандидатами.
    points, seconds, stable_share = [], [], {"query": [], "candidate": []}
    with torch.inference_mode():
        match(features(exp.groups[0][0]), features(exp.groups[0][1][0]))  # Прогрів
        for query, candidates in tqdm(exp.groups, desc=f"LoMa-R, ключові точки {cfg.GUIDED_SEGMENTER}"):
            query_features, query_elapsed = exp.timed(features, query)
            stable_share["query"].append(query_features[-1])
            row = []
            for candidate in candidates:
                candidate_features, elapsed = exp.timed(features, candidate)
                pair, match_elapsed = exp.timed(match, query_features, candidate_features)
                stable_share["candidate"].append(candidate_features[-1])
                row.append(pair)
                seconds.append(elapsed + match_elapsed + query_elapsed / len(candidates))
            points.append(row)
    del model
    exp.free_memory()

    geo, geo_seconds = magsac_scores(exp, points)
    base_time = np.asarray(guided.times) + np.asarray(seconds)
    raw_name = f"LoMa-R (ключові точки {cfg.GUIDED_SEGMENTER})"
    name = f"LoMa-R + MAGSAC (ключові точки {cfg.GUIDED_SEGMENTER})"
    results["stage3_guided"][raw_name] = exp.evaluate([[len(p[0]) for p in row] for row in points], base_time)
    item = exp.evaluate(geo, base_time + geo_seconds)
    item["delta_vs_geometry"] = metric_delta(item, results["stage2"][GEOMETRY])
    results["stage3_guided"][name] = item

    # Діагностика: частка стабільних точок і кількість відповідностей / інлаєрів у правильних парах.
    baseline_matches = np.asarray([[len(p[0]) for p in row] for row in loma_run.points], float)
    guided_matches = np.asarray([[len(p[0]) for p in row] for row in points], float)
    results["guided_diagnostics"] = {
        "stable_keypoint_share": {k: float(np.mean(v)) for k, v in stable_share.items()},
        "mean_matches": {"baseline": float(baseline_matches.mean()), "guided": float(guided_matches.mean())},
        "mean_matches_correct": {"baseline": float(baseline_matches[exp.correct].mean()),
                                 "guided": float(guided_matches[exp.correct].mean())},
        "mean_inliers_correct": {"baseline": float(np.asarray(geometry.scores, float)[exp.correct].mean()),
                                 "guided": float(np.asarray(geo, float)[exp.correct].mean())},
    }
    return True


def guided_diagnostics_table(results):
    return pd.DataFrame(results["guided_diagnostics"]).T


# --- 3.2.3. Порівняння розташування класів без матчера ----------------------------------

@dataclass
class LayoutRun:
    scores: dict
    times: dict


def run_layout(exp, segmenters):
    """Максимальна каппа Коена збігу класів за всіх зсувів і поворотів запиту (окремий метод сегментації)."""
    cfg, results = exp.cfg, exp.results
    results["config"].update(layout_size=cfg.LAYOUT_SIZE, layout_scales=list(cfg.LAYOUT_SCALES),
                             layout_angles=list(cfg.LAYOUT_ANGLES), layout_min_overlap=cfg.LAYOUT_MIN_OVERLAP)
    results["stage3_layout"] = {}
    scores, times = {}, {}
    for model, segmenter in segmenters.items():
        if not segmenter.covers(exp.image_names):
            print(f"{model}: маски відсутні; порівняння розташування пропущено.")
            continue
        values, seconds = [], []
        for query, candidates in tqdm(exp.groups, desc=f"Розташування {model}"):
            # Спектри поворотів запиту обчислюються один раз на групу; їх час ділиться між кандидатами.
            base, base_elapsed = exp.timed(LayoutBase, segmenter.masks[query.name][0], sorted(segmenter.labels),
                                           cfg.LAYOUT_SIZE, cfg.LAYOUT_ANGLES, cfg.LAYOUT_SCALES,
                                           segmenter.unknown, cfg.LAYOUT_MIN_OVERLAP)
            row = []
            for candidate in candidates:
                value, elapsed = exp.timed(base.score, segmenter.masks[candidate.name][0])
                row.append(value)
                seconds.append(elapsed + base_elapsed / len(candidates))
            values.append(row)
        key = f"{model} (розташування класів)"
        scores[key] = values
        times[key] = np.asarray(segmenter.times) + np.asarray(seconds)
        item = exp.evaluate(values, times[key])
        item.update(kind="segmentation", segmentation_method=model, layout_timing=timing(seconds))
        layout_values = np.asarray(values)
        item["diagnostics"] = {"correct": float(layout_values[exp.correct].mean()),
                               "other": float(layout_values[~exp.correct].mean())}
        results["stage3_layout"][key] = item
    return LayoutRun(scores, times)
