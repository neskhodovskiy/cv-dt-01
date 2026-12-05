"""Аналіз результатів: взаємодоповнюваність (4), сегментація проти матчера (5), значущість на test (6),
підгрупи (6.1), сила матчера (6.2) і підтвердження на всіх запитах (6.3)."""
import random
from importlib.metadata import version

import cv2
import numpy as np
import pandas as pd

from pipeline.matching import GEOMETRY, MATCHER
from research_fusion import calibrated_threshold, evidence_fusion, rank_fusion, variant_name
from research_matchers import ROTATION_BINS, rotation_bin, rotation_degrees
from research_semantic import built_up_fraction, class_ids, homography
from research_stats import adjust_family, compare, holm, mcnemar_exact, paired_bootstrap


def _compare_all(exp, planned, methods):
    """Парні порівняння (a − b) запланованих пар методів; поправка Голма для всієї сім'ї."""
    comparisons = []
    for a, b, label, queries in planned:
        if queries:
            item = compare(methods[a], a, methods[b], b, queries, seed=exp.cfg.SEED, samples=exp.cfg.BOOTSTRAP_SAMPLES)
            item["label"] = label
            comparisons.append(item)
    adjust_family(comparisons, exp.cfg.SIGNIFICANCE_LEVEL)
    return comparisons


def _top1_by_query(item):
    return {row["query"]: row["metrics"]["Top-1"] for row in item["queries"]}


# --- Етап 4. Взаємодоповнюваність -------------------------------------------------------

def resolved_ranks(method, name, seed):
    """Один відтворюваний цілий ранг із меж нічиєї на метод і запит, спільний для всіх K."""
    return {row["query"]: random.Random(f'{seed}:{name}:{row["query"]}').randint(row["rank_min"], row["rank_max"])
            for row in method["queries"]}


def complementarity(matcher, segment, matcher_name, segment_name, seed):
    """Скільки пропусків матчера на Top-K відновлює Top-5 сегментації та порівняння на однакових K."""
    matcher_ranks = resolved_ranks(matcher, matcher_name, seed)
    segment_ranks = resolved_ranks(segment, segment_name, seed)
    assert matcher_ranks.keys() == segment_ranks.keys()
    queries = list(matcher_ranks)
    r = np.array([matcher_ranks[q] for q in queries])
    s = np.array([segment_ranks[q] for q in queries])
    report = {}
    for k in (1, 3, 5):
        hit, seg_hit = r <= k, s <= k
        miss = ~hit
        recovered = miss & (s <= 5)
        misses, recovered_count = int(miss.sum()), int(recovered.sum())
        report[f"Top-{k}"] = {
            "matcher_misses": misses,
            "recovered_by_segmentation_top5": recovered_count,
            "recovery_rate": recovered_count / misses if misses else None,
            "recovered_at_same_k": int((miss & seg_hit).sum()),
            "both_miss_at_same_k": int((miss & ~seg_hit).sum()),
            "matcher_only_at_same_k": int((hit & ~seg_hit).sum()),
            "both_hit_at_same_k": int((hit & seg_hit).sum()),
            "union_recall_same_k": float((hit | seg_hit).mean()),
            "recovered_queries": [queries[i] for i in np.flatnonzero(recovered)],
        }
    return report


def run_complementarity(exp, segmentation_methods, selected):
    """Звіти для LoMa-R і LoMa-R + MAGSAC проти обраного методу сегментації: {матчер: звіт}."""
    reports = {}
    for stage, matcher in (("stage1", MATCHER), ("stage2", GEOMETRY)):
        report = complementarity(exp.results[stage][matcher], segmentation_methods[selected],
                                 matcher, selected, exp.cfg.SEED)
        exp.results["stage4"][matcher] = {selected: report}
        reports[matcher] = report
    return reports


def complementarity_table(report):
    return pd.DataFrame.from_dict(report, orient="index").drop(columns=["recovered_queries"])


# --- Етап 5. Найкраща сегментація проти матчера -----------------------------------------

def segmentation_vs_matcher(exp, segmentation_methods, selected):
    baseline = exp.results["stage1"][MATCHER]
    alternative = segmentation_methods[selected]
    comparison = {MATCHER: baseline, selected: alternative}
    delta = {k: alternative["metrics"][k] - baseline["metrics"][k] for k in baseline["metrics"]}
    exp.results["stage5"] = {
        "methods": comparison,
        "selected_segmentation": selected,
        "delta_segmentation_vs_loma": delta,
        "time_ratio_segmentation_vs_loma": alternative["timing"]["total_s"] / baseline["timing"]["total_s"],
    }
    return comparison, pd.DataFrame([delta], index=[f"{selected} − LoMa-R"])


# --- Етап 6. Статистична значущість на test ---------------------------------------------

def evaluated_methods(exp, segmentation_methods):
    """Усі оцінені методи за назвою (для запланованих порівнянь)."""
    r = exp.results
    return {**r["stage1"], **r["stage2"], **segmentation_methods,
            **r.get("stage3_semantic", {}), **r.get("stage3_guided", {}),
            **r.get("stage3_layout", {}), **r["stage3_fusion"]}


def planned_comparisons(exp, semantic_winner, fusion, selected_segmentation):
    """Заплановані порівняння (a, b, опис); переможці обрані лише за dev."""
    planned = [(GEOMETRY, MATCHER, "MAGSAC проти матчера")]
    if semantic_winner:
        planned.append((semantic_winner, GEOMETRY, "Семантична перевірка (dev) проти MAGSAC"))
    planned += [(name, GEOMETRY, "Ключові точки за сегментацією проти MAGSAC")
                for name in exp.results.get("stage3_guided", {}) if "MAGSAC" in name]
    planned += [(winner, GEOMETRY, f"Об'єднання {family} (dev) проти MAGSAC")
                for family, winner in fusion.family_winners.items()]
    planned += [(fusion.winner, MATCHER, "Загальний переможець об'єднання (dev) проти матчера"),
                (selected_segmentation, MATCHER, "Сегментація (dev) проти матчера")]
    return planned


def test_significance(exp, planned, methods):
    """Парний бутстреп і тест Мак-Немара на test-запитах з поправкою Голма."""
    queries = exp.test_queries
    comparisons = _compare_all(exp, [(a, b, label, queries) for a, b, label in planned], methods)
    exp.results["significance"] = {
        "split": "test", "queries": len(queries), "level": exp.cfg.SIGNIFICANCE_LEVEL,
        "correction": "Holm", "comparisons": comparisons,
        "noise_floor_top1": exp.results.get("stability", {}).get("max_abs_top1_delta")}
    return comparisons


def significance_table(comparisons):
    rows = {}
    for item in comparisons:
        row = {}
        for metric, test in item["bootstrap"].items():
            row[f"Δ {metric}"] = test["delta"]
            row[f"{metric} 95% ДІ"] = f'[{test["ci_low"]:+.3f}, {test["ci_high"]:+.3f}]'
            row[f"{metric} p (Голм)"] = test["p_holm"]
        row["Мак-Немар: лише a / лише b"] = f'{item["mcnemar_top1"]["only_a"]} / {item["mcnemar_top1"]["only_b"]}'
        row["Мак-Немар p (Голм)"] = item["mcnemar_top1"]["p_holm"]
        rows[f'{item["label"]}: {item["a"]} − {item["b"]}'] = row
    return pd.DataFrame(rows).T


# --- Етап 6.1. Підгрупи запитів ---------------------------------------------------------

def define_strata(exp, geometry, segmenters):
    """Підгрупи test-запитів, визначені без правильних відповідей: сила геометрії та частка забудови."""
    cfg = exp.cfg
    threshold = cfg.STRATUM_INLIERS
    best_inliers = {q.name: float(row.max())
                    for (q, _), row in zip(exp.groups, np.asarray(geometry.scores, float))}
    test = exp.test_queries
    strata = {f"слабкі докази (< {threshold} інлаєрів)": [q for q in test if best_inliers[q] < threshold],
              f"сильні докази (≥ {threshold} інлаєрів)": [q for q in test if best_inliers[q] >= threshold]}
    definitions = {"stratum_inliers": threshold}
    segmenter = segmenters.get(cfg.STRATA_SEGMENTER)
    built_ids = class_ids(segmenter.labels, cfg.BUILT_UP_CLASSES) if segmenter else []
    if segmenter and built_ids and all(q.name in segmenter.masks for q, _ in exp.groups):
        # Частка пікселів забудови в масці запиту; межа — медіана всіх запитів.
        built = {q.name: built_up_fraction(segmenter.masks[q.name][0], built_ids, segmenter.unknown)
                 for q, _ in exp.groups}
        median = float(np.median(list(built.values())))
        strata["більше забудови (≥ медіани)"] = [q for q in test if built[q] >= median]
        strata["менше забудови (< медіани)"] = [q for q in test if built[q] < median]
        definitions.update(built_up_segmenter=cfg.STRATA_SEGMENTER,
                           built_up_classes={str(i): segmenter.labels[i] for i in built_ids},
                           built_up_median=median)
    return strata, definitions


def stratified_significance(exp, planned, methods, strata, definitions):
    """Ті самі заплановані порівняння в кожній підгрупі; поправка Голма для всіх підгруп разом."""
    comparisons = []
    for stratum, queries in strata.items():
        if not queries:
            continue
        for a, b, label in planned:
            item = compare(methods[a], a, methods[b], b, queries, seed=exp.cfg.SEED, samples=exp.cfg.BOOTSTRAP_SAMPLES)
            item.update(label=label, stratum=stratum)
            comparisons.append(item)
    adjust_family(comparisons, exp.cfg.SIGNIFICANCE_LEVEL)
    exp.results["significance_strata"] = {
        "split": "test", "level": exp.cfg.SIGNIFICANCE_LEVEL, "correction": "Holm (усі підгрупи)",
        "definitions": definitions, "sizes": {k: len(v) for k, v in strata.items()}, "comparisons": comparisons}
    return comparisons


def strata_table(comparisons):
    rows = {}
    for item in comparisons:
        top1 = item["bootstrap"]["Top-1"]
        rows[f'{item["stratum"]} | {item["label"]}'] = {
            "запитів": item["queries"], "Top-1 a": top1["a"], "Top-1 b": top1["b"], "Δ Top-1": top1["delta"],
            "Top-1 p (Голм)": top1["p_holm"], "Δ MRR": item["bootstrap"]["MRR"]["delta"],
            "MRR p (Голм)": item["bootstrap"]["MRR"]["p_holm"], "Δ Top-5": item["bootstrap"]["Top-5"]["delta"],
            "Top-5 p (Голм)": item["bootstrap"]["Top-5"]["p_holm"]}
    return pd.DataFrame(rows).T


# --- Етап 6.2. Сила матчера та користь сегментації --------------------------------------

def _rotation_bins(exp, loma_run):
    """Кут повороту запиту відносно правильного кандидата з гомографії LoMa-R (2048 точок)."""
    cv2.setRNGSeed(exp.cfg.SEED)
    rotation = {}
    for index, (query, _) in enumerate(exp.groups):
        j = int(np.flatnonzero(exp.correct[index])[0])
        h, inliers = homography(*loma_run.points[index][j])
        rotation[query.name] = (rotation_degrees(h) if h is not None and inliers.sum() >= exp.cfg.STRATUM_INLIERS
                                else None)
    return rotation, {q: rotation_bin(a) for q, a in rotation.items()}


def matcher_strength(exp, config, loma_run, geometry, extra, seg_scores, seg_times):
    """MAGSAC і два зафіксовані до прогону об'єднання для матчерів різної сили; порівняння на test."""
    cfg, results = exp.cfg, exp.results
    seg_name = cfg.STRENGTH_SEGMENTATION
    assert seg_name in seg_scores, f"Немає балу {seg_name}"
    seg_values = np.asarray(seg_scores[seg_name], float)
    seg_time = np.asarray(seg_times[seg_name], float)
    reference_name = f"LoMa-R ({config.num_keypoints} точок)"
    inputs = {reference_name: (np.asarray(geometry.scores, float), loma_run.seconds + geometry.seconds),
              **{name: (geo.scores, geo.seconds) for name, (_, geo) in extra.items()}}
    reference_best = inputs[reference_name][0].max(1)
    rank_label = variant_name("rank", {"alpha": cfg.STRENGTH_RANK_ALPHA})

    methods, info, planned = {}, {}, []
    for name, (geo, seconds) in inputs.items():
        best = geo.max(1)
        # Поріг шлюзу переноситься за квантилем: та сама частка «слабких» dev-запитів, що в LoMa-R.
        threshold, reference_share = calibrated_threshold(reference_best[exp.dev_mask], best[exp.dev_mask],
                                                          cfg.STRENGTH_EVIDENCE_INLIERS)
        if name == reference_name:
            threshold = cfg.STRENGTH_EVIDENCE_INLIERS
        evidence_label = variant_name("evidence", {"weight": cfg.STRENGTH_EVIDENCE_WEIGHT, "inliers": threshold})
        base = f"{name} + MAGSAC"
        names = {"base": base, "rank": f"{base} + {seg_name} | {rank_label}",
                 "evidence": f"{base} + {seg_name} | {evidence_label}"}
        methods[base] = exp.evaluate(geo, seconds)
        methods[names["rank"]] = exp.evaluate(rank_fusion(geo, seg_values, cfg.STRENGTH_RANK_ALPHA), seconds + seg_time)
        methods[names["evidence"]] = exp.evaluate(
            evidence_fusion(geo, seg_values, cfg.STRENGTH_EVIDENCE_WEIGHT, threshold), seconds + seg_time)
        if name in extra:
            raw = extra[name][0]
            methods[name] = exp.evaluate([[len(p[0]) for p in row] for row in raw.points], raw.seconds)
        weak = best < threshold
        info[name] = {
            "methods": names, "evidence_inliers": int(threshold), "reference_weak_share_dev": reference_share,
            "weak_share_dev": float(weak[exp.dev_mask].mean()), "weak_share_test": float(weak[exp.test_mask].mean()),
            "weak_queries_test": [q.name for (q, _), w, t in zip(exp.groups, weak, exp.test_mask) if w and t],
            "mean_inliers_correct": float(geo[exp.correct].mean()),
            "mean_inliers_other": float(geo[~exp.correct].mean()),
            "mean_ms": float(np.mean(seconds) * 1000)}
        planned += [(names["rank"], base, f"{name}: рангове об'єднання проти MAGSAC"),
                    (names["evidence"], base, f"{name}: шлюз за інлаєрами проти MAGSAC")]

    # LightGlue-детектори не інваріантні до повороту: Top-1 окремо за кутом повороту запиту.
    rotation, rotation_bins = _rotation_bins(exp, loma_run)
    labels = [label for _, _, label in ROTATION_BINS] + [None]
    test = exp.test_queries

    def top1_by_bin(item):
        rows = _top1_by_query(item)
        out = {}
        for label in labels:
            values = [rows[q] for q in test if rotation_bins[q] == label]
            out[label or "невідомо"] = float(np.mean(values)) if values else None
        return out

    comparisons = []
    if test:
        comparisons = _compare_all(exp, [(a, b, label, test) for a, b, label in planned], methods)

    def weak_top1(item, queries):
        rows = _top1_by_query(item)
        return float(np.mean([rows[q] for q in queries])) if queries else None

    for name, matcher in info.items():
        names, weak_queries = matcher["methods"], matcher["weak_queries_test"]
        matcher["weak_top1_test"] = {kind: weak_top1(methods[m], weak_queries) for kind, m in names.items()}
        matcher["top1_by_rotation_test"] = {kind: top1_by_bin(methods[m]) for kind, m in names.items()}

    results["config"].update(
        strength_loma_keypoints=list(cfg.STRENGTH_LOMA_KEYPOINTS), strength_lightglue=list(cfg.STRENGTH_LIGHTGLUE),
        strength_lightglue_keypoints=cfg.STRENGTH_LIGHTGLUE_KEYPOINTS, strength_segmentation=seg_name,
        strength_rank_alpha=cfg.STRENGTH_RANK_ALPHA, strength_evidence_weight=cfg.STRENGTH_EVIDENCE_WEIGHT,
        strength_evidence_inliers=cfg.STRENGTH_EVIDENCE_INLIERS)
    results["stage6_strength"] = methods
    results["strength"] = {
        "split": "test", "level": cfg.SIGNIFICANCE_LEVEL, "correction": "Holm", "segmentation": seg_name,
        "reference": reference_name, "matchers": info, "comparisons": comparisons,
        "versions": {p: version(p) for p in ("lightglue", "kornia")},
        "rotation": {"source": reference_name, "min_inliers": cfg.STRATUM_INLIERS,
                     "test_counts": {label or "невідомо": sum(rotation_bins[q] == label for q in test)
                                     for label in labels},
                     "degrees": rotation}}
    return results["strength"]


def strength_tables(results):
    """(зведення за матчерами на test, порівняння з поправкою Голма)."""
    methods, strength = results["stage6_strength"], results["strength"]
    rows = {}
    for name, info in strength["matchers"].items():
        test = {kind: methods[m]["split_metrics"].get("test", {}) for kind, m in info["methods"].items()}
        base_top1 = test["base"].get("Top-1", np.nan)
        rows[name] = {"Top-1 MAGSAC": test["base"].get("Top-1"),
                      "Δ rank": test["rank"].get("Top-1", np.nan) - base_top1,
                      "Δ шлюз": test["evidence"].get("Top-1", np.nan) - base_top1,
                      "поріг": info["evidence_inliers"], "слабкі (test)": info["weak_share_test"],
                      "мс/пара": info["mean_ms"]}
    return pd.DataFrame(rows).T, _comparison_table(strength["comparisons"])


def _comparison_table(comparisons, with_means=False):
    rows = {}
    for c in comparisons:
        top1, mrr = c["bootstrap"]["Top-1"], c["bootstrap"]["MRR"]
        row = {"запитів": c["queries"], "Top-1 a": top1["a"], "Top-1 b": top1["b"]} if with_means else {}
        row.update({"Δ Top-1": top1["delta"], "p (Голм)": top1["p_holm"], "Δ MRR": mrr["delta"],
                    "MRR p (Голм)": mrr["p_holm"],
                    "Мак-Немар": f'{c["mcnemar_top1"]["only_a"]} / {c["mcnemar_top1"]["only_b"]}'})
        rows[c["label"]] = row
    return pd.DataFrame(rows).T


# --- Етап 6.3. Підтвердження на всіх запитах --------------------------------------------

def top_k(scores, k):
    """Маска k кандидатів з найбільшими балами; нічиї — за порядком імен кандидатів."""
    order = np.argsort(-scores, axis=1, kind="stable")
    mask = np.zeros(scores.shape, bool)
    np.put_along_axis(mask, order[:, :k], True, axis=1)
    return mask


def run_confirmation(exp, loma_run, geometry, extra, seg_scores, seg_times):
    """Зафіксовані до прогону порівняння на всіх запитах; False — етап пропущено."""
    cfg, results = exp.cfg, exp.results
    results["stage6_confirm"], results["confirmation"] = {}, {}
    seg_name = cfg.STRENGTH_SEGMENTATION
    cheap_names = [f"{name} + LightGlue" for name in cfg.STRENGTH_LIGHTGLUE if f"{name} + LightGlue" in extra]
    if not cfg.CONFIRMATION or seg_name not in seg_scores or cfg.SHORTLIST_SEGMENTATION not in seg_scores:
        return False

    all_queries = exp.query_names()
    loma_geo = np.asarray(geometry.scores, float)
    loma_seconds = loma_run.seconds + geometry.seconds
    layout = np.asarray(seg_scores[seg_name], float)
    layout_seconds = np.asarray(seg_times[seg_name], float)
    confirm = results["stage6_confirm"]
    base = GEOMETRY

    # 1–2. Рангове об'єднання та шлюз за інлаєрами з параметрами, зафіксованими за прогонами 4–5.
    rank_name = f"{base} + {seg_name} | {variant_name('rank', {'alpha': cfg.STRENGTH_RANK_ALPHA})}"
    evidence_name = f"{base} + {seg_name} | " + variant_name(
        "evidence", {"weight": cfg.STRENGTH_EVIDENCE_WEIGHT, "inliers": cfg.STRENGTH_EVIDENCE_INLIERS})
    confirm[base] = exp.evaluate(loma_geo, loma_seconds)
    confirm[rank_name] = exp.evaluate(rank_fusion(loma_geo, layout, cfg.STRENGTH_RANK_ALPHA),
                                      loma_seconds + layout_seconds)
    confirm[evidence_name] = exp.evaluate(
        evidence_fusion(loma_geo, layout, cfg.STRENGTH_EVIDENCE_WEIGHT, cfg.STRENGTH_EVIDENCE_INLIERS),
        loma_seconds + layout_seconds)
    weak_queries = [q for q, best in zip(all_queries, loma_geo.max(1)) if best < cfg.STRATUM_INLIERS]
    planned = [(rank_name, base, "Рангове об'єднання проти MAGSAC (усі запити)", all_queries),
               (evidence_name, base, f"Шлюз за інлаєрами проти MAGSAC (< {cfg.STRATUM_INLIERS} інлаєрів)",
                weak_queries)]

    def rerank(mask, cheap):
        # Кандидатів зі списку впорядковує LoMa-R + MAGSAC; решта — нижче, за дешевим матчером.
        return np.where(mask, loma_geo + cheap.max() + 1, cheap)

    # 3. Короткий список: top-K дешевого матчера ∪ top-K сегментації проти top-K' лише матчера.
    shortlist_seg = np.asarray(seg_scores[cfg.SHORTLIST_SEGMENTATION], float)
    shortlist_seg_seconds = np.asarray(seg_times[cfg.SHORTLIST_SEGMENTATION], float)
    seg_top = top_k(shortlist_seg, cfg.SHORTLIST_K)
    shortlist_info, recall_tests = {}, []
    for cheap_name in cheap_names:
        cheap, cheap_seconds = extra[cheap_name][1].scores, extra[cheap_name][1].seconds
        lists = {"baseline": top_k(cheap, cfg.SHORTLIST_BASELINE_K), "union": top_k(cheap, cfg.SHORTLIST_K) | seg_top}
        names = {"baseline": f"{cheap_name} top-{cfg.SHORTLIST_BASELINE_K} → {base}",
                 "union": f"{cheap_name} top-{cfg.SHORTLIST_K} ∪ {cfg.SHORTLIST_SEGMENTATION} top-{cfg.SHORTLIST_K} → {base}"}
        info, hits = {"methods": names}, {}
        for kind, mask in lists.items():
            # Час: дешевий матчер на всіх кандидатах + LoMa-R лише на кандидатах зі списку (+ сегментація).
            seconds = cheap_seconds + loma_seconds * mask.ravel() + (shortlist_seg_seconds if kind == "union" else 0)
            confirm[names[kind]] = exp.evaluate(rerank(mask, cheap), seconds)
            hits[kind] = mask[exp.correct]  # Один правильний кандидат на запит, порядок запитів.
            info[kind] = {"recall": float(hits[kind].mean()), "mean_size": float(mask.sum(1).mean()),
                          "seconds_per_query": float(seconds.sum() / len(exp.groups))}
        recall_tests.append({
            "label": f"{cheap_name}: повнота списку", "a": names["union"], "b": names["baseline"],
            "bootstrap": paired_bootstrap(hits["union"], hits["baseline"], samples=cfg.BOOTSTRAP_SAMPLES, seed=cfg.SEED),
            "mcnemar": mcnemar_exact(hits["union"], hits["baseline"])})
        shortlist_info[cheap_name] = info
        planned.append((names["union"], names["baseline"],
                        f"{cheap_name}: об'єднаний список проти top-{cfg.SHORTLIST_BASELINE_K}", all_queries))
    # Окрема поправка Голма для тестів повноти списку.
    for test, adjusted in zip(recall_tests, holm([t["mcnemar"]["p_value"] for t in recall_tests])):
        test["mcnemar"]["p_holm"] = adjusted
        test["mcnemar"]["significant"] = adjusted < cfg.SIGNIFICANCE_LEVEL

    comparisons = _compare_all(exp, planned, confirm)
    results["config"].update(confirmation=cfg.CONFIRMATION, shortlist_segmentation=cfg.SHORTLIST_SEGMENTATION,
                             shortlist_k=cfg.SHORTLIST_K, shortlist_baseline_k=cfg.SHORTLIST_BASELINE_K)
    results["confirmation"] = {
        "split": "all", "queries": len(all_queries), "level": cfg.SIGNIFICANCE_LEVEL, "correction": "Holm",
        "segmentation": seg_name, "rank_alpha": cfg.STRENGTH_RANK_ALPHA,
        "evidence_weight": cfg.STRENGTH_EVIDENCE_WEIGHT, "evidence_inliers": cfg.STRENGTH_EVIDENCE_INLIERS,
        "stratum_inliers": cfg.STRATUM_INLIERS, "weak_queries": len(weak_queries),
        "methods": {"base": base, "rank": rank_name, "evidence": evidence_name},
        "shortlist": {"segmentation": cfg.SHORTLIST_SEGMENTATION, "k": cfg.SHORTLIST_K,
                      "baseline_k": cfg.SHORTLIST_BASELINE_K,
                      "loma_seconds_per_query": float(loma_seconds.sum() / len(exp.groups)),
                      "matchers": shortlist_info, "recall_tests": recall_tests},
        "comparisons": comparisons}
    return True


def confirmation_tables(results):
    """(порівняння з поправкою Голма, повнота та час коротких списків)."""
    confirmation = results["confirmation"]
    shortlist = pd.DataFrame({name: {"повнота top-5": info["baseline"]["recall"], "повнота ∪": info["union"]["recall"],
                                     "розмір ∪": info["union"]["mean_size"],
                                     "с/запит top-5": info["baseline"]["seconds_per_query"],
                                     "с/запит ∪": info["union"]["seconds_per_query"]}
                              for name, info in confirmation["shortlist"]["matchers"].items()}).T
    return _comparison_table(confirmation["comparisons"], with_means=True), shortlist
