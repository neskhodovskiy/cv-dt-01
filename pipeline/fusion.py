"""Об'єднання бала MAGSAC з балами сегментації (3.3) і вибір методу сегментації (3.4) за dev."""
from dataclasses import dataclass

import numpy as np

from pipeline.experiment import metric_delta
from pipeline.matching import GEOMETRY
from research_fusion import cross_fitted_logit, fusion_features, fusion_grid, variant_name
from research_stats import leader

SELECTION_CRITERION = ["Top-1", "MRR", "Top-5"]


@dataclass
class FusionSelection:
    best_by_method: dict   # {сімейство: {метод сегментації: найкращий варіант за dev}}
    family_winners: dict   # {сімейство: переможець за dev}
    winner: str            # загальний переможець за dev
    kept: set              # варіанти, для яких збережено повні ранги запитів


def _variants(exp, base, scores):
    """Усі варіанти об'єднання для одного методу сегментації: (сімейство, параметри, бали)."""
    cfg = exp.cfg
    variants = [(family, params, fn(base, scores))
                for family, params, fn in fusion_grid(cfg.ALPHA_VALUES, cfg.FUSION_WEIGHTS, cfg.GATE_THRESHOLDS,
                                                      cfg.EVIDENCE_THRESHOLDS, cfg.EVIDENCE_WEIGHTS)]
    info = None
    if exp.dev_mask.sum() >= cfg.LOGIT_FOLDS:
        # Навчене об'єднання: dev-бали — поза фолдом, test — моделлю, навченою на всьому dev.
        fused, info = cross_fitted_logit(fusion_features(base, scores), exp.correct, exp.dev_mask,
                                         l2=cfg.LOGIT_L2, folds=cfg.LOGIT_FOLDS, seed=cfg.SEED)
        variants.append(("logit", {"l2": cfg.LOGIT_L2}, fused))
    return variants, info


def run_fusion(exp, loma_run, geometry, seg_scores, seg_times):
    """Оцінює всі варіанти п'яти сімейств і вибирає переможців лише за dev."""
    cfg, results = exp.cfg, exp.results
    results["config"].update(evidence_thresholds=list(cfg.EVIDENCE_THRESHOLDS),
                             evidence_weights=list(cfg.EVIDENCE_WEIGHTS))
    fusion = results["stage3_fusion"] = {}
    results["fusion_models"] = {}
    base = np.asarray(geometry.scores, dtype=float)
    geometry_item = results["stage2"][GEOMETRY]
    fused_inputs = {}  # Бали й час кожного варіанта; рядки запитів відновлюються лише для dev-переможців.
    for name, scores in seg_scores.items():
        # Жодна модель не запускається повторно: використовуються вже обчислені бали й час.
        total = loma_run.seconds + geometry.seconds + seg_times[name]
        variants, logit_info = _variants(exp, base, np.asarray(scores, dtype=float))
        if logit_info is not None:
            results["fusion_models"][f"{GEOMETRY} + {name}"] = logit_info
        for family, params, fused in variants:
            item = exp.evaluate(fused, total)
            variant_key = f"{GEOMETRY} + {name} | {variant_name(family, params)}"
            fused_inputs[variant_key] = (np.asarray(fused, dtype=float), total)
            item.pop("queries")  # Сотні варіантів × усі запити не тримаються в пам'яті.
            item.update(family=family, params=params, matcher=GEOMETRY, segmentation_method=name)
            item["delta_vs_geometry"] = metric_delta(item, geometry_item)
            fusion[variant_key] = item

    # Вибір лише за dev: найкращий варіант для кожного сімейства й методу сегментації,
    # найкращий варіант кожного сімейства та загальний переможець.
    families = list(dict.fromkeys(v["family"] for v in fusion.values()))
    best_by_method = {family: {name: leader({k: v for k, v in fusion.items()
                                             if v["family"] == family and v["segmentation_method"] == name},
                                            split="dev")
                               for name in seg_scores} for family in families}
    family_winners = {family: leader({k: fusion[k] for k in best.values()}, split="dev")
                      for family, best in best_by_method.items()}
    winner = leader({k: fusion[k] for k in family_winners.values()}, split="dev")
    kept = {k for best in best_by_method.values() for k in best.values()}
    for k in kept:
        # Агрегатів достатньо; повні ранги — лише для dev-переможців.
        fusion[k]["queries"] = exp.evaluate(*fused_inputs[k])["queries"]
    results["fusion_selection"] = {"split": "dev", "criterion": SELECTION_CRITERION,
                                   "best_by_method": best_by_method, "family_winners": family_winners,
                                   "winner": winner}
    return FusionSelection(best_by_method, family_winners, winner, kept)


def select_segmentation(exp, segformer, sam3):
    """Незалежні методи сегментації (гістограми, RAG, розташування класів) і переможець за dev."""
    results = exp.results
    methods = {name: results["stage3"][name] for name in segformer.scores}
    methods.update({name: results["stage3_sam"][name] for name in sam3.scores})
    methods.update(results.get("stage3_layout", {}))
    winner = leader(methods, split="dev")
    results["segmentation_selection"] = {"winner": winner, "split": "dev", "criterion": SELECTION_CRITERION}
    return methods, winner
