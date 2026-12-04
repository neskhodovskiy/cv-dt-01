"""Fusion of matcher (MAGSAC inlier) scores with segmentation similarity scores.

Every function works on per-query groups: arrays of shape (queries, candidates).
Fused scores are compared only within a query, so per-query normalisation is valid.
Pure numpy/scipy so fusion can be re-run on stored results without a GPU.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import rankdata


def zscore_rows(x):
    """Standardise each query's candidate scores; constant rows become zeros."""
    x = np.asarray(x, dtype=float)
    std = x.std(axis=1, keepdims=True)
    return np.divide(x - x.mean(axis=1, keepdims=True), std, out=np.zeros_like(x), where=std > 0)


def rank_fusion(geometry, segmentation, alpha):
    """Original method: weighted average of within-query ranks (ties averaged)."""
    return np.array([(1 - alpha) * rankdata(g, method="average") + alpha * rankdata(s, method="average")
                     for g, s in zip(np.asarray(geometry, float), np.asarray(segmentation, float))])


def score_fusion(geometry, segmentation, weight):
    """z(log(1 + inliers)) + weight * z(segmentation) within each query.

    Standardisation puts both signals on one scale but removes the absolute inlier
    margin (100 vs 10 and 6 vs 5 both give a clear z leader); gated and learned
    fusion use the margin explicitly.
    """
    return zscore_rows(np.log1p(np.asarray(geometry, float))) + weight * zscore_rows(segmentation)


def confidence_ratio(geometry):
    """Matcher confidence per query: (best + 1) / (second best + 1) inlier count."""
    top = np.sort(np.asarray(geometry, float), axis=1)
    return (top[:, -1] + 1) / (top[:, -2] + 1)


def gated_fusion(geometry, segmentation, weight, threshold):
    """Matcher ordering for confident queries, score fusion for the rest."""
    confident = confidence_ratio(geometry) >= threshold
    matcher = zscore_rows(np.log1p(np.asarray(geometry, float)))
    return np.where(confident[:, None], matcher, score_fusion(geometry, segmentation, weight))


def evidence_fusion(geometry, segmentation, weight, threshold):
    """Matcher ordering when the best candidate has at least ``threshold`` inliers.

    Below it the matcher has no geometric evidence (a handful of inliers is noise for
    every candidate), so the query is ranked by score fusion with segmentation weight
    ``weight``; a large weight means segmentation alone.
    """
    weak = np.asarray(geometry, float).max(axis=1) < threshold
    matcher = zscore_rows(np.log1p(np.asarray(geometry, float)))
    return np.where(weak[:, None], score_fusion(geometry, segmentation, weight), matcher)


def calibrated_threshold(reference_best, target_best, reference_threshold):
    """Inlier threshold for another matcher that marks the same share of queries as weak.

    ``reference_best`` and ``target_best`` are each query's best inlier count for the
    reference matcher and the target matcher. Inlier counts of different matchers are on
    different scales, so the reference threshold is transferred by quantile: the result
    is the integer threshold whose weak share (best < threshold) is closest to the
    reference's; ties go to the lower threshold. Correctness is never used.
    """
    reference_best, target_best = np.asarray(reference_best, float), np.asarray(target_best, float)
    share = float(np.mean(reference_best < reference_threshold))
    options = np.arange(1, int(target_best.max()) + 2)
    shares = np.array([np.mean(target_best < t) for t in options])
    return int(options[np.argmin(np.abs(shares - share))]), share


# --- Learned fusion: conditional logit (softmax over each query's candidates) ----------

FEATURES = ("z_log_inliers", "z_segmentation", "log_inliers_minus_best", "segmentation_minus_best",
            "z_segmentation_x_uncertainty", "z_log_inliers_x_uncertainty")


def fusion_features(geometry, segmentation):
    """Candidate features (queries, candidates, features); uncertainty = 1 / confidence ratio."""
    log_geo = np.log1p(np.asarray(geometry, float))
    seg = np.asarray(segmentation, float)
    z_geo, z_seg = zscore_rows(log_geo), zscore_rows(seg)
    uncertainty = (1 / confidence_ratio(geometry))[:, None] * np.ones_like(log_geo)
    return np.stack([z_geo, z_seg, log_geo - log_geo.max(1, keepdims=True), seg - seg.max(1, keepdims=True),
                     z_seg * uncertainty, z_geo * uncertainty], axis=-1)


def fit_conditional_logit(features, correct, l2=1.0):
    """Fit weights maximising the softmax probability of the correct candidate per query.

    ``correct`` is a boolean (queries, candidates) array with one True per row.
    The L2 penalty is scaled by the number of queries so it does not depend on dev size.
    """
    features = np.asarray(features, float)
    correct = np.asarray(correct, bool)
    if features.shape[:2] != correct.shape or not np.all(correct.sum(1) == 1):
        raise ValueError("need one correct candidate per query and matching shapes")
    n = len(features)
    if n == 0:
        raise ValueError("cannot fit fusion without queries")
    target = features[correct]  # (queries, features)

    def loss(w):
        logits = features @ w
        log_z = logsumexp(logits, axis=1)
        probs = np.exp(logits - log_z[:, None])
        value = np.mean(log_z - target @ w) + l2 * (w @ w) / (2 * n)
        grad = np.mean(np.einsum("qc,qcf->qf", probs, features) - target, axis=0) + l2 * w / n
        return value, grad

    result = minimize(loss, np.zeros(features.shape[-1]), jac=True, method="L-BFGS-B")
    return result.x, {"converged": bool(result.success), "loss": float(result.fun), "iterations": int(result.nit)}


def logit_fusion(geometry, segmentation, weights):
    return fusion_features(geometry, segmentation) @ np.asarray(weights, float)


def cross_fitted_logit(features, correct, fit_mask, l2=1.0, folds=5, seed=0):
    """Learned fusion scores that are honest on the fitting (dev) queries.

    Queries in ``fit_mask`` get out-of-fold scores from ``folds`` models trained on the
    other dev folds, so their metrics can be compared with untrained fusion variants.
    All other (test) queries are scored by one model fitted on every dev query.
    """
    features, correct, fit_mask = np.asarray(features, float), np.asarray(correct, bool), np.asarray(fit_mask, bool)
    dev = np.flatnonzero(fit_mask)
    if len(dev) < 2:
        raise ValueError("need at least two dev queries for learned fusion")
    folds = min(folds, len(dev))
    assignment = np.empty(len(dev), dtype=int)
    assignment[np.random.default_rng(seed).permutation(len(dev))] = np.arange(len(dev)) % folds
    scores = np.zeros(correct.shape)
    for fold in range(folds):
        train, held = dev[assignment != fold], dev[assignment == fold]
        weights, _ = fit_conditional_logit(features[train], correct[train], l2)
        scores[held] = features[held] @ weights
    weights, info = fit_conditional_logit(features[dev], correct[dev], l2)
    rest = ~fit_mask
    scores[rest] = features[rest] @ weights
    info.update(weights=dict(zip(FEATURES, map(float, weights))), folds=folds)
    return scores, info


def fusion_grid(alpha_values, weights, thresholds, evidence_thresholds=(), evidence_weights=()):
    """Named fusion variants (family, parameters, function) without the learned one."""
    grid = [("rank", {"alpha": a}, lambda g, s, a=a: rank_fusion(g, s, a)) for a in alpha_values]
    grid += [("zscore", {"weight": w}, lambda g, s, w=w: score_fusion(g, s, w)) for w in weights]
    grid += [("gated", {"weight": w, "threshold": t}, lambda g, s, w=w, t=t: gated_fusion(g, s, w, t))
             for w in weights for t in thresholds]
    grid += [("evidence", {"weight": w, "inliers": t}, lambda g, s, w=w, t=t: evidence_fusion(g, s, w, t))
             for w in evidence_weights for t in evidence_thresholds]
    return grid


def variant_name(family, params):
    labels = {"alpha": "α", "weight": "w", "threshold": "поріг", "inliers": "мін. інлаєрів", "l2": "L2"}
    inside = ", ".join(f"{labels.get(k, k)}={v:g}" for k, v in params.items())
    return f"{family} ({inside})" if inside else family
