"""Dev/test split, reproducibility checks and paired significance tests.

All functions are pure (numpy/scipy only) so they can be unit-tested without a GPU
and re-applied to stored ``results.json`` files.
"""
import hashlib
import random

import numpy as np
from scipy.stats import binomtest

METRICS = ("Top-1", "Top-3", "Top-5", "MRR")


# --- Dev/test split -----------------------------------------------------------------

def split_of(query_name, dev_fraction, seed):
    """Assign a query to 'dev' or 'test' by a seeded hash of its file name.

    Membership depends only on the name, the fraction and the seed, so a query stays
    in the same split when LIMIT changes or the run is repeated on other hardware.
    """
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be strictly between 0 and 1")
    digest = hashlib.sha256(f"{seed}:{query_name}".encode("utf-8")).digest()
    return "dev" if int.from_bytes(digest[:8], "big") / 2 ** 64 < dev_fraction else "test"


def make_split(query_names, dev_fraction, seed):
    """Map query names to 'dev'/'test'. A part may be empty for very small LIMIT values."""
    return {name: split_of(name, dev_fraction, seed) for name in query_names}


def split_metrics(rows, split):
    """Mean expected metrics of evaluated query rows for each split."""
    out = {}
    for part in ("dev", "test"):
        selected = [row for row in rows if split.get(row["query"]) == part]
        out[part] = ({k: float(np.mean([row["metrics"][k] for row in selected])) for k in METRICS}
                     if selected else {k: None for k in METRICS})
        out[part]["queries"] = len(selected)
    return out


def leader(methods, split=None, criterion=("Top-1", "MRR", "Top-5")):
    """Lexicographic best method; on a split's metrics when ``split`` is given."""
    def metrics(item):
        return item["split_metrics"][split] if split else item["metrics"]
    return max(methods, key=lambda name: tuple(metrics(methods[name])[k] for k in criterion))


# --- Per-query values -----------------------------------------------------------------

def resolved_rank(row, method_name, seed):
    """One reproducible integer rank within the tie bounds (same rule as stage 4)."""
    return random.Random(f'{seed}:{method_name}:{row["query"]}').randint(row["rank_min"], row["rank_max"])


def per_query(method, metric, queries):
    by_query = {row["query"]: row for row in method["queries"]}
    return np.array([by_query[q]["metrics"][metric] for q in queries], dtype=float)


def resolved_hits(method, method_name, queries, seed, k=1):
    by_query = {row["query"]: row for row in method["queries"]}
    return np.array([resolved_rank(by_query[q], method_name, seed) <= k for q in queries])


# --- Tests ---------------------------------------------------------------------------

def paired_bootstrap(a, b, samples=10000, seed=0, confidence=0.95):
    """Bootstrap the mean paired difference a - b over queries.

    Returns the observed difference, a percentile confidence interval and a two-sided
    p-value (twice the smaller tail mass of the bootstrap distribution around zero).
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or not len(a):
        raise ValueError("paired_bootstrap needs two non-empty vectors of equal length")
    diff = a - b
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    for start in range(0, samples, 1000):  # bounded memory for large query sets
        stop = min(start + 1000, samples)
        means[start:stop] = diff[rng.integers(0, len(diff), (stop - start, len(diff)))].mean(axis=1)
    tail = (1 - confidence) / 2
    if np.all(diff == 0):
        p = 1.0
    else:
        # (k + 1) / (B + 1): a bootstrap p-value is never reported as exactly zero.
        tails = min(np.sum(means <= 0), np.sum(means >= 0))
        p = float(min(1.0, 2 * (tails + 1) / (samples + 1)))
    return {"delta": float(diff.mean()),
            "ci_low": float(np.quantile(means, tail)), "ci_high": float(np.quantile(means, 1 - tail)),
            "p_value": p, "samples": int(samples), "confidence": confidence}


def mcnemar_exact(hit_a, hit_b):
    """Exact (binomial) McNemar test on paired binary outcomes."""
    hit_a, hit_b = np.asarray(hit_a, dtype=bool), np.asarray(hit_b, dtype=bool)
    if hit_a.shape != hit_b.shape:
        raise ValueError("mcnemar_exact needs equal-length vectors")
    only_a = int(np.sum(hit_a & ~hit_b))
    only_b = int(np.sum(~hit_a & hit_b))
    n = only_a + only_b
    p = 1.0 if n == 0 else float(binomtest(min(only_a, only_b), n, 0.5).pvalue)
    return {"only_a": only_a, "only_b": only_b, "both": int(np.sum(hit_a & hit_b)),
            "neither": int(np.sum(~hit_a & ~hit_b)), "p_value": p}


def holm(p_values):
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for position, index in enumerate(order):
        running = max(running, (len(p) - position) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def compare(method_a, name_a, method_b, name_b, queries, *, seed, samples, metrics=("Top-1", "MRR", "Top-5")):
    """Paired comparison of two evaluated methods on the given queries (a - b)."""
    report = {"a": name_a, "b": name_b, "queries": len(queries), "bootstrap": {}}
    for i, metric in enumerate(metrics):
        report["bootstrap"][metric] = paired_bootstrap(
            per_query(method_a, metric, queries), per_query(method_b, metric, queries),
            samples=samples, seed=seed + i)
        report["bootstrap"][metric]["a"] = float(per_query(method_a, metric, queries).mean())
        report["bootstrap"][metric]["b"] = float(per_query(method_b, metric, queries).mean())
    report["mcnemar_top1"] = mcnemar_exact(resolved_hits(method_a, name_a, queries, seed),
                                           resolved_hits(method_b, name_b, queries, seed))
    return report


def adjust_family(comparisons, alpha):
    """Holm-adjust McNemar and each bootstrap metric across a family of comparisons in place."""
    if not comparisons:
        return comparisons
    families = [("mcnemar_top1", None)] + [("bootstrap", m) for m in comparisons[0]["bootstrap"]]
    for group, metric in families:
        tests = [c[group] if metric is None else c[group][metric] for c in comparisons]
        for test, adjusted in zip(tests, holm([t["p_value"] for t in tests])):
            test["p_holm"] = adjusted
            test["significant"] = adjusted < alpha
    return comparisons


# --- Reproducibility -----------------------------------------------------------------

def score_agreement(reference, repeat, reference_hits=None, repeat_hits=None):
    """Compare two score matrices (queries x candidates) from repeated runs."""
    reference, repeat = np.asarray(reference, dtype=float), np.asarray(repeat, dtype=float)
    if reference.shape != repeat.shape:
        raise ValueError("score matrices must have the same shape")
    diff = np.abs(reference - repeat)
    scale = np.maximum(np.abs(reference), 1.0)
    report = {"pairs": int(reference.size), "identical_fraction": float(np.mean(diff == 0)),
              "max_abs_diff": float(diff.max()) if diff.size else 0.0,
              "mean_rel_diff": float(np.mean(diff / scale)) if diff.size else 0.0,
              "same_argmax_fraction": float(np.mean(reference.argmax(1) == repeat.argmax(1)))}
    if reference_hits is not None and repeat_hits is not None:
        reference_hits, repeat_hits = np.asarray(reference_hits, float), np.asarray(repeat_hits, float)
        report["top1_flip_fraction"] = float(np.mean(reference_hits != repeat_hits))
        report["top1_delta"] = float(repeat_hits.mean() - reference_hits.mean())
    return report
