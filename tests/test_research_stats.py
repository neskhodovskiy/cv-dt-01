"""Unit tests for the dev/test split and significance helpers; no GPU needed."""
import unittest

import numpy as np

from research_stats import (adjust_family, compare, holm, leader, make_split, mcnemar_exact,
                            paired_bootstrap, score_agreement, split_metrics, split_of)


def method(ranks):
    """Evaluated-method stub: one row per query with integer ranks (no ties)."""
    rows = []
    for i, r in enumerate(ranks):
        metrics = {"Top-1": float(r <= 1), "Top-3": float(r <= 3), "Top-5": float(r <= 5), "MRR": 1 / r}
        rows.append({"query": f"s{i:03}.png", "rank_min": r, "rank_max": r, "metrics": metrics})
    return {"queries": rows, "metrics": {k: float(np.mean([row["metrics"][k] for row in rows]))
                                         for k in ("Top-1", "Top-3", "Top-5", "MRR")}}


class SplitTests(unittest.TestCase):
    def test_membership_is_stable_and_seeded(self):
        names = [f"s{i:03}.png" for i in range(1, 401)]
        a = make_split(names, 0.4, 42)
        self.assertEqual(a, make_split(names, 0.4, 42))
        # Growing LIMIT never moves an existing query.
        self.assertEqual({n: a[n] for n in names[:100]}, make_split(names[:100], 0.4, 42))
        self.assertNotEqual(a, make_split(names, 0.4, 7))
        self.assertAlmostEqual(sum(v == "dev" for v in a.values()) / len(a), 0.4, delta=0.07)

    def test_invalid_fraction(self):
        with self.assertRaises(ValueError):
            split_of("s001.png", 1.0, 42)

    def test_split_metrics_and_leader(self):
        good, bad = method([1, 1, 2, 1]), method([2, 1, 1, 3])
        split = {"s000.png": "dev", "s001.png": "dev", "s002.png": "test", "s003.png": "test"}
        for m in (good, bad):
            m["split_metrics"] = split_metrics(m["queries"], split)
        self.assertEqual(good["split_metrics"]["dev"]["Top-1"], 1.0)
        self.assertEqual(good["split_metrics"]["test"]["queries"], 2)
        self.assertEqual(leader({"good": good, "bad": bad}, split="dev"), "good")
        self.assertEqual(leader({"good": good, "bad": bad}, split="test"), "good")


class SignificanceTests(unittest.TestCase):
    def test_bootstrap_detects_clear_difference(self):
        a = np.r_[np.ones(80), np.zeros(20)]
        b = np.r_[np.ones(40), np.zeros(60)]
        result = paired_bootstrap(a, b, samples=2000, seed=1)
        self.assertAlmostEqual(result["delta"], 0.4)
        self.assertGreater(result["ci_low"], 0)
        self.assertLess(result["p_value"], 0.01)
        self.assertGreater(result["p_value"], 0)  # never exactly zero

    def test_bootstrap_null(self):
        a = np.ones(50)
        result = paired_bootstrap(a, a.copy(), samples=500)
        self.assertEqual(result["p_value"], 1.0)
        self.assertEqual((result["ci_low"], result["ci_high"]), (0.0, 0.0))

    def test_mcnemar(self):
        a = np.array([1] * 10 + [0] * 0 + [1] * 5 + [0] * 5, bool)
        b = np.array([0] * 10 + [1] * 0 + [1] * 5 + [0] * 5, bool)
        result = mcnemar_exact(a, b)
        self.assertEqual((result["only_a"], result["only_b"], result["both"], result["neither"]), (10, 0, 5, 5))
        self.assertAlmostEqual(result["p_value"], 2 * 0.5 ** 10)
        self.assertEqual(mcnemar_exact(a, a)["p_value"], 1.0)

    def test_holm(self):
        self.assertEqual(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(holm([0.5]), [0.5])

    def test_compare_and_family(self):
        a, b = method([1] * 30 + [2] * 10), method([2] * 30 + [1] * 10)
        queries = [row["query"] for row in a["queries"]]
        comparisons = [compare(a, "A", b, "B", queries, seed=0, samples=500),
                       compare(a, "A", a, "A2", queries, seed=0, samples=500)]
        adjust_family(comparisons, 0.05)
        first, second = comparisons
        self.assertAlmostEqual(first["bootstrap"]["Top-1"]["delta"], 0.5)
        self.assertEqual(first["mcnemar_top1"]["only_a"], 30)
        self.assertTrue(first["mcnemar_top1"]["significant"])
        self.assertFalse(second["bootstrap"]["Top-1"]["significant"])
        self.assertIn("p_holm", second["bootstrap"]["MRR"])


class AgreementTests(unittest.TestCase):
    def test_score_agreement(self):
        ref = np.array([[10, 3, 1], [5, 6, 0]])
        rep = np.array([[10, 3, 2], [7, 6, 0]])
        report = score_agreement(ref, rep, [True, False], [True, True])
        self.assertAlmostEqual(report["identical_fraction"], 4 / 6)
        self.assertEqual(report["max_abs_diff"], 2)
        self.assertEqual(report["same_argmax_fraction"], 0.5)
        self.assertEqual(report["top1_flip_fraction"], 0.5)
        self.assertEqual(report["top1_delta"], 0.5)


if __name__ == "__main__":
    unittest.main()
