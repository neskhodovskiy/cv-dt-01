"""Unit tests for score fusion; no GPU needed."""
import unittest

import numpy as np
from scipy.optimize import check_grad

from research_fusion import (calibrated_threshold, confidence_ratio, cross_fitted_logit, evidence_fusion, fit_conditional_logit, fusion_features, fusion_grid,
                             gated_fusion, logit_fusion, rank_fusion, score_fusion, variant_name,
                             zscore_rows)


class FusionTests(unittest.TestCase):
    geo = np.array([[100, 10, 5], [6, 5, 4]], float)
    seg = np.array([[0.1, 0.9, 0.5], [0.2, 0.3, 0.95]])

    def test_zscore_constant_row(self):
        z = zscore_rows([[1, 1, 1], [1, 2, 3]])
        self.assertTrue(np.all(z[0] == 0))
        self.assertAlmostEqual(z[1].mean(), 0)

    def test_rank_fusion_matches_original(self):
        self.assertEqual(rank_fusion(self.geo, self.seg, 0).argmax(1).tolist(), [0, 0])
        self.assertEqual(rank_fusion(self.geo, self.seg, 1).argmax(1).tolist(), [1, 2])

    def test_score_fusion_weights(self):
        self.assertEqual(score_fusion(self.geo, self.seg, 0).argmax(1).tolist(), [0, 0])
        self.assertEqual(score_fusion(self.geo, self.seg, 0.5).argmax(1).tolist(), [0, 0])
        self.assertEqual(score_fusion(self.geo, self.seg, 10).argmax(1).tolist(), [1, 2])

    def test_gating(self):
        ratio = confidence_ratio(self.geo)
        self.assertAlmostEqual(ratio[0], 101 / 11)
        gated = gated_fusion(self.geo, self.seg, 10.0, threshold=2.0)
        self.assertEqual(gated.argmax(1).tolist(), [0, 2])  # query 0 is confident, query 1 is not

    def test_evidence_gate(self):
        # Query 0 has 100 inliers (kept), query 1 at most 6 (segmentation decides).
        fused = evidence_fusion(self.geo, self.seg, 100.0, threshold=10)
        self.assertEqual(fused.argmax(1).tolist(), [0, 2])
        self.assertEqual(evidence_fusion(self.geo, self.seg, 100.0, threshold=5).argmax(1).tolist(), [0, 0])
        grid = fusion_grid((), (), (), evidence_thresholds=(10,), evidence_weights=(1.0, 2.0))
        self.assertEqual([f for f, _, _ in grid], ["evidence", "evidence"])
        self.assertEqual(variant_name("evidence", grid[0][1]), "evidence (w=1, мін. інлаєрів=10)")

    def test_calibrated_threshold(self):
        reference = np.array([3, 5, 8, 12, 20, 40, 60, 90, 150, 300])  # 3 of 10 below 10
        threshold, share = calibrated_threshold(reference, reference * 10, 10)
        self.assertAlmostEqual(share, 0.3)
        self.assertTrue(81 <= threshold <= 120)  # same 30% weak share on the 10x scale
        self.assertAlmostEqual(np.mean(reference * 10 < threshold), 0.3)
        self.assertEqual(calibrated_threshold(reference, reference, 10)[0], 9)  # lowest threshold with the same share

    def test_grid_and_names(self):
        grid = fusion_grid((0.1,), (0.5, 1.0), (2.0,))
        self.assertEqual([f for f, _, _ in grid], ["rank", "zscore", "zscore", "gated", "gated"])
        self.assertEqual(variant_name("gated", {"weight": 0.5, "threshold": 2}), "gated (w=0.5, поріг=2)")
        self.assertEqual(grid[0][2](self.geo, self.seg).shape, self.geo.shape)

    def test_conditional_logit_learns_signal(self):
        rng = np.random.default_rng(0)
        q, c = 300, 10
        correct = np.zeros((q, c), bool)
        correct[np.arange(q), rng.integers(0, c, q)] = True
        # Segmentation is informative; inliers are noise except a few large values.
        seg = rng.normal(0, 1, (q, c)) + 2.0 * correct
        geo = rng.poisson(5, (q, c)).astype(float)
        features = fusion_features(geo, seg)
        weights, info = fit_conditional_logit(features, correct, l2=1.0)
        self.assertTrue(info["converged"])
        accuracy = np.mean(logit_fusion(geo, seg, weights).argmax(1) == correct.argmax(1))
        segmentation_only = np.mean(seg.argmax(1) == correct.argmax(1))
        self.assertGreater(accuracy, segmentation_only - 0.03)  # ignores the uninformative inliers

    def test_conditional_logit_gradient(self):
        rng = np.random.default_rng(1)
        features = rng.normal(size=(20, 10, 3))
        correct = np.zeros((20, 10), bool)
        correct[np.arange(20), 0] = True
        from scipy.special import logsumexp

        def f(w):
            logits = features @ w
            return np.mean(logsumexp(logits, 1) - logits[:, 0]) + 0.5 * (w @ w) / (2 * 20)

        def g(w):
            logits = features @ w
            p = np.exp(logits - logsumexp(logits, 1)[:, None])
            return np.mean(np.einsum("qc,qcf->qf", p, features) - features[:, 0], 0) + 0.5 * w / 20

        self.assertLess(check_grad(f, g, rng.normal(size=3)), 1e-5)
        weights, _ = fit_conditional_logit(features, correct, l2=0.5)
        self.assertLess(np.linalg.norm(g(weights)), 1e-4)

    def test_cross_fitting_is_out_of_fold(self):
        rng = np.random.default_rng(2)
        q, c = 60, 10
        correct = np.zeros((q, c), bool)
        correct[np.arange(q), rng.integers(0, c, q)] = True
        features = rng.normal(size=(q, c, 3)) + correct[..., None]
        dev = np.arange(q) < 40
        scores, info = cross_fitted_logit(features, correct, dev, folds=4)
        full = np.array(list(info["weights"].values()))
        np.testing.assert_allclose(scores[~dev], features[~dev] @ full)  # test: full-dev model
        self.assertFalse(np.allclose(scores[dev], features[dev] @ full))  # dev: out-of-fold models
        self.assertEqual(info["folds"], 4)

    def test_invalid_labels(self):
        with self.assertRaises(ValueError):
            fit_conditional_logit(np.zeros((2, 3, 1)), np.zeros((2, 3), bool))


if __name__ == "__main__":
    unittest.main()
