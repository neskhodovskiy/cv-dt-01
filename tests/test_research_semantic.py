"""Unit tests for semantic match verification on synthetic masks; no GPU needed."""
import unittest

import cv2
import numpy as np

from research_semantic import (LayoutBase, built_up_fraction, class_agreement, class_ids, downsample_labels,
                               homography, labels_at, prioritise_keypoints, semantic_scores, warp_agreement)

SIZE, IMAGE = 128, 512


def quadrants(shift=0):
    """Four-class label map (in mask pixels), shifted right by ``shift`` mask pixels."""
    mask = np.zeros((SIZE, SIZE), np.uint8)
    split = SIZE // 2 + shift
    mask[:SIZE // 2, split:] = 1
    mask[SIZE // 2:, :split] = 2
    mask[SIZE // 2:, split:] = 3
    return mask


def translated_matches(dx, n=200, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(20, IMAGE - 80, (n, 2)).astype(np.float32)
    return a, a + np.array([dx, 0], np.float32)


class SemanticTests(unittest.TestCase):
    def test_downsample_and_lookup(self):
        full = np.repeat(np.repeat(quadrants(), 4, 0), 4, 1).astype(np.int64)  # 512 x 512
        small = downsample_labels(full, SIZE)
        self.assertEqual(small.dtype, np.uint8)
        np.testing.assert_array_equal(small, quadrants())
        points = np.array([[10, 10], [500, 10], [10, 500], [500, 500]])
        self.assertEqual(labels_at(small, points, (IMAGE, IMAGE)).tolist(), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            downsample_labels(np.full((4, 4), -1), 2)

    def test_agreement_with_unknown(self):
        agree, conflict = class_agreement(np.array([1, 1, 0, 2]), np.array([1, 2, 1, 0]), unknown=0)
        self.assertEqual(agree.tolist(), [True, False, False, False])
        self.assertEqual(conflict.tolist(), [False, True, False, False])

    def test_correct_pair_is_consistent(self):
        a, b = translated_matches(dx=40)  # 40 image px = 10 mask px
        result = semantic_scores(a, b, quadrants(), (IMAGE, IMAGE), quadrants(shift=10), (IMAGE, IMAGE))
        self.assertEqual(result["inliers"], len(a))
        self.assertEqual(result["conflicting_matches"], 0)
        self.assertEqual(result["consistent_inliers"], len(a))
        self.assertEqual(result["semantic_inlier_ratio"], 1.0)
        self.assertEqual(result["filtered_inliers"], len(a))
        self.assertGreater(result["warp_miou"], 0.95)
        self.assertGreater(result["warp_overlap"], 0.85)
        self.assertIsNone(result["excluded_inliers"])

    def test_wrong_candidate_layout_is_penalised(self):
        a, b = translated_matches(dx=40)
        wrong = np.flipud(quadrants(shift=10))  # Same geometry, different semantic layout.
        result = semantic_scores(a, b, quadrants(), (IMAGE, IMAGE), wrong, (IMAGE, IMAGE))
        self.assertEqual(result["inliers"], len(a))
        self.assertGreater(result["conflicting_matches"], len(a) // 2)
        self.assertLess(result["semantic_inlier_ratio"], 0.5)
        self.assertLess(result["filtered_inliers"], result["inliers"])
        self.assertLess(result["warp_miou"], 0.2)

    def test_excluded_classes(self):
        a, b = translated_matches(dx=40)
        q, c = quadrants(), quadrants(shift=10)
        result = semantic_scores(a, b, q, (IMAGE, IMAGE), c, (IMAGE, IMAGE), excluded=[3])
        on_excluded = np.isin(labels_at(q, a, (IMAGE, IMAGE)), [3]) | np.isin(labels_at(c, b, (IMAGE, IMAGE)), [3])
        self.assertEqual(result["excluded_inliers"], int((~on_excluded).sum()))

    def test_scaled_mask_sizes(self):
        # Query mask at 64 px and candidate at 128 px still align through the scaled homography.
        a, b = translated_matches(dx=40)
        q = downsample_labels(quadrants(), 64)
        h, inliers = homography(a, b)
        self.assertTrue(inliers.all())
        result = warp_agreement(q, (IMAGE, IMAGE), quadrants(shift=10), (IMAGE, IMAGE), h)
        self.assertGreater(result["warp_miou"], 0.9)

    def test_no_homography(self):
        result = semantic_scores(np.zeros((2, 2)), np.zeros((2, 2)), quadrants(), (IMAGE, IMAGE),
                                 quadrants(), (IMAGE, IMAGE))
        self.assertEqual((result["inliers"], result["warp_miou"], result["semantic_inlier_ratio"]), (0, 0.0, 0.0))

    def test_class_ids(self):
        labels = {0: "background", 1: "Trees", 2: "water body", 3: "road"}
        self.assertEqual(class_ids(labels, ("trees", "water body")), [1, 2])


class GuidedKeypointTests(unittest.TestCase):
    def test_stable_first_within_budget(self):
        mask = quadrants()  # class 3 = bottom-right quadrant
        keypoints = np.array([[0.5, 0.5], [-0.5, -0.5], [0.6, 0.6], [0.5, -0.5], [-0.5, 0.5]])  # 0 and 2 on class 3
        chosen, stable = prioritise_keypoints(keypoints, mask, [3], k=3)
        self.assertEqual(chosen.tolist(), [1, 3, 4])
        self.assertEqual(stable, 3)
        chosen, stable = prioritise_keypoints(keypoints, mask, [3], k=4)
        self.assertEqual(chosen.tolist(), [0, 1, 3, 4])  # budget filled by the most confident unstable one
        self.assertEqual(stable, 3)

    def test_no_unstable_keeps_top_k(self):
        keypoints = np.random.default_rng(0).uniform(-1, 1, (50, 2))
        chosen, stable = prioritise_keypoints(keypoints, quadrants(), [], k=20)
        self.assertEqual(chosen.tolist(), list(range(20)))
        self.assertEqual(stable, 20)


def blobs(seed, size=96):
    """Random smooth three-class layout."""
    rng = np.random.default_rng(seed)
    field = cv2.GaussianBlur(rng.normal(size=(size, size)), (0, 0), 8)
    return np.digitize(field, np.quantile(field, [0.33, 0.66])).astype(np.uint8)


class LayoutTests(unittest.TestCase):
    def test_rotated_crop_scores_higher_than_other_layouts(self):
        query = blobs(1)
        crop = query[24:72, 24:72]  # half the query side, like a satellite tile inside a drone image
        rotated = np.rot90(crop).copy()  # 90 degrees, one of the searched angles
        base = LayoutBase(query, classes=[0, 1, 2], size=64, scales=(0.5,))
        own = base.score(rotated)
        others = [base.score(blobs(seed)[24:72, 24:72]) for seed in range(2, 8)]
        self.assertGreater(own, 0.8)
        self.assertGreater(own, max(others) + 0.2)

    def test_degenerate_masks(self):
        base = LayoutBase(np.zeros((32, 32), np.uint8), classes=[0, 1], size=32, unknown=0)
        self.assertEqual(base.score(np.ones((32, 32), np.uint8)), 0.0)  # only unknown pixels in the query
        single = LayoutBase(np.ones((32, 32), np.uint8), classes=[0, 1], size=32)
        self.assertEqual(single.score(np.ones((32, 32), np.uint8)), 0.0)  # chance agreement is 1

    def test_tiny_template_is_finite(self):
        # SAM3 masks are mostly background (unknown); one known pixel must not give 0 / 0.
        query = np.zeros((128, 128), np.uint8)
        query[10:60, 10:60] = 1
        template = np.zeros((128, 128), np.uint8)
        template[5, 5] = 2
        score = LayoutBase(query, classes=range(5), unknown=0).score(template)
        self.assertTrue(np.isfinite(score))

    def test_built_up_fraction(self):
        self.assertAlmostEqual(built_up_fraction(quadrants(), [1, 2]), 0.5)
        self.assertAlmostEqual(built_up_fraction(quadrants(), [1], unknown=0), 1 / 3)


if __name__ == "__main__":
    unittest.main()
