"""Tests for the demo pipeline helpers (localization/); no models and no network needed."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from localization.data import is_correct, load_queries
from localization.pipeline import Result, confidence, silent_errors, stage_stats, top1
from localization.report import write_json, write_report


def make_dataset(root, numbers=(1, 2), correct=1):
    (root / "queries").mkdir(parents=True)
    (root / "candidates").mkdir()
    img = np.full((32, 32, 3), 128, np.uint8)
    for n in numbers:
        cv2.imwrite(str(root / "queries" / f"s{n:03}.png"), img)
        for k in range(1, 11):
            cv2.imwrite(str(root / "candidates" / f"c{n:03}_{k:02}{'_r' if k == correct else ''}.png"), img)


def fake_result(query, mode, pick, truth=0, low=False, ms=None):
    a = np.array([[1, 1], [10, 10], [20, 5]], np.float32)
    return Result(query=query.name, mode=mode, candidates=[c.name for c in query.candidates], truth=truth, pick=pick,
                  ms=ms or {"receive": 1.0, "lightglue": 10.0}, lg_inliers=[5] * 10,
                  shortlist=[0, 3] if mode == "L0" else [], loma_inliers={0: 40, 3: 7} if mode == "L0" else {},
                  seg_scores=[0.5] * 10 if mode == "L0" else [], low_confidence=low, confidence_note="тест",
                  matches=(a, a + 1, np.array([True, True, False])))


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        make_dataset(self.root, numbers=(1, 2, 3))

    def test_shuffle_is_deterministic_and_keeps_one_correct(self):
        first, second = load_queries(self.root), load_queries(self.root)
        self.assertEqual([q.candidates for q in first], [q.candidates for q in second])
        for q in first:
            self.assertEqual(sum(map(is_correct, q.candidates)), 1)
            self.assertTrue(is_correct(q.candidates[q.truth]))
        self.assertTrue(any(q.truth != 0 for q in first), "правильний кандидат не має завжди стояти першим")

    def test_limit_names_and_no_shuffle(self):
        self.assertEqual([q.name for q in load_queries(self.root, limit=2)], ["s001", "s002"])
        self.assertEqual([q.name for q in load_queries(self.root, names=["s003"])], ["s003"])
        self.assertEqual(load_queries(self.root, shuffle=False)[0].truth, 0)

    def test_wrong_candidate_count_fails(self):
        next((self.root / "candidates").glob("c001_02.png")).unlink()
        with self.assertRaises(ValueError):
            load_queries(self.root)


class MetricTests(unittest.TestCase):
    def test_confidence(self):
        self.assertTrue(confidence([10, 3])[0])            # мало інлаєрів
        self.assertTrue(confidence([40, 30])[0])           # 1-й / 2-й < 1.5
        self.assertFalse(confidence([40, 10, 3])[0])
        self.assertFalse(confidence([40])[0])              # один кандидат у шортлісті

    def test_top1_silent_errors_and_stats(self):
        with tempfile.TemporaryDirectory() as d:
            make_dataset(Path(d), numbers=(1,))
            q = load_queries(Path(d), shuffle=False)[0]
            rs = [fake_result(q, "L1", 0), fake_result(q, "L1", 1, low=True), fake_result(q, "L1", 2, ms={"receive": 3.0})]
        self.assertAlmostEqual(top1(rs), 1 / 3)
        self.assertAlmostEqual(silent_errors(rs), 1 / 3)  # третій — хибний без позначки
        stats = {row["стадія"]: row for row in stage_stats(rs)}
        self.assertEqual(stats["разом"]["max"], 11.0)
        self.assertEqual(stats["lightglue"]["p50"], 10.0)


class ReportTests(unittest.TestCase):
    def test_report_and_json(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            make_dataset(root / "set", numbers=(1, 2))
            queries = load_queries(root / "set", shuffle=False)
            by_mode = {"L0": [fake_result(q, "L0", 0) for q in queries], "L1": [fake_result(q, "L1", 3) for q in queries]}
            meta = {"data": "set", "prep": {"device": "cpu", "torch": "x", "superpoint_s_per_tile": 0.1, "n_tiles": 20}}
            page = write_report(root / "out" / "demo_report.html", by_mode, queries, meta).read_text(encoding="utf-8")
            data = json.loads(write_json(root / "out" / "demo_results.json", by_mode, meta).read_text(encoding="utf-8"))
        self.assertIn("Запит s001", page)
        self.assertEqual(page.count("data:image/jpeg;base64,"), 2 * (10 + 2))
        self.assertEqual(data["summary"]["L0"]["top1"], 1.0)
        self.assertEqual(data["summary"]["L1"]["top1"], 0.0)
        self.assertNotIn("matches", data["results"]["L0"][0])


if __name__ == "__main__":
    unittest.main()
