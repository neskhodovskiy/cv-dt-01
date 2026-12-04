import unittest
from pathlib import Path

import numpy as np

from matcher_runner import run_matches


class MemoryCache:
    def __init__(self):
        self.rows = {}

    def load(self, stage, key, validator):
        if key is None or (stage, key) not in self.rows:
            return None, {}
        row = self.rows[(stage, key)]
        validator(row)
        return row, {}

    def store(self, stage, key, row):
        if key is not None:
            self.rows[(stage, key)] = row


def groups(count=3):
    return [(Path(f"s{i}.png"), [Path(f"c{i}_{j}.png") for j in range(4)]) for i in range(count)]


class MatcherRunnerTests(unittest.TestCase):
    def matcher(self, calls, fail_at=None):
        def match_query(query, candidates):
            if query.name == fail_at:
                raise TimeoutError("rental ended")
            calls.append(query.name)
            pairs = [(np.full((n, 2), n, np.float64), np.full((n, 2), -n, np.float64)) for n in range(len(candidates))]
            return pairs, [0.1] * len(candidates)
        return match_query

    def test_resume_after_interruption(self):
        cache, calls = MemoryCache(), []
        with self.assertRaises(TimeoutError):
            run_matches(groups(), "M", self.matcher(calls, fail_at="s2.png"), cache, "k", lambda x, desc: x)
        self.assertEqual(calls, ["s0.png", "s1.png"])
        calls.clear()
        points, seconds, resumed = run_matches(groups(), "M", self.matcher(calls), cache, "k", lambda x, desc: x)
        self.assertEqual(calls, ["s2.png"])
        self.assertEqual(resumed, 2)
        self.assertEqual(len(points), 3)
        self.assertEqual(len(seconds), 12)
        a, b = points[1][3]
        self.assertEqual(a.dtype, np.float32)
        self.assertEqual(a.shape, (3, 2))
        self.assertTrue((b == -3).all())
        self.assertEqual(points[0][0][0].shape, (0, 2))

    def test_without_key_nothing_is_stored(self):
        cache, calls = MemoryCache(), []
        progress = []
        run_matches(groups(2), "M", self.matcher(calls), cache, None, lambda x, desc: x,
                    lambda done, resumed: progress.append((done, resumed)))
        self.assertEqual(cache.rows, {})
        self.assertEqual(progress, [(1, 0), (2, 0)])

    def test_wrong_pair_count(self):
        def short(query, candidates):
            return [(np.zeros((1, 2)), np.zeros((1, 2)))], [0.1]
        with self.assertRaises(ValueError):
            run_matches(groups(1), "M", short, MemoryCache(), "k", lambda x, desc: x)


if __name__ == "__main__":
    unittest.main()
