"""Unit tests for matcher-strength helpers; LightGlue itself is not loaded."""
import unittest

import cv2
import numpy as np

from research_matchers import rotation_bin, rotation_degrees


class RotationTests(unittest.TestCase):
    def test_rotation_degrees(self):
        for angle in (0, 30, 90, 170, -60, -150):
            m = np.vstack([cv2.getRotationMatrix2D((100, 80), angle, 0.5), [0, 0, 1]])
            self.assertAlmostEqual(rotation_degrees(m), abs(angle), places=6)

    def test_rotation_bin(self):
        self.assertEqual([rotation_bin(a) for a in (0, 44.9, 45, 134.9, 135, 180)],
                         ["0–45°", "0–45°", "45–135°", "45–135°", "135–180°", "135–180°"])
        self.assertIsNone(rotation_bin(None))


if __name__ == "__main__":
    unittest.main()
