"""Class-label correction for SegFormer LoveDA; no model download needed."""
import unittest

from pipeline.semantic import model_labels, unknown_label
from research_semantic import class_ids

EXCLUDED = ("trees", "tree", "vegetation", "grass", "terrain", "water", "water body",
            "forest", "agriculture", "agricultural")


class LabelCorrectionTests(unittest.TestCase):
    def test_loveda_labels_are_shifted_back(self):
        labels = model_labels("IgorNer/segformer-b5-loveda", None)
        self.assertEqual(labels[2], "building")
        self.assertEqual(labels[3], "road")
        self.assertEqual(labels[4], "water")

    def test_no_data_is_unknown_not_background(self):
        labels = model_labels("IgorNer/segformer-b5-loveda", None)
        self.assertEqual(unknown_label(labels), 0)
        self.assertEqual(unknown_label({0: "background", 1: "road"}), 0)
        self.assertEqual(unknown_label({0: "road", 1: "background", 2: "ignore"}), 2)
        self.assertIsNone(unknown_label({0: "road"}))

    def test_seasonal_classes_are_water_and_vegetation(self):
        labels = model_labels("IgorNer/segformer-b5-loveda", None)
        self.assertEqual(class_ids(labels, EXCLUDED), [4, 6])


if __name__ == "__main__":
    unittest.main()
