import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prepare_query
import crop_map
from PIL import Image


class PrepareQueryTests(unittest.TestCase):
    def test_random_correct_candidate_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "source_queries").mkdir()
            Image.new("RGB", (8, 8)).save(directory / "source_queries" / "image.png")
            (directory / "manifest.csv").write_text("filename,lat,lon\nimage.png,5,5\n")
            (directory / "coordinates_range.csv").write_text(
                "LT_lat_map,LT_lon_map,RB_lat_map,RB_lon_map\n10,0,0,10\n"
            )
            target = (5.0, 5.0)
            distractors = [(0, i) for i in range(9)]

            def fake_crop(*args, output_path, **kwargs):
                output_path.touch()
                return output_path

            with patch.object(crop_map, "_sample_coordinates", return_value=distractors), patch.object(
                crop_map, "crop_map", side_effect=fake_crop
            ) as crop:
                for correct_index in range(1, 11):
                    crop.reset_mock()
                    with patch.object(crop_map.random, "randint", return_value=correct_index) as randint:
                        _, candidates = crop_map.prepare_query_and_candidates(directory, row_number=1)
                    randint.assert_called_once_with(1, 10)
                    self.assertEqual(len(candidates), 10)
                    self.assertEqual(candidates[correct_index - 1].name, f"c001_{correct_index:02d}_r.png")
                    self.assertEqual(crop.call_args_list[correct_index - 1].args[3], target)
                    self.assertEqual(set((directory / "candidates").glob("*.png")), set(candidates))

    def test_min_distance_sampling(self):
        class FakeMap:
            width = height = 4000
            def __enter__(self): return self
            def __exit__(self, *args): return False

        crop_map.random.seed(0)
        exclude = (5.0, 5.0)  # map centre; 10 x 10 degrees over 4000 px
        with patch.object(crop_map.rasterio, "open", return_value=FakeMap()):
            points = crop_map._sample_coordinates("map.tif", (10, 0), (0, 10), 200, margin=512,
                                                  exclude=exclude, exclude_radius=1024)
        self.assertEqual(len(set(points)), 200)
        pixels = [(abs(lon - 5) * 400, abs(lat - 5) * 400) for lat, lon in points]
        self.assertTrue(all(dx >= 1024 or dy >= 1024 for dx, dy in pixels))

    def test_bounds_match_crop_window(self):
        left, top, bounds = crop_map._crop_window(4000, 2000, (10, 0), (0, 20), (5, 10), 1024, 1024)
        self.assertEqual((left, top), (1488, 488))
        self.assertAlmostEqual(bounds[0] - bounds[2], 1024 * 10 / 2000)
        self.assertAlmostEqual(bounds[3] - bounds[1], 1024 * 20 / 4000)
        self.assertAlmostEqual((bounds[1] + bounds[3]) / 2, 10)

    def test_exclusion_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "exclude.txt"
            path.write_text("# used before\na.JPG\n\n b.JPG \n")
            self.assertEqual(prepare_query.read_exclusions(path), {"a.JPG", "b.JPG"})
        self.assertEqual(prepare_query.read_exclusions(None), frozenset())

    def test_proportional_allocation(self):
        self.assertEqual(prepare_query.allocate_queries([10, 30, 0], 13), [3, 10, 0])
        self.assertEqual(prepare_query.allocate_queries([1, 9], 10), [1, 9])
        with self.assertRaises(ValueError):
            prepare_query.allocate_queries([1, 9], 11)

    def test_redistribution_and_unique_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            directories = [Path(tmp) / name for name in ("a", "b")]
            for directory, count in zip(directories, [4, 8]):
                directory.mkdir()
                (directory / "manifest.csv").write_text("filename\n" + "image.png\n" * count)

            attempts = []
            successes = []

            def prepare(directory, *, index, row_number, **kwargs):
                attempts.append((directory, row_number))
                if directory == directories[0]:
                    raise prepare_query.MissingSourceImageError("missing")
                successes.append(index)
                return "query", []

            argv = ["prepare_query.py", *map(str, directories), "10", "--random", "8"]
            with patch("sys.argv", argv), patch.object(
                prepare_query, "prepare_query_and_candidates", side_effect=prepare
            ), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(prepare_query.main(), 0)
            self.assertEqual(successes, list(range(10, 18)))
            self.assertEqual(len(attempts), len(set(attempts)))
            self.assertEqual(len(attempts), 12)


if __name__ == "__main__":
    unittest.main()
