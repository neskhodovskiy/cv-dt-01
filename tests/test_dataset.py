"""Tests for the notebook's dataset cell helper; no network needed."""
import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from pipeline import dataset


def write_archive(path, queries=("s001.png",)):
    with zipfile.ZipFile(path, "w") as archive:
        for name in queries:
            archive.writestr(f"queries/{name}", b"png")
        archive.writestr("candidates/c001_01_r.png", b"png")


class EnsureDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.temp.name)
        self.archive = Path(self.temp.name) / "set.zip"
        write_archive(self.archive)

    def fake_urlopen(self, url, timeout=None):
        self.downloads.append(url)
        return io.BytesIO(self.archive.read_bytes())

    def run_cell(self, url, env=None):
        self.downloads = []
        with patch("urllib.request.urlopen", self.fake_urlopen), patch.dict(os.environ, env or {}, clear=False):
            module = dataset._prepare_module()
            with patch.object(dataset, "_prepare_module", return_value=module), \
                    patch.object(module, "urlopen", self.fake_urlopen):
                return dataset.ensure_dataset(url)

    def test_downloads_once_then_skips_same_url(self):
        url = "https://files.nom.ua/a.zip"
        self.assertEqual(self.run_cell(url), url)
        self.assertEqual(self.downloads, [url])
        self.assertEqual(json.loads(Path("dataset/metadata.json").read_text())["url"], url)
        self.assertTrue(Path("dataset/queries/s001.png").is_file())
        self.run_cell(url)
        self.assertEqual(self.downloads, [])

    def test_other_url_replaces_images(self):
        self.run_cell("https://files.nom.ua/a.zip")
        write_archive(self.archive, queries=("s002.png",))
        self.run_cell("https://files.nom.ua/b.zip")
        self.assertEqual(self.downloads, ["https://files.nom.ua/b.zip"])
        self.assertEqual(sorted(p.name for p in Path("dataset/queries").glob("*.png")), ["s002.png"])

    def test_runpod_url_overrides_cell_choice(self):
        prepared = "https://files.nom.ua/uavisloc_rgb_512_1000.zip"
        self.run_cell(prepared)
        used = self.run_cell("https://files.nom.ua/uavisloc_rgb_512_386.zip", {dataset.URL_OVERRIDE: prepared})
        self.assertEqual(used, prepared)
        self.assertEqual(self.downloads, [])

    def test_none_keeps_own_dataset(self):
        Path("dataset/queries").mkdir(parents=True)
        Path("dataset/queries/s001.png").write_bytes(b"own")
        self.assertIsNone(self.run_cell(None))
        self.assertEqual(self.downloads, [])
        self.assertEqual(Path("dataset/queries/s001.png").read_bytes(), b"own")


if __name__ == "__main__":
    unittest.main()
