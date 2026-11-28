"""Download a ZIP dataset and record its provenance and preparation timings."""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile

DEFAULT_URL = "https://files.nom.ua/synthetic.zip"


def prepare(url):
    archive = Path("dataset.zip")
    root = Path("dataset")
    start = time.perf_counter()
    digest = hashlib.sha256()
    with urlopen(url, timeout=120) as response, archive.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            digest.update(chunk)
    download_s = time.perf_counter() - start
    archive_bytes = archive.stat().st_size
    start = time.perf_counter()
    root.mkdir(exist_ok=True)
    # Replace previous input images, so a different archive cannot mix datasets.
    with ZipFile(archive) as zipped:
        members = [
            item for item in zipped.infolist()
            if len(PurePosixPath(item.filename).parts) == 2
            and PurePosixPath(item.filename).parts[0] in ("queries", "candidates")
            and PurePosixPath(item.filename).suffix == ".png"
            and not item.is_dir()
        ]
        if not all(any(item.filename.startswith(folder + "/") for item in members)
                   for folder in ("queries", "candidates")):
            raise ValueError("Dataset must contain PNG images in queries and candidates")
        (root / "metadata.json").unlink(missing_ok=True)
        for folder in ("queries", "candidates"):
            target = root / folder
            target.mkdir(exist_ok=True)
            for image in target.glob("*.png"):
                image.unlink()
        for item in members:
            path = PurePosixPath(item.filename)
            with zipped.open(item) as source, (root / path.parts[0] / path.name).open("wb") as target:
                shutil.copyfileobj(source, target)
    extract_s = time.perf_counter() - start
    metadata = {
        "url": url,
        "archive_bytes": archive_bytes,
        "archive_sha256": digest.hexdigest(),
        "download_s": download_s,
        "extract_s": extract_s,
    }
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    archive.unlink()
    print(f"Dataset prepared: {len(members)} PNG files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-url", default=DEFAULT_URL)
    prepare(parser.parse_args().dataset_url)
