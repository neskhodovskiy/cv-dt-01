"""Download a ZIP dataset and record its provenance and preparation timings."""
import argparse
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit, unquote
from urllib.request import urlopen
from zipfile import ZipFile

DEFAULT_URL = "https://files.nom.ua/uavisloc_rgb_512_386.zip"


def prepare(url, cache_dir=None):
    cached = None
    if cache_dir is not None:
        filename = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
        if not filename or filename in (".", "..") or "/" in filename or "\\" in filename:
            raise ValueError("Dataset URL must end in a ZIP filename")
        # Distinct source URLs with identical filenames must not reuse the wrong archive.
        cache_dir = Path(cache_dir) / hashlib.sha256(url.encode("utf-8")).hexdigest()
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / filename
    cache_hit = cached is not None and cached.is_file()
    with tempfile.TemporaryDirectory(dir=cache_dir) as temporary:
        archive = cached if cache_hit else Path(temporary) / "dataset.zip"
        prepare_archive(url, archive, cache_hit)
        # Publish only after successful extraction; incomplete downloads stay private.
        if cached is not None and not cache_hit:
            archive.replace(cached)


def prepare_archive(url, archive, cache_hit):
    root = Path("dataset")
    start = time.perf_counter()
    digest = hashlib.sha256()
    if cache_hit:
        print(f"Using cached dataset: {archive}", flush=True)
        with archive.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
        download_s = 0.0
    else:
        print(f"Downloading dataset: {url}", flush=True)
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
        "cache_hit": cache_hit,
        "download_s": download_s,
        "extract_s": extract_s,
    }
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Dataset prepared: {len(members)} PNG files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-url", default=DEFAULT_URL)
    parser.add_argument("--cache-dir", type=Path, help="Reuse ZIP archives by URL filename")
    args = parser.parse_args()
    prepare(args.dataset_url, args.cache_dir)
