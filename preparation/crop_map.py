import csv
import random
from pathlib import Path

import rasterio
from rasterio.windows import Window
from PIL import Image


class MissingSourceImageError(FileNotFoundError):
    """A manifest row references a source image that does not exist."""


class TargetOutsideMapError(ValueError):
    """A manifest row has coordinates outside the map bounds."""


class ExcludedSourceError(ValueError):
    """A manifest row references a source image excluded from this dataset."""


def _crop_window(map_width, map_height, top_left, bottom_right, target, width, height):
    """Pixel window (left, top) of a crop centred on ``target`` and the bounds of its outer edges.

    Shared by :func:`crop_map` and :func:`crop_bounds`, so saved coordinates always
    describe exactly the pixels that were cropped.
    """
    north, west = top_left
    south, east = bottom_right
    lat, lon = target

    if north <= south or west >= east:
        raise ValueError("Expected top-left northwest of bottom-right.")
    if width <= 0 or height <= 0:
        raise ValueError("Crop dimensions must be positive.")

    # Calculate independent geographic scales from the map bounds.
    lat_per_pixel = (north - south) / map_height
    lon_per_pixel = (east - west) / map_width

    # Geographic coordinates -> continuous pixel coordinates.
    x = (lon - west) / lon_per_pixel
    y = (north - lat) / lat_per_pixel

    if not (0 <= x <= map_width and 0 <= y <= map_height):
        raise ValueError("Target coordinate is outside the map.")

    # The crop center is rounded to the nearest possible pixel position.
    left = round(x - width / 2)
    top = round(y - height / 2)
    bounds = (north - top * lat_per_pixel, west + left * lon_per_pixel,
              north - (top + height) * lat_per_pixel, west + (left + width) * lon_per_pixel)
    return left, top, bounds


def crop_bounds(tif_file, top_left, bottom_right, target, width, height):
    """(top-left lat, top-left lon, bottom-right lat, bottom-right lon) of a crop's outer edges."""
    with rasterio.open(tif_file) as src:
        return _crop_window(src.width, src.height, top_left, bottom_right, target, width, height)[2]


def crop_map(tif_file, top_left, bottom_right, target, width, height, *, output_path=None, resize_to=None):
    """Crop an 8-bit TIFF around a geographic coordinate and return the image path.

    Coordinates are (latitude, longitude) pairs; dimensions are in pixels.
    The map must be north-up with linear geographic scaling. The returned
    pathlib.Path points to the output image. By default, a coordinate-named
    JPEG is saved beside the source TIFF; output_path can override this.
    resize_to optionally specifies the saved (width, height) in pixels.
    """
    with rasterio.open(tif_file) as src:
        left, top, (tl_lat, tl_lon, br_lat, br_lon) = _crop_window(
            src.width, src.height, top_left, bottom_right, target, width, height)

        # Read only the requested window; pad beyond the map with black.
        bands = [1, 2, 3] if src.count >= 3 else [1]
        if any(src.dtypes[i - 1] != "uint8" for i in bands):
            raise ValueError("This example expects an 8-bit RGB or grayscale TIFF.")
        pixels = src.read(
            bands,
            window=Window(left, top, width, height),
            boundless=True,
            fill_value=0,
        )

        image = Image.fromarray(
            pixels.transpose(1, 2, 0) if len(bands) == 3 else pixels[0]
        )

    filename = (
        f"{tl_lat:.6f}_{tl_lon:.6f}-{br_lat:.6f}_{br_lon:.6f}.jpg"
    )
    output = Path(output_path) if output_path is not None else Path(tif_file).with_name(filename)
    if resize_to is not None:
        image = image.resize(resize_to, Image.Resampling.LANCZOS)
    if output.suffix.lower() in (".jpg", ".jpeg"):
        image.save(output, quality=95)
    else:
        image.save(output)
    return output


def generate_random_coordinates(tif_file, top_left, bottom_right, n):
    """Return n distinct random (latitude, longitude) crop centers.

    Each center is at least 512 pixels from every map edge, allowing a
    centered crop of up to 1024 x 1024 pixels without padding.
    Only the TIFF metadata is read, not the image pixels.
    """
    return _sample_coordinates(tif_file, top_left, bottom_right, n, margin=512)


def _sample_coordinates(tif_file, top_left, bottom_right, n, *, margin, exclude=None, exclude_radius=0):
    """Distinct random crop centres at least ``margin`` pixels inside the map.

    ``exclude`` is a (lat, lon) never returned; with ``exclude_radius`` > 0, no centre
    lies within that many pixels of it (in both x and y), so no crop overlaps a crop of
    side ``exclude_radius`` centred on ``exclude``.
    """
    north, west = top_left
    south, east = bottom_right

    if north <= south or west >= east:
        raise ValueError("Expected top-left northwest of bottom-right.")
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer.")
    if n == 0:
        return []

    with rasterio.open(tif_file) as src:
        width, height = src.width, src.height

    if width < 2 * margin or height < 2 * margin:
        raise ValueError(f"Map must be at least {2 * margin} x {2 * margin} pixels.")

    lat_per_pixel = (north - south) / height
    lon_per_pixel = (east - west) / width

    # Sample unique integer pixel centers within the allowed rectangle.
    columns = width - 2 * margin + 1
    rows = height - 2 * margin + 1
    population = columns * rows
    excluded_index = None
    if exclude is not None:
        lat, lon = exclude
        x = round((lon - west) / lon_per_pixel)
        y = round((north - lat) / lat_per_pixel)
        if margin <= x <= width - margin and margin <= y <= height - margin:
            excluded_index = (y - margin) * columns + (x - margin)
            population -= 1
    if n > population:
        raise ValueError("Not enough distinct crop centers for the requested n.")

    if exclude_radius > 0 and exclude is not None:
        lat, lon = exclude
        ex, ey = (lon - west) / lon_per_pixel, (north - lat) / lat_per_pixel
        chosen, attempts = set(), 0
        while len(chosen) < n:
            attempts += 1
            if attempts > 1000 * max(n, 1):
                raise ValueError("Not enough crop centers far enough from the excluded coordinate.")
            index = random.randrange(columns * rows)
            row, column = divmod(index, columns)
            if abs(column + margin - ex) < exclude_radius and abs(row + margin - ey) < exclude_radius:
                continue
            chosen.add(index)
        return [(north - (index // columns + margin) * lat_per_pixel, west + (index % columns + margin) * lon_per_pixel)
                for index in sorted(chosen, key=lambda i: random.random())]

    coordinates = []
    for index in random.sample(range(population), n):
        if excluded_index is not None and index >= excluded_index:
            index += 1
        row, column = divmod(index, columns)
        x = column + margin
        y = row + margin
        coordinates.append((north - y * lat_per_pixel, west + x * lon_per_pixel))

    return coordinates


def prepare_query_and_candidates(input_dir, index=1, row_number=None, *, queries_dir=None, candidates_dir=None,
                                 digits=3, min_distance=0, exclude_sources=frozenset(), tiles=None, queries=None):
    """Create one 512x512 query, its matching crop, and nine random crops.

    The input directory contains map.tif, manifest.csv, coordinates_range.csv,
    and source_queries/. Output PNGs are written to queries_dir and candidates_dir,
    defaulting to queries/ and candidates/ within input_dir. Map fragments are
    cropped at 1024x1024 and resized to 512x512 before saving.
    index controls the three-digit output filename prefix. row_number selects
    the one-based data row in manifest.csv (excluding the header); None retains
    random selection. Existing output files with the same names are replaced.
    Returns the query path and candidate paths in filename index order, with
    the matching crop assigned a random index and marked by the _r suffix.
    digits sets the width of the index in file names. min_distance (pixels of the
    full-resolution map) keeps random crop centres that far from the correct one in x
    and y; with min_distance >= 1024 no random crop overlaps the correct crop.
    Source file names in exclude_sources raise ExcludedSourceError. When tiles or
    queries are lists, one metadata dict per candidate tile / for the query is appended.
    """
    if not isinstance(index, int) or index < 0:
        raise ValueError("index must be a non-negative integer.")
    if row_number is not None and (not isinstance(row_number, int) or row_number < 1):
        raise ValueError("row_number must be a positive integer.")
    prefix = f"{index:0{digits}d}"
    directory = Path(input_dir)
    tif_file = directory / "map.tif"
    output_size = 512
    crop_size = 1024

    with (directory / "coordinates_range.csv").open(encoding="utf-8-sig", newline="") as f:
        bounds = list(csv.DictReader(f))
    if len(bounds) != 1:
        raise ValueError("coordinates_range.csv must contain exactly one map bounds row.")
    row = bounds[0]
    top_left = (float(row["LT_lat_map"]), float(row["LT_lon_map"]))
    bottom_right = (float(row["RB_lat_map"]), float(row["RB_lon_map"]))
    north, west = top_left
    south, east = bottom_right
    if north <= south or west >= east:
        raise ValueError("Expected top-left northwest of bottom-right.")

    eligible = []
    with (directory / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        for current_row, row in enumerate(csv.DictReader(f), start=1):
            if row_number is not None and current_row != row_number:
                continue
            source = directory / "source_queries" / row["filename"].strip()
            if row_number is not None and source.name in exclude_sources:
                raise ExcludedSourceError(f"Source image excluded: {source.name}")
            if row_number is not None:
                if not source.is_file():
                    raise MissingSourceImageError(f"Source image missing for manifest row {row_number}: {source}")
            lat, lon = float(row["lat"]), float(row["lon"])
            if row_number is not None:
                if not (south <= lat <= north and west <= lon <= east):
                    raise TargetOutsideMapError(f"Coordinates in manifest row {row_number} are outside the map.")
            if (south <= lat <= north and west <= lon <= east and source.is_file()
                    and source.name not in exclude_sources):
                eligible.append((source, (lat, lon), row))
            if row_number is not None:
                break
    if not eligible:
        if row_number is not None:
            raise ValueError(f"Manifest row {row_number} does not exist.")
        raise ValueError("No manifest rows have an existing source image and coordinates inside the map.")
    source, target, manifest_row = eligible[0] if row_number is not None else random.choice(eligible)

    # Keep random 1024x1024 crops inside the map.
    random_targets = _sample_coordinates(
        tif_file, top_left, bottom_right, 9, margin=crop_size // 2, exclude=target, exclude_radius=min_distance
    )

    queries_dir = Path(queries_dir) if queries_dir is not None else directory / "queries"
    candidates_dir = Path(candidates_dir) if candidates_dir is not None else directory / "candidates"
    queries_dir.mkdir(parents=True, exist_ok=True)
    candidates_dir.mkdir(parents=True, exist_ok=True)

    query_path = queries_dir / f"s{prefix}.png"
    try:
        source_image = Image.open(source)
    except FileNotFoundError as exc:
        raise MissingSourceImageError(f"Source image missing: {source}") from exc
    with source_image as image:
        image.convert("RGB").resize((output_size, output_size), Image.Resampling.LANCZOS).save(query_path)

    correct_index = random.randint(1, len(random_targets) + 1)
    targets = list(random_targets)
    targets.insert(correct_index - 1, target)
    candidate_paths = []
    for candidate_index, coordinate in enumerate(targets, start=1):
        suffix = "_r" if candidate_index == correct_index else ""
        output_path = candidates_dir / f"c{prefix}_{candidate_index:02d}{suffix}.png"
        candidate_paths.append(crop_map(
            tif_file, top_left, bottom_right, coordinate, crop_size, crop_size,
            output_path=output_path, resize_to=(output_size, output_size)
        ))
        if tiles is not None:
            tl_lat, tl_lon, br_lat, br_lon = crop_bounds(tif_file, top_left, bottom_right, coordinate, crop_size, crop_size)
            tiles.append({"query": query_path.name, "candidate": output_path.name, "correct": int(bool(suffix)),
                          "region": directory.name, "center_lat": coordinate[0], "center_lon": coordinate[1],
                          "tl_lat": tl_lat, "tl_lon": tl_lon, "br_lat": br_lat, "br_lon": br_lon,
                          "crop_px": crop_size, "saved_px": output_size})
        # When regenerating an index, remove its previous opposite-label filename.
        alternate_suffix = "" if suffix else "_r"
        (candidates_dir / f"c{prefix}_{candidate_index:02d}{alternate_suffix}.png").unlink(missing_ok=True)

    if queries is not None:
        queries.append({"query": query_path.name, "region": directory.name, "source": source.name,
                        "lat": target[0], "lon": target[1],
                        **{key: (manifest_row.get(key) or "").strip() for key in ("date", "height", "Omega", "Kappa", "Phi1", "Phi2")}})
    return query_path, candidate_paths
