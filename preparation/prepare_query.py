import argparse
import csv
import random
import re
import sys
from pathlib import Path

from crop_map import (
    ExcludedSourceError,
    MissingSourceImageError,
    TargetOutsideMapError,
    prepare_query_and_candidates,
)

QUERIES_DIR = "/Users/serhiy/DATA/raw/queries"
CANDIDATES_DIR = "/Users/serhiy/DATA/raw/candidates"


def parse_rows(selections, total_rows):
    """Expand one-based row numbers and inclusive ranges, preserving order."""
    rows = {}
    for selection in selections:
        for part in selection.split(","):
            match = re.fullmatch(r"(\d+)(?:-(\d+))?", part.strip())
            if not match:
                raise ValueError(f"Invalid row selection: {part!r}")
            first = int(match.group(1))
            last = int(match.group(2) or first)
            if not 1 <= first <= last <= total_rows:
                raise ValueError(f"Row selection {part!r} is outside 1-{total_rows} or reversed.")
            for row in range(first, last + 1):
                rows[row] = None
    return list(rows)


def write_rows(path, rows):
    """Write a list of dicts as CSV with the keys of the first row as the header."""
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_exclusions(path):
    """Source file names to skip: one per line; blank lines and # comments ignored."""
    if path is None:
        return frozenset()
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return frozenset(line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#"))


def allocate_queries(counts, requested):
    """Allocate by manifest size, rounding by largest remainder."""
    total = sum(counts)
    if not 0 <= requested <= total:
        raise ValueError(f"requested {requested} rows, but only {total} are available")
    if not total:
        return [0] * len(counts)

    shares = [divmod(requested * count, total) for count in counts]
    quotas = [share[0] for share in shares]
    remainder_order = sorted(range(len(counts)), key=lambda i: shares[i][1], reverse=True)
    for i in remainder_order[:requested - sum(quotas)]:
        quotas[i] += 1
    return quotas


def main():
    parser = argparse.ArgumentParser(
        description="Prepare queries and candidates from one or more manifests.",
        usage="%(prog)s INPUT_DIR [INPUT_DIR ...] INDEX --random N\n"
              "       %(prog)s INPUT_DIR INDEX ROW [ROW ...]",
    )
    parser.add_argument("inputs", nargs="+", metavar="INPUT",
                        help="Input directories followed by starting index (and rows in manual mode)")
    parser.add_argument("--random", "-r", type=int, metavar="N", dest="random_count",
                        help="Generate N total queries from distinct random manifest rows")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for a reproducible dataset")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output folder for queries/, candidates/, queries.csv and tiles.csv")
    parser.add_argument("--digits", type=int, default=3, help="Width of the index in file names (default 3)")
    parser.add_argument("--min-distance", type=int, default=0, metavar="PX",
                        help="Keep random crop centres at least PX map pixels from the correct one in x and y")
    parser.add_argument("--exclude", type=Path, default=None, metavar="FILE",
                        help="File with source image names (one per line) never used as queries")
    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed)
    if not 3 <= args.digits <= 6:
        parser.error("--digits must be between 3 and 6")
    if args.min_distance < 0:
        parser.error("--min-distance must be non-negative")
    exclusions = read_exclusions(args.exclude)
    queries_dir, candidates_dir = QUERIES_DIR, CANDIDATES_DIR
    if args.output is not None:
        queries_dir, candidates_dir = args.output / "queries", args.output / "candidates"
    tile_rows, query_rows = [], []

    random_mode = args.random_count is not None
    if len(args.inputs) < (2 if random_mode else 3):
        parser.error("specify input directory, starting index and either rows or --random N")
    if random_mode:
        if args.random_count <= 0:
            parser.error("--random must be a positive integer")
        directories = [Path(path) for path in args.inputs[:-1]]
        index_value = args.inputs[-1]
    else:
        directories = [Path(args.inputs[0])]
        index_value = args.inputs[1]

    try:
        start_index = int(index_value)
    except ValueError:
        parser.error("index must be a non-negative integer")
    if start_index < 0:
        parser.error("index must be a non-negative integer")
    if len({directory.resolve() for directory in directories}) != len(directories):
        parser.error("input directories must be distinct")

    counts = []
    for directory in directories:
        try:
            with (directory / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
                counts.append(sum(1 for _ in csv.DictReader(f)))
        except OSError as exc:
            parser.error(str(exc))

    if random_mode:
        requested = args.random_count
        try:
            quotas = allocate_queries(counts, requested)
        except ValueError as exc:
            parser.error(str(exc))
        row_pools = [list(range(1, count + 1)) for count in counts]
        for directory, quota, pool in zip(directories, quotas, row_pools):
            random.shuffle(pool)
            print(f"{directory}: allocated {quota}/{len(pool)} rows")
    else:
        try:
            rows = parse_rows(args.inputs[2:], counts[0])
        except ValueError as exc:
            parser.error(str(exc))
        requested = len(rows)
        quotas = [requested]
        row_pools = [rows[::-1]]

    generated = 0
    skipped = 0
    contributions = [0] * len(directories)

    while True:
        for i, (directory, quota, pool) in enumerate(zip(directories, quotas, row_pools)):
            completed = 0
            while completed < quota and pool:
                row_number = pool.pop()
                index = start_index + generated
                try:
                    query, candidates = prepare_query_and_candidates(
                        directory, index=index, row_number=row_number,
                        queries_dir=queries_dir, candidates_dir=candidates_dir,
                        digits=args.digits, min_distance=args.min_distance, exclude_sources=exclusions,
                        tiles=tile_rows, queries=query_rows,
                    )
                except (MissingSourceImageError, TargetOutsideMapError, ExcludedSourceError) as exc:
                    skipped += 1
                    print(f"Skipping {directory} row {row_number}: {exc}", file=sys.stderr)
                    continue
                print(f"{directory}: row {row_number} -> index {index:0{args.digits}d}")
                print(query)
                for candidate in candidates:
                    print(candidate)
                completed += 1
                generated += 1
                contributions[i] += 1

        if not random_mode or generated == requested:
            break
        # Exhausted directories cannot fill their quotas. Redistribute the
        # deficit proportionally to the remaining, untried manifest rows.
        remaining = [len(pool) for pool in row_pools]
        if not sum(remaining):
            break
        quotas = allocate_queries(remaining, min(requested - generated, sum(remaining)))

    if random_mode:
        for directory, contribution in zip(directories, contributions):
            print(f"{directory}: generated {contribution} queries")
    if args.output is not None:
        write_rows(args.output / "tiles.csv", tile_rows)
        write_rows(args.output / "queries.csv", query_rows)
    print(f"Generated {generated}/{requested} queries; skipped {skipped} rows.")
    if random_mode and generated < requested:
        print("Insufficient eligible rows to fulfill the random selection.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
