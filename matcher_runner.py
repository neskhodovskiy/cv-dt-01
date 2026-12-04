"""Run a point matcher over all query groups with per-query checkpoints, so a timed-out run resumes."""
import numpy as np


def run_matches(groups, stage, match_query, cache, key, tqdm, progress=None):
    """Match every group; ``match_query(query, candidates)`` returns (pairs, seconds) for one group.

    Each pair is a tuple of two float32 arrays of shape (n, 2). Completed groups are stored
    under ``{stage}/queries/{key}`` and reused when the same key is computed again.
    Returns the per-group pairs, the flat per-pair seconds and the number of resumed groups.
    """
    checkpoint_stage = f'{stage}/queries/{key}'
    points, seconds, resumed = [], [], 0
    for index, (query, candidates) in enumerate(tqdm(groups, desc=stage)):
        count = len(candidates)
        row_key = str(index) if key is not None else None

        def validate(row):
            a, b, offsets, times = row['a'], row['b'], row['offsets'], row['seconds']
            if (a.ndim != 2 or a.shape[1] != 2 or b.shape != a.shape or a.dtype != np.float32 or b.dtype != np.float32
                    or not np.isfinite(a).all() or not np.isfinite(b).all()
                    or offsets.shape != (count + 1,) or offsets.dtype.kind not in 'iu' or offsets[0] != 0
                    or offsets[-1] != len(a) or (offsets[1:] < offsets[:-1]).any()
                    or times.shape != (count,) or not np.isfinite(times).all() or (times < 0).any()):
                raise ValueError('invalid matcher checkpoint')

        row, _ = cache.load(checkpoint_stage, row_key, validate)
        if row is not None:
            resumed += 1
        else:
            pairs, times = match_query(query, candidates)
            if len(pairs) != count or len(times) != count:
                raise ValueError(f'{stage}: expected {count} pairs for {query.name}')
            pairs = [tuple(np.asarray(x, dtype=np.float32).reshape(-1, 2) for x in pair) for pair in pairs]
            row = {"a": np.concatenate([a for a, _ in pairs], axis=0),
                   "b": np.concatenate([b for _, b in pairs], axis=0),
                   "offsets": np.concatenate(([0], np.cumsum([len(a) for a, _ in pairs], dtype=np.int64))),
                   "seconds": np.asarray(times, dtype=np.float64)}
            validate(row)
            cache.store(checkpoint_stage, row_key, row)
        offsets = row['offsets']
        points.append([(row['a'][start:end], row['b'][start:end]) for start, end in zip(offsets, offsets[1:])])
        seconds.extend(row['seconds'].tolist())
        if progress is not None:
            progress(len(points), resumed)
    return points, seconds, resumed
