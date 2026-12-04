"""Semantic verification of point matches with segmentation masks.

Matches are (N, 2) arrays of (x, y) pixel coordinates in each image's original size,
as returned by LoMa-R. Masks are label maps, usually downsampled to a fixed size;
``image_hw`` gives the original (height, width) used to scale coordinates.
"""
import cv2
import numpy as np
from scipy import fft

SENTINEL = np.iinfo(np.uint16).max  # Marks pixels outside the warped query mask.


def downsample_labels(mask, size):
    """Nearest-neighbour downsampling of a label map to (size, size), keeping label ids."""
    mask = np.asarray(mask)
    h, w = mask.shape
    rows = np.minimum((np.arange(size) + 0.5) * h / size, h - 1).astype(int)
    cols = np.minimum((np.arange(size) + 0.5) * w / size, w - 1).astype(int)
    small = mask[rows[:, None], cols[None, :]]
    if small.min() < 0 or small.max() >= SENTINEL:
        raise ValueError("label ids must be in [0, 65534]")
    return small.astype(np.uint8 if small.max() < 256 else np.uint16)


def labels_at(mask, points, image_hw):
    """Label under each (x, y) point given in original-image pixels."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    mh, mw = mask.shape
    h, w = image_hw
    cols = np.clip((points[:, 0] * mw / w).astype(int), 0, mw - 1)
    rows = np.clip((points[:, 1] * mh / h).astype(int), 0, mh - 1)
    return mask[rows, cols].astype(np.int64)


def class_agreement(query_labels, candidate_labels, unknown=None):
    """(agree, conflict) per match. Pixels with the ``unknown`` label are neither."""
    known = np.ones(len(query_labels), dtype=bool)
    if unknown is not None:
        known = (query_labels != unknown) & (candidate_labels != unknown)
    same = query_labels == candidate_labels
    return known & same, known & ~same


def homography(a, b, threshold=3.0, max_iters=2000, confidence=0.99):
    """USAC_MAGSAC homography with the same settings as the notebook's geometric score."""
    a, b = np.asarray(a, np.float32).reshape(-1, 2), np.asarray(b, np.float32).reshape(-1, 2)
    none = (None, np.zeros(len(a), dtype=bool))
    if len(a) < 4:
        return none
    try:
        h, mask = cv2.findHomography(a, b, cv2.USAC_MAGSAC, threshold, maxIters=max_iters, confidence=confidence)
    except cv2.error:
        return none
    if h is None or mask is None or not np.isfinite(h).all():
        return none
    return h, mask.ravel().astype(bool)


def warp_agreement(query_mask, query_hw, candidate_mask, candidate_hw, h, unknown=None, min_overlap=0.05):
    """Warp the query mask into the candidate with homography ``h`` and compare labels.

    Returns mean IoU over classes present in the overlap, pixel accuracy, and the
    overlap as a fraction of the candidate mask. Without a usable homography or with
    too little overlap all scores are 0 (no semantic evidence).
    """
    empty = {"warp_miou": 0.0, "warp_accuracy": 0.0, "warp_overlap": 0.0}
    if h is None:
        return empty
    qh, qw = query_mask.shape
    ch, cw = candidate_mask.shape
    scale_q = np.diag([qw / query_hw[1], qh / query_hw[0], 1.0])
    scale_c = np.diag([cw / candidate_hw[1], ch / candidate_hw[0], 1.0])
    warp = scale_c @ np.asarray(h, float) @ np.linalg.inv(scale_q)
    if not np.isfinite(warp).all():
        return empty
    warped = cv2.warpPerspective(query_mask.astype(np.uint16), warp, (cw, ch), flags=cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=int(SENTINEL))
    valid = warped != SENTINEL
    overlap = float(valid.mean())
    if overlap < min_overlap:
        return {**empty, "warp_overlap": overlap}
    if unknown is not None:
        valid &= (warped != unknown) & (candidate_mask != unknown)
    if not valid.any():
        return {**empty, "warp_overlap": overlap}
    q, c = warped[valid].astype(np.int64), candidate_mask[valid].astype(np.int64)
    ious = []
    for label in np.union1d(q, c):
        inter = np.count_nonzero((q == label) & (c == label))
        union = np.count_nonzero((q == label) | (c == label))
        ious.append(inter / union)
    return {"warp_miou": float(np.mean(ious)), "warp_accuracy": float(np.mean(q == c)), "warp_overlap": overlap}


def semantic_scores(points_a, points_b, query_mask, query_hw, candidate_mask, candidate_hw,
                    unknown=None, excluded=(), **magsac):
    """All semantic verification scores for one query-candidate pair.

    - inliers: MAGSAC inliers on all matches (as the notebook's geometric score);
    - consistent_inliers: those inliers whose endpoints have the same class;
    - semantic_inlier_ratio: consistent_inliers / max(inliers, 1);
    - filtered_inliers: MAGSAC inliers after removing class-conflicting matches;
    - excluded_inliers: MAGSAC inliers after removing matches on ``excluded`` classes
      (None when no classes are excluded);
    - warp_*: agreement of the query mask warped by the MAGSAC homography.
    """
    a = np.asarray(points_a, np.float32).reshape(-1, 2)
    b = np.asarray(points_b, np.float32).reshape(-1, 2)
    qa, cb = labels_at(query_mask, a, query_hw), labels_at(candidate_mask, b, candidate_hw)
    agree, conflict = class_agreement(qa, cb, unknown)
    h, inliers = homography(a, b, **magsac)
    _, filtered = homography(a[~conflict], b[~conflict], **magsac)
    result = {"matches": int(len(a)), "agreeing_matches": int(agree.sum()), "conflicting_matches": int(conflict.sum()),
              "inliers": int(inliers.sum()), "consistent_inliers": int((inliers & agree).sum()),
              "filtered_inliers": int(filtered.sum()), "excluded_inliers": None}
    result["semantic_inlier_ratio"] = result["consistent_inliers"] / max(result["inliers"], 1)
    if len(excluded):
        keep = ~(np.isin(qa, list(excluded)) | np.isin(cb, list(excluded)))
        result["excluded_inliers"] = int(homography(a[keep], b[keep], **magsac)[1].sum())
    result.update(warp_agreement(query_mask, query_hw, candidate_mask, candidate_hw, h, unknown))
    return result


def class_ids(labels, names):
    """Ids of classes whose name matches any of ``names`` (case-insensitive)."""
    wanted = {n.strip().lower() for n in names}
    return sorted(int(i) for i, label in labels.items() if str(label).strip().lower() in wanted)


# --- Segmentation-guided keypoint selection --------------------------------------------

def prioritise_keypoints(keypoints, mask, unstable, k):
    """Indices of ``k`` keypoints, preferring those outside ``unstable`` classes.

    ``keypoints`` are normalised (x, y) in [-1, 1] in detector confidence order (as
    returned by LoMa's detector for a larger pool). Stable keypoints keep their
    confidence order and are taken first; unstable ones only fill the remaining budget,
    so the matcher always sees ``min(k, len(keypoints))`` keypoints. Returned indices
    are sorted, so with no unstable keypoints the result is exactly the top ``k``.
    """
    points = np.asarray(keypoints, dtype=float).reshape(-1, 2)
    mh, mw = mask.shape
    cols = np.clip(((points[:, 0] + 1) / 2 * mw).astype(int), 0, mw - 1)
    rows = np.clip(((points[:, 1] + 1) / 2 * mh).astype(int), 0, mh - 1)
    on_unstable = np.isin(mask[rows, cols], list(unstable))
    order = np.concatenate([np.flatnonzero(~on_unstable), np.flatnonzero(on_unstable)])
    chosen = np.sort(order[:k])
    return chosen, int((~on_unstable[chosen]).sum())


# --- Matcher-free layout comparison ----------------------------------------------------

def _one_hot(mask, classes):
    return np.stack([(mask == c) for c in classes]).astype(np.float32)


def _rotations(mask, angles):
    """Mask rotated by each angle on an expanded square canvas; outside pixels = SENTINEL."""
    h, w = mask.shape
    side = int(np.ceil(np.hypot(h, w)))
    out = []
    for angle in angles:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1.0)
        m[:, 2] += ((side - w) / 2, (side - h) / 2)
        out.append(cv2.warpAffine(mask.astype(np.uint16), m, (side, side), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=int(SENTINEL)))
    return np.stack(out)


KAPPA_CEILING = 0.9  # Chance agreement above this is treated as 0.9 in the kappa denominator.


class LayoutBase:
    """Precomputed rotations and spectra of one query mask for :func:`layout_score`.

    ``size`` is the side the query mask is resized to; candidates are compared at
    ``scales`` (template side as a fraction of ``size``) and every angle.
    """

    def __init__(self, mask, classes, size=64, angles=range(0, 360, 30), scales=(0.35, 0.5, 0.7, 1.0),
                 unknown=None, min_overlap=0.5):
        self.classes = [c for c in classes if c != unknown]
        self.unknown, self.min_overlap, self.size = unknown, min_overlap, size
        self.scales = tuple(scales)
        small = cv2.resize(np.asarray(mask).astype(np.uint16), (size, size), interpolation=cv2.INTER_NEAREST)
        rotated = _rotations(small, angles)                     # (R, S, S)
        self.fft_size = fft.next_fast_len(rotated.shape[-1] + size, real=True)
        onehot = np.stack([_one_hot(r, self.classes) for r in rotated])  # (R, K, S, S); outside/unknown are all-zero
        shape = (self.fft_size, self.fft_size)
        self.spectrum = fft.rfft2(onehot, s=shape)
        self.known_spectrum = fft.rfft2(onehot.sum(1), s=shape)

    def score(self, mask):
        """Best Cohen's kappa of class agreement over all placements (0 without evidence).

        Chance agreement is local: the query's class mix under the template weighted by
        the template's class fractions, so a uniform template parked on a uniform query
        region scores 0, not 1. The denominator is floored at ``1 - KAPPA_CEILING`` to
        avoid amplifying noise where both sides are almost one class.
        """
        if not self.classes:
            return 0.0
        best = None
        shape = (self.fft_size, self.fft_size)
        for scale in self.scales:
            side = max(4, int(round(scale * self.size)))
            template = cv2.resize(np.asarray(mask).astype(np.uint16), (side, side), interpolation=cv2.INTER_NEAREST)
            onehot = _one_hot(template, self.classes)
            known = onehot.sum()
            if known == 0:
                continue
            fractions = onehot.sum((1, 2)) / known
            spectrum = np.conj(fft.rfft2(onehot, s=shape))
            known_spectrum = spectrum.sum(0)
            agree = fft.irfft2((self.spectrum * spectrum[None]).sum(1), s=shape)
            overlap = fft.irfft2(self.known_spectrum * known_spectrum[None], s=shape)
            # einsum (not tensordot): tensordot calls multithreaded BLAS, which oversubscribes shared pods.
            mixed = np.einsum("rkhw,k->rhw", self.spectrum, fractions.astype(self.spectrum.real.dtype))
            chance = fft.irfft2(mixed * known_spectrum[None], s=shape)
            # At least one overlapping pixel: tiny masks would otherwise admit empty placements (0 / 0).
            valid = overlap >= max(self.min_overlap * known, 1) - 0.5
            if not valid.any():
                continue
            observed = np.clip(agree[valid] / overlap[valid], 0, 1)
            expected = np.clip(chance[valid] / overlap[valid], 0, 1)
            kappa = (observed - expected) / np.maximum(1 - expected, 1 - KAPPA_CEILING)
            value = float(kappa.max())
            best = value if best is None else max(best, value)
        return 0.0 if best is None else best


def built_up_fraction(mask, ids, unknown=None):
    """Fraction of known pixels labelled with any of ``ids`` (e.g. buildings and roads)."""
    mask = np.asarray(mask)
    known = mask != unknown if unknown is not None else np.ones(mask.shape, bool)
    return float(np.isin(mask[known], list(ids)).mean()) if known.any() else 0.0
