"""Semantic verification of point matches with segmentation masks.

Matches are (N, 2) arrays of (x, y) pixel coordinates in each image's original size,
as returned by LoMa-R. Masks are label maps, usually downsampled to a fixed size;
``image_hw`` gives the original (height, width) used to scale coordinates.
"""
import cv2
import numpy as np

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
