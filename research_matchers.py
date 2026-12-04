"""Additional point matchers for the matcher-strength experiment (notebook section 6.2).

Every matcher returns matched (x, y) pixel coordinates in each image's original size,
like LoMa-R, so MAGSAC and fusion work unchanged.
"""
import numpy as np

LIGHTGLUE_FEATURES = {"SuperPoint": "superpoint", "ALIKED": "aliked"}


def lightglue_matcher(name, device, max_keypoints=2048):
    """(extract, match) for LightGlue with the ``name`` detector ("SuperPoint" or "ALIKED").

    ``extract(path)`` returns features for one image, so a query's features can be reused
    for all its candidates; ``match(f0, f1)`` returns two (N, 2) float32 point arrays.
    Extractors keep LightGlue's default preprocessing (long side resized to 1024 px);
    keypoints come back in original-image pixels.
    """
    import torch
    from lightglue import ALIKED, LightGlue, SuperPoint
    from lightglue.utils import load_image

    features = LIGHTGLUE_FEATURES[name]
    extractor = {"superpoint": SuperPoint, "aliked": ALIKED}[features](max_num_keypoints=max_keypoints).eval().to(device)
    matcher = LightGlue(features=features).eval().to(device)

    def extract(path):
        return extractor.extract(load_image(str(path)).to(device))

    def match(f0, f1):
        pairs = matcher({"image0": f0, "image1": f1})["matches"][0]
        a = f0["keypoints"][0][pairs[:, 0]]
        b = f1["keypoints"][0][pairs[:, 1]]
        return tuple(np.asarray(x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x,
                                np.float32).reshape(-1, 2) for x in (a, b))

    return extract, match


def rotation_degrees(h):
    """In-plane rotation of homography ``h`` in degrees, folded to [0, 180]."""
    h = np.asarray(h, float)
    return float(abs(np.degrees(np.arctan2(h[1, 0] - h[0, 1], h[0, 0] + h[1, 1]))))


ROTATION_BINS = ((0, 45, "0–45°"), (45, 135, "45–135°"), (135, 180.001, "135–180°"))


def rotation_bin(angle):
    """Label of the rotation bin for ``angle`` (None for an unknown rotation)."""
    if angle is None:
        return None
    return next(label for low, high, label in ROTATION_BINS if low <= angle < high)
