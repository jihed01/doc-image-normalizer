"""Coarse rotation estimation for skew beyond the fine deskew range.

Character-sized connected components are projected along candidate angles; text
lines produce the sharpest profile when the angle matches their direction.

Limits: a profile cannot tell a page from the same page turned by 180 degrees,
so the smallest correcting rotation is assumed. Near-90-degree pages are left
unchanged because both directions are equally plausible.
"""

import cv2
import numpy as np

_ANALYSIS_LONG_SIDE = 1500
_MIN_ANALYSIS_SIDE = 32
_FINE_DESKEW_RANGE_DEGREES = 15.0
_MAX_COARSE_DEGREES = 85.0
_MIN_COMPONENTS = 80
_MIN_PEAK_RATIO = 1.25
_PROFILE_BIN_PIXELS = 2.0


def _character_centroids(gray: np.ndarray) -> np.ndarray:
    """Return centroids of dark components whose size is plausible for text."""
    scale = min(1.0, _ANALYSIS_LONG_SIDE / max(gray.shape))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    _, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    sides = stats[1:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]]
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = (areas >= 6) & (sides.max(axis=1) <= 40)
    return np.asarray(centroids[1:][keep], dtype=np.float64)


def _follows_neighbors(points: np.ndarray, rotation_degrees: float) -> bool:
    """Check that nearest neighbors lie along the candidate line direction.

    Characters sit closer within a line than across lines. This rejects the
    perpendicular direction, where aligned columns also give a sharp profile.
    """
    sample = points[:: max(1, len(points) // 600)]
    offsets = points[None, :, :] - sample[:, None, :]
    distances = np.einsum("ijk,ijk->ij", offsets, offsets)
    distances[distances < 1.0] = np.inf
    nearest = offsets[np.arange(len(sample)), distances.argmin(axis=1)]
    radians = np.radians(rotation_degrees)
    across = nearest[:, 1] * np.cos(radians) - nearest[:, 0] * np.sin(radians)
    along = nearest[:, 0] * np.cos(radians) + nearest[:, 1] * np.sin(radians)
    return bool(np.mean(np.abs(along) > np.abs(across)) > 0.5)


def _profile_score(points: np.ndarray, rotation_degrees: float) -> float:
    radians = np.radians(rotation_degrees)
    rows = points[:, 1] * np.cos(radians) - points[:, 0] * np.sin(radians)
    bins = ((rows - rows.min()) / _PROFILE_BIN_PIXELS).astype(np.int64)
    counts = np.bincount(bins).astype(np.float64)
    return float(np.dot(counts, counts))


def estimate_coarse_skew(image: np.ndarray) -> float:
    """Return a large source skew in degrees, or 0.0 when there is none to apply.

    Positive values follow OpenCV's convention, like the fine estimator. Only
    skew between the fine range and near-vertical is reported.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if min(gray.shape) < _MIN_ANALYSIS_SIDE:
        return 0.0
    points = _character_centroids(gray)
    if len(points) < _MIN_COMPONENTS:
        return 0.0

    candidates = np.arange(-89.0, 90.0, 1.0)
    scores = np.array([_profile_score(points, angle) for angle in candidates])
    coarse = float(candidates[np.argmax(scores)])
    fine = np.arange(coarse - 1.0, coarse + 1.01, 0.2)
    fine_scores = [_profile_score(points, angle) for angle in fine]
    rotation = float(fine[int(np.argmax(fine_scores))])

    if not _FINE_DESKEW_RANGE_DEGREES < abs(rotation) <= _MAX_COARSE_DEGREES:
        return 0.0
    near_upright = scores[np.abs(candidates) <= _FINE_DESKEW_RANGE_DEGREES].max()
    if max(fine_scores) < _MIN_PEAK_RATIO * near_upright:
        return 0.0
    if not _follows_neighbors(points, rotation):
        return 0.0
    return -rotation
