"""Deterministic skew estimation and content-preserving deskew rotation.

The estimator uses near-horizontal probabilistic Hough segments. Its reliability
flag is a rule-based heuristic, not a calibrated probability: it requires multiple
coherent, sufficiently long segments. The returned angle describes the source
skew using OpenCV's positive-rotation convention; correction applies the inverse.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from doc_normalizer.config import (
    MAX_OUTPUT_IMAGE_DIMENSION,
    MAX_OUTPUT_IMAGE_PIXELS,
)

_CANNY_LOW_THRESHOLD = 50
_CANNY_HIGH_THRESHOLD = 150
_HOUGH_ANGLE_BINS = 720
_MAX_SKEW_DEGREES = 15.0
_OUTLIER_TOLERANCE_DEGREES = 1.5
_MAX_ANGULAR_DEVIATION_DEGREES = 1.5
_MIN_SUPPORTING_SEGMENTS = 2
_MIN_SUPPORT_LENGTH_FRACTION = 0.12
_MIN_SUPPORT_LENGTH_PIXELS = 40.0
_MIN_INLIER_LENGTH_FRACTION = 0.6
_MIN_TRACK_SEPARATION_PIXELS = 10.0
_MIN_TRACK_SEPARATION_FRACTION = 0.02
_MIN_ROTATION_DEGREES = 0.1
# Angles do not depend on scale, so large pages are analyzed downscaled.
_ANALYSIS_LONG_SIDE = 1600
# Share of each side ignored on a second attempt, to drop background objects.
_BACKGROUND_MARGIN = 0.15


class OutputImageLimitError(ValueError):
    """Raised before rotation when the expanded raster exceeds its safety budget."""


def expanded_canvas_size(
    width: int,
    height: int,
    angle_degrees: float,
) -> tuple[int, int]:
    """Calculate and bound the expanded canvas before allocating its raster.

    The initial limits (12,000 pixels per side and 40 megapixels) allow the
    geometric expansion expected from the 8,000-pixel/20-megapixel input caps
    while retaining a hard guard against unexpectedly large output arrays.
    These are policy limits, not benchmark-derived capacity guarantees.
    """
    if width < 1 or height < 1 or not math.isfinite(angle_degrees):
        raise ValueError(
            "Canvas dimensions must be positive and the angle must be finite."
        )
    radians = math.radians(angle_degrees)
    cosine = abs(math.cos(radians))
    sine = abs(math.sin(radians))
    output_width = int(math.ceil(width * cosine + height * sine))
    output_height = int(math.ceil(height * cosine + width * sine))
    if (
        output_width > MAX_OUTPUT_IMAGE_DIMENSION
        or output_height > MAX_OUTPUT_IMAGE_DIMENSION
        or output_width * output_height > MAX_OUTPUT_IMAGE_PIXELS
    ):
        raise OutputImageLimitError(
            "The deskewed image exceeds the configured output raster limits."
        )
    return output_width, output_height


@dataclass(frozen=True, slots=True)
class SkewEstimate:
    """Skew angle and evidence used to decide whether correction is reliable.

    ``angular_deviation_degrees`` is the length-weighted mean absolute deviation
    of accepted Hough segments. It is None when no horizontal evidence exists.
    Neither this value nor ``is_reliable`` represents a probability.
    """

    angle_degrees: float
    is_reliable: bool
    supporting_segments: int
    supporting_tracks: int
    angular_deviation_degrees: float | None


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Validate the deskew input contract and return an 8-bit gray image."""
    if image.dtype != np.uint8:
        raise ValueError("Input image must use uint8 pixel values.")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Input image must be grayscale or a three-channel BGR image.")
    if min(gray.shape) < 2:
        raise ValueError("Input image dimensions must be at least 2x2 pixels.")
    return gray


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Return a deterministic weighted median for one-dimensional arrays."""
    order = np.argsort(values)
    sorted_weights = weights[order]
    midpoint = float(np.sum(sorted_weights)) / 2.0
    index = int(np.searchsorted(np.cumsum(sorted_weights), midpoint, side="left"))
    return float(values[order[min(index, len(order) - 1)]])


def estimate_skew(image: np.ndarray) -> SkewEstimate:
    """Estimate skew, retrying on the central region when the frame is unclear.

    Keyboards, tablecloths or table edges around a photographed page can break
    the angular consensus. The full-frame result is kept unless only the central
    region is reliable.
    """
    estimate = _estimate_region_skew(image)
    if estimate.is_reliable:
        return estimate
    height, width = image.shape[:2]
    top, left = int(height * _BACKGROUND_MARGIN), int(width * _BACKGROUND_MARGIN)
    center = image[top : height - top, left : width - left]
    if min(center.shape[:2]) < 2:
        return estimate
    central = _estimate_region_skew(center)
    return central if central.is_reliable else estimate


def _estimate_region_skew(image: np.ndarray) -> SkewEstimate:
    """Estimate source skew from coherent near-horizontal Hough segments.

    Assumptions and limits:
    - The image is an 8-bit grayscale or three-channel BGR raster.
    - Useful evidence contains multiple approximately horizontal edges or text
      strokes. The search is limited to +/-15 degrees; larger rotations belong
      to orientation detection, which is a separate capability.
    - Table rules can provide valid evidence, but a single isolated line is not
      enough to establish a reliable document angle.

    Reliability requires at least two distinct inlier line tracks, adequate
    total segment length, a dominant angular consensus, and low angular
    dispersion. These are deterministic acceptance rules, not probability
    calibration.
    """
    gray = _to_grayscale(image)
    scale = _ANALYSIS_LONG_SIDE / max(gray.shape)
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, _CANNY_LOW_THRESHOLD, _CANNY_HIGH_THRESHOLD)

    height, width = gray.shape
    minimum_line_length = max(20, int(round(width * 0.075)))
    minimum_line_gap = max(5, int(round(width * 0.015)))
    hough_threshold = max(20, int(round(minimum_line_length * 0.75)))
    detected_lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=math.pi / _HOUGH_ANGLE_BINS,
        threshold=hough_threshold,
        minLineLength=minimum_line_length,
        maxLineGap=minimum_line_gap,
    )
    if detected_lines is None:
        return SkewEstimate(0.0, False, 0, 0, None)

    segments = np.asarray(detected_lines).reshape(-1, 4)
    angles: list[float] = []
    lengths: list[float] = []
    line_intercepts: list[float] = []
    for x1, y1, x2, y2 in segments:
        delta_x = float(x2 - x1)
        delta_y = float(y2 - y1)
        length = math.hypot(delta_x, delta_y)
        if length < minimum_line_length:
            continue
        # Image coordinates grow downward, hence the negated vertical delta.
        angle = math.degrees(math.atan2(-delta_y, delta_x))
        while angle > 90.0:
            angle -= 180.0
        while angle < -90.0:
            angle += 180.0
        if abs(angle) <= _MAX_SKEW_DEGREES:
            angles.append(angle)
            lengths.append(length)
            midpoint_x = (float(x1) + float(x2)) / 2.0
            midpoint_y = (float(y1) + float(y2)) / 2.0
            line_intercepts.append(
                midpoint_y + math.tan(math.radians(angle)) * midpoint_x
            )

    if not angles:
        return SkewEstimate(0.0, False, 0, 0, None)

    angle_values = np.asarray(angles, dtype=np.float64)
    length_values = np.asarray(lengths, dtype=np.float64)
    preliminary_angle = _weighted_median(angle_values, length_values)
    inliers = np.abs(angle_values - preliminary_angle) <= _OUTLIER_TOLERANCE_DEGREES
    inlier_angles = angle_values[inliers]
    inlier_lengths = length_values[inliers]
    inlier_intercepts = np.asarray(line_intercepts, dtype=np.float64)[inliers]
    total_length = float(np.sum(length_values))
    support_length = float(np.sum(inlier_lengths))
    inlier_fraction = support_length / total_length
    angle = float(np.average(inlier_angles, weights=inlier_lengths))
    dispersion = float(
        np.average(np.abs(inlier_angles - angle), weights=inlier_lengths)
    )
    track_separation = max(
        _MIN_TRACK_SEPARATION_PIXELS,
        height * _MIN_TRACK_SEPARATION_FRACTION,
    )
    track_centers: list[float] = []
    for intercept in sorted(float(value) for value in inlier_intercepts):
        if not track_centers or intercept - track_centers[-1] > track_separation:
            track_centers.append(intercept)
        else:
            track_centers[-1] = (track_centers[-1] + intercept) / 2.0

    minimum_support_length = max(
        _MIN_SUPPORT_LENGTH_PIXELS,
        width * _MIN_SUPPORT_LENGTH_FRACTION,
    )
    reliable = (
        len(inlier_angles) >= _MIN_SUPPORTING_SEGMENTS
        and len(track_centers) >= 2
        and support_length >= minimum_support_length
        and inlier_fraction >= _MIN_INLIER_LENGTH_FRACTION
        and dispersion <= _MAX_ANGULAR_DEVIATION_DEGREES
    )
    return SkewEstimate(
        angle_degrees=angle,
        is_reliable=reliable,
        supporting_segments=int(len(inlier_angles)),
        supporting_tracks=len(track_centers),
        angular_deviation_degrees=dispersion,
    )


def estimate_skew_angle(image: np.ndarray) -> float:
    """Return a reliable source-skew angle, or zero when evidence is insufficient.

    Kept as a compact compatibility interface for callers that only need an
    angle. Use :func:`estimate_skew` when the reliability evidence is required.
    """
    estimate = estimate_skew(image)
    return estimate.angle_degrees if estimate.is_reliable else 0.0


def deskew_image(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Correct reliable skew and return the corrected image and source angle.

    The image is rotated on an expanded canvas with a white constant border, so
    corners are not discarded by fitting the result back to the source bounds.
    Unreliable or insignificant estimates return an unchanged copy and angle 0.
    """
    estimate = estimate_skew(image)
    if not estimate.is_reliable or abs(estimate.angle_degrees) < _MIN_ROTATION_DEGREES:
        return image.copy(), 0.0

    return rotate_expanded(image, estimate.angle_degrees), estimate.angle_degrees


def rotate_expanded(image: np.ndarray, skew_degrees: float) -> np.ndarray:
    """Undo a source skew on an expanded white canvas within the output limits."""
    height, width = image.shape[:2]
    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    rotation = cv2.getRotationMatrix2D(center, -skew_degrees, 1.0)
    output_width, output_height = expanded_canvas_size(
        width,
        height,
        skew_degrees,
    )
    rotation[0, 2] += (output_width - 1) / 2.0 - center[0]
    rotation[1, 2] += (output_height - 1) / 2.0 - center[1]
    corrected = cv2.warpAffine(
        image,
        rotation,
        (output_width, output_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return corrected
