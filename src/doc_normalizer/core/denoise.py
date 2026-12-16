"""Conservative document denoising and adaptive binarization."""

import cv2
import numpy as np

_BORDER_DARK_THRESHOLD = 50
_BORDER_COVERAGE_THRESHOLD = 0.85
_MAX_BORDER_FRACTION = 0.05

_BLUR_KERNEL_SIZE = 5
_ADAPTIVE_BLOCK_SIZE = 31
_ADAPTIVE_C = 30


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Validate the input and return an 8-bit grayscale image."""
    if not isinstance(image, np.ndarray):
        raise ValueError("Input image must be a NumPy array.")

    if image.dtype != np.uint8:
        raise ValueError("Input image must use uint8 pixel values.")

    if image.ndim == 2:
        gray = image.copy()
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Input image must be grayscale or a three-channel BGR image.")

    if min(gray.shape) < 3:
        raise ValueError("Input image dimensions must be at least 3x3 pixels.")

    return gray


def _detect_edge_border_thickness(
    gray: np.ndarray,
    axis: int,
    from_end: bool = False,
) -> int:
    """Detect a continuous dark border attached to one image edge.

    A row or column is considered part of a border only when at least
    85% of its pixels are dark. Detection is limited to 5% of the
    smallest image dimension to avoid removing document content.
    """
    height, width = gray.shape
    max_thickness = max(
        1,
        int(min(height, width) * _MAX_BORDER_FRACTION),
    )

    edge_length = height if axis == 1 else width
    thickness = 0

    for offset in range(min(max_thickness, edge_length)):
        index = -1 - offset if from_end else offset

        if axis == 0:
            edge = gray[index, :]
        else:
            edge = gray[:, index]

        dark_coverage = np.mean(edge < _BORDER_DARK_THRESHOLD)

        if dark_coverage < _BORDER_COVERAGE_THRESHOLD:
            break

        thickness += 1

    return thickness


def _remove_dark_edge_borders(gray: np.ndarray) -> np.ndarray:
    """Remove only continuous, strongly supported dark edge borders."""
    height, width = gray.shape

    top = _detect_edge_border_thickness(gray, axis=0)
    bottom = _detect_edge_border_thickness(gray, axis=0, from_end=True)
    left = _detect_edge_border_thickness(gray, axis=1)
    right = _detect_edge_border_thickness(gray, axis=1, from_end=True)

    result = gray.copy()

    if top:
        result[:top, :] = 255

    if bottom:
        result[height - bottom :, :] = 255

    if left:
        result[:, :left] = 255

    if right:
        result[:, width - right :] = 255

    return result


def denoise_and_binarize(image: np.ndarray) -> np.ndarray:
    """Reduce image noise and produce a binary document image.

    Processing steps:
    1. Validate and convert the input to grayscale.
    2. Remove strongly supported dark acquisition borders.
    3. Apply Gaussian smoothing.
    4. Apply adaptive Gaussian thresholding.

    Returns:
        A two-dimensional uint8 binary image containing only 0 and 255.
    """
    gray = _to_grayscale(image)

    gray = _remove_dark_edge_borders(gray)

    blurred = cv2.GaussianBlur(
        gray,
        (_BLUR_KERNEL_SIZE, _BLUR_KERNEL_SIZE),
        0,
    )

    min_dimension = min(gray.shape)

    block_size = min(
        _ADAPTIVE_BLOCK_SIZE,
        min_dimension if min_dimension % 2 else min_dimension - 1,
    )

    binarized = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        _ADAPTIVE_C,
    )

    return binarized
