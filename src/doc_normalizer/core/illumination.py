"""Shadow and uneven-illumination correction that keeps grayscale detail."""

import cv2
import numpy as np

_BACKGROUND_SCALE = 0.25
_MIN_SCALED_SIDE = 16
_MIN_KERNEL = 11


def remove_shadows(image: np.ndarray) -> np.ndarray:
    """Divide the page by its estimated background and return a grayscale image.

    The background is estimated on a downscaled copy with a morphological close
    (which erases dark strokes) followed by a blur. Very small images are
    returned as grayscale without correction.
    """
    if image.dtype != np.uint8:
        raise ValueError("Input image must use uint8 pixel values.")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Input image must be grayscale or a three-channel BGR image.")

    height, width = gray.shape
    if min(height, width) * _BACKGROUND_SCALE < _MIN_SCALED_SIDE:
        return gray.copy()

    small = cv2.resize(
        gray,
        None,
        fx=_BACKGROUND_SCALE,
        fy=_BACKGROUND_SCALE,
        interpolation=cv2.INTER_AREA,
    )
    size = max(_MIN_KERNEL, (max(31, (min(height, width) // 40) | 1) // 4) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), size / 2)
    background = cv2.resize(background, (width, height))
    return cv2.divide(gray, background, scale=255)
