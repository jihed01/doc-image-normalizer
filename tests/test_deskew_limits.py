import math

import pytest

from doc_normalizer.config import (
    MAX_OUTPUT_IMAGE_DIMENSION,
    MAX_OUTPUT_IMAGE_PIXELS,
)
from doc_normalizer.core.deskew import (
    OutputImageLimitError,
    expanded_canvas_size,
)


def test_canvas_size_accepts_valid_dimensions():
    width, height = expanded_canvas_size(4000, 4000, 0)

    assert width == 4000
    assert height == 4000
    assert width * height <= MAX_OUTPUT_IMAGE_PIXELS


def test_canvas_size_accepts_valid_rotation():
    width, height = expanded_canvas_size(4000, 4000, 45)

    assert width > 4000
    assert height > 4000
    assert width <= MAX_OUTPUT_IMAGE_DIMENSION
    assert height <= MAX_OUTPUT_IMAGE_DIMENSION
    assert width * height <= MAX_OUTPUT_IMAGE_PIXELS


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (0, 100),
        (100, 0),
        (-1, 100),
        (100, -1),
    ],
)
def test_canvas_size_rejects_invalid_dimensions(width, height):
    with pytest.raises(ValueError):
        expanded_canvas_size(width, height, 0)


@pytest.mark.parametrize("angle", [math.nan, math.inf, -math.inf])
def test_canvas_size_rejects_non_finite_angles(angle):
    with pytest.raises(ValueError):
        expanded_canvas_size(100, 100, angle)


def test_canvas_size_rejects_excessive_side_length():
    with pytest.raises(OutputImageLimitError):
        expanded_canvas_size(
            MAX_OUTPUT_IMAGE_DIMENSION + 1,
            2,
            0,
        )


def test_canvas_size_rejects_excessive_pixel_count():
    with pytest.raises(OutputImageLimitError):
        expanded_canvas_size(6500, 6500, 0)


def test_canvas_size_rejects_rotation_exceeding_pixel_budget():
    with pytest.raises(OutputImageLimitError):
        expanded_canvas_size(5000, 5000, 45)
