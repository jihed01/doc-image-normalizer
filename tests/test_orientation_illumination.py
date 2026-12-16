import cv2
import numpy as np
import pytest

from doc_normalizer.api.main import _limit_long_side
from doc_normalizer.core.deskew import estimate_skew, rotate_expanded
from doc_normalizer.core.illumination import remove_shadows
from doc_normalizer.core.orientation import estimate_coarse_skew


def _text_page() -> np.ndarray:
    page = np.full((1400, 1000), 255, np.uint8)
    words = "invoice total amount due within thirty days tax net payable ref".split()
    random = np.random.default_rng(0)
    for row in range(24):
        cv2.putText(
            page,
            " ".join(random.choice(words, 7)),
            (60 + int(random.integers(0, 60)), 120 + row * 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            0,
            2,
        )
    return page


@pytest.mark.parametrize("skew", [-79.0, -40.0, -18.0, 25.0, 60.0])
def test_coarse_skew_finds_large_rotations(skew: float) -> None:
    rotated = rotate_expanded(_text_page(), -skew)

    assert estimate_coarse_skew(rotated) == pytest.approx(skew, abs=1.0)


@pytest.mark.parametrize("skew", [0.0, 5.0, -12.0, 90.0])
def test_coarse_skew_leaves_other_rotations_alone(skew: float) -> None:
    page = _text_page()
    rotated = page if skew == 0.0 else rotate_expanded(page, -skew)

    assert estimate_coarse_skew(rotated) == 0.0


def test_coarse_skew_ignores_blank_and_tiny_images() -> None:
    assert estimate_coarse_skew(np.full((500, 500), 255, np.uint8)) == 0.0
    assert estimate_coarse_skew(np.full((2, 2), 255, np.uint8)) == 0.0


def test_remove_shadows_evens_out_background_and_keeps_text() -> None:
    gradient = np.linspace(0.35, 1.0, 1000)
    shaded = (_text_page() * gradient).astype(np.uint8)

    result = remove_shadows(shaded)

    blank_rows = result[:60]
    assert blank_rows.min() > 240
    assert (result < 128).sum() > 0.8 * (_text_page() < 128).sum()


def test_remove_shadows_handles_tiny_and_rejects_bad_input() -> None:
    assert remove_shadows(np.full((2, 2, 3), 255, np.uint8)).shape == (2, 2)
    with pytest.raises(ValueError):
        remove_shadows(np.zeros((10, 10), np.float32))


def test_response_long_side_is_limited() -> None:
    assert _limit_long_side(np.zeros((6000, 3000), np.uint8)).shape == (3000, 1500)
    assert _limit_long_side(np.zeros((800, 600), np.uint8)).shape == (800, 600)


def test_deskew_ignores_background_clutter_around_the_page() -> None:
    page = rotate_expanded(_text_page(), 8.0)
    height, width = page.shape
    frame = np.full((int(height / 0.72), int(width / 0.72)), 255, np.uint8)
    top, left = (frame.shape[0] - height) // 2, (frame.shape[1] - width) // 2
    frame[top : top + height, left : left + width] = page
    for row in range(10, top - 10, 12):
        cv2.line(frame, (0, row), (frame.shape[1], row), 0, 3)

    estimate = estimate_skew(frame)

    assert estimate.is_reliable
    assert estimate.angle_degrees == pytest.approx(-8.0, abs=0.5)
