import cv2
import numpy as np
import pytest

from doc_normalizer.config import (
    MAX_OUTPUT_IMAGE_DIMENSION,
    MAX_OUTPUT_IMAGE_PIXELS,
)
from doc_normalizer.core.denoise import denoise_and_binarize
from doc_normalizer.core.deskew import (
    OutputImageLimitError,
    deskew_image,
    estimate_skew,
    estimate_skew_angle,
    expanded_canvas_size,
)

# ==================================================================================
#  DESKEWING
# ==================================================================================

# Test that the algorithm detects the skew angle accurately and corrects the image.


def test_deskew_image_accuracy(
    synthetic_skewed_image: tuple[np.ndarray, float],
) -> None:
    """Verify skew angle detection and image correction."""
    image, expected_angle = synthetic_skewed_image

    # Run the deskewing algorithm.
    corrected_image, detected_angle = deskew_image(image)

    # Verify that the detected angle is within 0.5 degrees of the expected angle.
    assert abs(detected_angle - expected_angle) < 0.5

    # The expanded canvas must preserve the source content instead of cropping it.
    assert corrected_image.shape[0] > image.shape[0]
    assert corrected_image.shape[1] > image.shape[1]
    assert np.all(corrected_image[0, 0] == 255)

    # Verify that the corrected image differs from the input image.
    assert not np.array_equal(corrected_image, image)
    source_ink = np.count_nonzero(image[:, :, 0] < 128)
    corrected_ink = np.count_nonzero(corrected_image[:, :, 0] < 128)
    assert corrected_ink >= source_ink * 0.9


def test_estimate_skew_reports_angle_and_heuristic_reliability(
    synthetic_skewed_image: tuple[np.ndarray, float],
) -> None:
    image, expected_angle = synthetic_skewed_image

    estimate = estimate_skew(image)

    assert estimate.is_reliable
    assert estimate.angle_degrees == pytest.approx(expected_angle, abs=0.5)
    assert estimate.supporting_segments >= 2
    assert estimate.angular_deviation_degrees is not None
    assert estimate.angular_deviation_degrees <= 1.5
    assert estimate_skew_angle(image) == pytest.approx(expected_angle, abs=0.5)


# Test that the deskewing algorithm reduces the image's geometric skew.


def test_deskew_image_reduces_skew(
    synthetic_skewed_image: tuple[np.ndarray, float],
) -> None:
    """Verify that deskewing reduces the image's geometric skew."""
    image, _ = synthetic_skewed_image

    corrected_image, _ = deskew_image(image)

    # Measure the longest rectangle edge to determine its orientation.
    def get_rectangle_angle(input_image: np.ndarray) -> float:
        """Estimate the dominant rectangle orientation in degrees."""
        gray = cv2.cvtColor(input_image, cv2.COLOR_BGR2GRAY)
        binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )[1]

        # Extract foreground pixel coordinates in (x, y) order.
        points = np.column_stack(np.where(binary > 0)[::-1])
        rectangle = cv2.minAreaRect(points.astype(np.float32))
        corners = cv2.boxPoints(rectangle)

        # Find the longest edge of the rotated rectangle.
        edges = np.roll(corners, -1, axis=0) - corners
        lengths = np.linalg.norm(edges, axis=1)
        longest_edge = edges[np.argmax(lengths)]

        angle = float(np.degrees(np.arctan2(longest_edge[1], longest_edge[0])))

        # Normalize the orientation to the range [-90, 90].
        if angle > 90:
            angle -= 180
        elif angle < -90:
            angle += 180

        return angle

    original_angle = get_rectangle_angle(image)
    corrected_angle = get_rectangle_angle(corrected_image)

    # Verify that the corrected image has less skew than the original image.
    assert abs(corrected_angle) < abs(original_angle)


# Test that an image without skew is returned without unnecessary rotation.


def test_deskew_image_without_skew() -> None:
    """Verify that an image without skew remains unchanged."""
    image = np.full((400, 400, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (100, 150), (300, 250), (0, 0, 0), -1)

    corrected_image, detected_angle = deskew_image(image)

    # Verify that no rotation is detected.
    assert detected_angle == 0.0

    # Verify that the image remains unchanged.
    assert np.array_equal(corrected_image, image)


# Test that a blank image is handled without errors.


def test_deskew_image_blank() -> None:
    """Verify that a blank image is returned unchanged."""
    image = np.full((400, 400, 3), 255, dtype=np.uint8)

    corrected_image, detected_angle = deskew_image(image)
    estimate = estimate_skew(image)

    # Verify that no skew is detected.
    assert detected_angle == 0.0
    assert not estimate.is_reliable
    assert estimate.angle_degrees == 0.0
    assert estimate.supporting_segments == 0

    # Verify that the output matches the input.
    assert np.array_equal(corrected_image, image)


def test_estimate_skew_uses_horizontal_table_lines() -> None:
    image = np.full((400, 400), 255, dtype=np.uint8)
    for x in (60, 160, 260, 340):
        cv2.line(image, (x, 50), (x, 350), 0, 2)
    for y in (50, 110, 170, 230, 290, 350):
        cv2.line(image, (60, y), (340, y), 0, 2)
    rotation = cv2.getRotationMatrix2D((200, 200), -4.0, 1.0)
    skewed_table = cv2.warpAffine(image, rotation, (400, 400), borderValue=255)

    estimate = estimate_skew(skewed_table)

    assert estimate.is_reliable
    assert estimate.angle_degrees == pytest.approx(-4.0, abs=0.5)


def test_estimate_skew_rejects_image_without_horizontal_evidence() -> None:
    image = np.full((400, 400), 255, dtype=np.uint8)
    cv2.line(image, (200, 60), (200, 340), 0, 3)

    estimate = estimate_skew(image)
    corrected_image, detected_angle = deskew_image(image)

    assert not estimate.is_reliable
    assert estimate.angle_degrees == 0.0
    assert detected_angle == 0.0
    assert np.array_equal(corrected_image, image)


def test_estimate_skew_rejects_single_isolated_horizontal_line() -> None:
    image = np.full((400, 400), 255, dtype=np.uint8)
    cv2.line(image, (40, 200), (360, 200), 0, 3)
    rotation = cv2.getRotationMatrix2D((200, 200), 5.0, 1.0)
    skewed_line = cv2.warpAffine(image, rotation, (400, 400), borderValue=255)

    estimate = estimate_skew(skewed_line)
    corrected_image, detected_angle = deskew_image(skewed_line)

    assert not estimate.is_reliable
    assert detected_angle == 0.0
    assert np.array_equal(corrected_image, skewed_line)


def test_expanded_canvas_size_respects_output_limits() -> None:
    width, height = expanded_canvas_size(400, 300, 5.0)

    assert width > 400
    assert height > 300
    assert width <= MAX_OUTPUT_IMAGE_DIMENSION
    assert height <= MAX_OUTPUT_IMAGE_DIMENSION
    assert width * height <= MAX_OUTPUT_IMAGE_PIXELS


def test_expanded_canvas_size_rejects_excessive_output_before_allocation() -> None:
    with pytest.raises(OutputImageLimitError):
        expanded_canvas_size(20_000, 20_000, 45.0)


# ==================================================================================
# DENOISE AND BINARIZE
# ==================================================================================

# Test denoise and binarize output shape and size


def test_denoise_and_binarize_output_shape_and_type() -> None:
    """Test output dimensions and binary pixel values."""

    noisy_image = np.random.randint(
        0,
        256,
        (200, 200),
        dtype=np.uint8,
    )

    processed_img = denoise_and_binarize(noisy_image)

    assert processed_img.shape == noisy_image.shape

    unique_values = np.unique(processed_img)
    assert set(unique_values).issubset({0, 255})


# Test denoise and binarize grayscale and BGR


def test_denoise_and_binarize_grayscale_and_bgr() -> None:
    """Test that grayscale and BGR inputs preserve image dimensions."""

    gray_image = np.full((200, 200), 255, dtype=np.uint8)
    cv2.putText(
        gray_image,
        "TEST",
        (30, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        0,
        3,
    )
    bgr_image = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR)

    gray_result = denoise_and_binarize(gray_image)
    bgr_result = denoise_and_binarize(bgr_image)

    assert gray_result.shape == gray_image.shape
    assert bgr_result.shape == gray_image.shape
    assert set(np.unique(gray_result)).issubset({0, 255})
    assert set(np.unique(bgr_result)).issubset({0, 255})


# Test denoise and binarize blank image


def test_denoise_and_binarize_blank_image() -> None:
    """Test that a blank white image remains white after processing."""

    image = np.full((200, 200), 255, dtype=np.uint8)

    result = denoise_and_binarize(image)

    assert result.shape == image.shape
    assert np.all(result == 255)


# Test denoise and binarize rejects invalid dimensioons


def test_denoise_and_binarize_rejects_invalid_dimensions() -> None:
    """Test that unsupported input dimensions raise a ValueError."""

    image = np.zeros((20, 20, 3, 1), dtype=np.uint8)

    with pytest.raises(ValueError):
        denoise_and_binarize(image)


#   test black borders


def test_denoise_and_binarize_removes_black_borders() -> None:
    """Test that black acquisition borders are removed."""

    image = np.full((200, 200), 255, dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (199, 199), 0, thickness=8)
    cv2.putText(
        image,
        "TEST",
        (30, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        0,
        3,
    )

    result = denoise_and_binarize(image)

    assert result.shape == image.shape
    assert np.all(result[0, :] == 255)
    assert np.all(result[-1, :] == 255)
    assert np.all(result[:, 0] == 255)
    assert np.all(result[:, -1] == 255)


def test_denoise_and_binarize_reduces_noise() -> None:
    """Verify that processing reduces noise while preserving text."""
    clean_image = np.full((200, 200), 255, dtype=np.uint8)
    cv2.putText(
        clean_image,
        "TEST",
        (30, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        0,
        3,
    )

    rng = np.random.default_rng(42)
    noise = rng.normal(0, 35, clean_image.shape)
    noisy_image = np.clip(
        clean_image.astype(np.float32) + noise,
        0,
        255,
    ).astype(np.uint8)

    noisy_result = denoise_and_binarize(noisy_image)

    clean_background = clean_image == 255
    clean_text = clean_image < 128

    background_error_before = np.mean(noisy_image[clean_background] < 128)
    background_error_after = np.mean(noisy_result[clean_background] == 0)

    text_retention = np.mean(noisy_result[clean_text] == 0)

    assert background_error_after < background_error_before
    assert text_retention > 0.8


def test_denoise_preserves_text_near_image_edges() -> None:
    """Do not erase legitimate text located near an image edge."""
    image = np.full((200, 200), 255, dtype=np.uint8)

    cv2.putText(
        image,
        "EDGE",
        (2, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        0,
        2,
    )

    result = denoise_and_binarize(image)

    original_text = image[:45, :] < 128
    retained_text = result[:45, :] == 0

    assert np.count_nonzero(original_text) > 0
    assert np.mean(retained_text[original_text]) > 0.8


def test_denoise_rejects_non_uint8_input() -> None:
    image = np.zeros((100, 100), dtype=np.float32)

    with pytest.raises(ValueError, match="uint8"):
        denoise_and_binarize(image)


def test_denoise_rejects_images_smaller_than_three_pixels() -> None:
    image = np.zeros((2, 2), dtype=np.uint8)

    with pytest.raises(ValueError, match="3x3"):
        denoise_and_binarize(image)


def test_denoise_preserves_binary_output() -> None:
    image = np.full((200, 200), 255, dtype=np.uint8)

    cv2.putText(
        image,
        "DOCUMENT",
        (10, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        0,
        2,
    )

    result = denoise_and_binarize(image)

    assert result.dtype == np.uint8
    assert result.ndim == 2
    assert set(np.unique(result)).issubset({0, 255})


def test_deskew_does_not_mutate_input() -> None:
    image = np.full((200, 200, 3), 255, dtype=np.uint8)
    original = image.copy()

    deskew_image(image)

    np.testing.assert_array_equal(image, original)


def test_denoise_does_not_mutate_input() -> None:
    image = np.full((200, 200, 3), 255, dtype=np.uint8)
    original = image.copy()

    denoise_and_binarize(image)

    np.testing.assert_array_equal(image, original)
