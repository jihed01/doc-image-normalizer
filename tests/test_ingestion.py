import struct
import zlib

import cv2
import numpy as np
import pytest

from doc_normalizer.config import MAX_IMAGE_DIMENSION, MAX_IMAGE_PIXELS
from doc_normalizer.core.ingestion import (
    IngestionError,
    inspect_image,
    load_image,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def make_png_header(width: int, height: int) -> bytes:
    """Create a structurally recognizable PNG header with chosen dimensions."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    crc = zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF
    return (
        PNG_SIGNATURE
        + struct.pack(">I", len(ihdr))
        + b"IHDR"
        + ihdr
        + struct.pack(">I", crc)
    )


def make_jpeg_frame_header(width: int, height: int) -> bytes:
    frame = b"\x08" + struct.pack(">HH", height, width) + b"\x01\x01\x11\x00"
    return b"\xff\xd8\xff\xc0" + struct.pack(">H", len(frame) + 2) + frame


def add_exif_orientation(jpeg: bytes, orientation: int) -> bytes:
    tiff = (
        b"MM\x00*\x00\x00\x00\x08"
        + b"\x00\x01"
        + b"\x01\x12\x00\x03\x00\x00\x00\x01"
        + struct.pack(">H", orientation)
        + b"\x00\x00\x00\x00\x00\x00"
    )
    payload = b"Exif\x00\x00" + tiff
    segment = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    return jpeg[:2] + segment + jpeg[2:]


def test_inspect_png_dimensions_before_decode() -> None:
    info = inspect_image(make_png_header(640, 480), "image/png")

    assert info.format == "PNG"
    assert info.width == 640
    assert info.height == 480
    assert info.pixel_count == 640 * 480


def test_load_image_decodes_valid_png() -> None:
    source = np.full((32, 48, 3), 220, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", source)
    assert success

    result = load_image(encoded.tobytes(), "image/png")

    assert result.shape == source.shape
    assert result.dtype == np.uint8


def test_inspect_jpeg_dimensions_before_decode() -> None:
    info = inspect_image(make_jpeg_frame_header(640, 480), "image/jpeg")

    assert info.format == "JPEG"
    assert info.width == 640
    assert info.height == 480


def test_load_image_decodes_valid_jpeg() -> None:
    source = np.full((32, 48, 3), 220, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", source)
    assert success

    result = load_image(encoded.tobytes(), "image/jpeg")

    assert result.shape == source.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize("orientation", range(1, 9))
def test_load_image_applies_exif_orientation(orientation: int) -> None:
    source = np.zeros((24, 40, 3), dtype=np.uint8)
    source[:12, :20] = (20, 40, 220)
    source[:12, 20:] = (20, 220, 40)
    source[12:, :20] = (220, 40, 20)
    source[12:, 20:] = (180, 180, 180)
    success, encoded = cv2.imencode(".jpg", source)
    assert success
    jpeg = add_exif_orientation(encoded.tobytes(), orientation)

    raw = cv2.imdecode(
        np.frombuffer(jpeg, dtype=np.uint8),
        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    assert raw is not None
    expected = apply_expected_orientation(raw, orientation)

    result = load_image(jpeg, "image/jpeg")

    assert result.shape == expected.shape
    assert np.array_equal(result, expected)


def apply_expected_orientation(image: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == 1:
        return image
    if orientation == 2:
        return cv2.flip(image, 1)
    if orientation == 3:
        return cv2.rotate(image, cv2.ROTATE_180)
    if orientation == 4:
        return cv2.flip(image, 0)
    if orientation == 5:
        return cv2.transpose(image)
    if orientation == 6:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 7:
        return cv2.flip(cv2.transpose(image), -1)
    return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)


def test_load_image_without_exif_orientation_is_unchanged() -> None:
    source = np.full((24, 40, 3), 100, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", source)
    assert success
    jpeg = encoded.tobytes()

    result = load_image(jpeg, "image/jpeg")
    raw = cv2.imdecode(
        np.frombuffer(jpeg, dtype=np.uint8),
        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
    )

    assert raw is not None
    assert np.array_equal(result, raw)


@pytest.mark.parametrize("orientation", (0, 9, 255))
def test_load_image_ignores_invalid_exif_orientation(orientation: int) -> None:
    source = np.full((24, 40, 3), 100, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", source)
    assert success
    jpeg = add_exif_orientation(encoded.tobytes(), orientation)

    result = load_image(jpeg, "image/jpeg")
    raw = cv2.imdecode(
        np.frombuffer(jpeg, dtype=np.uint8),
        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
    )

    assert raw is not None
    assert np.array_equal(result, raw)


@pytest.mark.parametrize(
    ("width", "height", "reason"),
    [
        (MAX_IMAGE_DIMENSION + 1, 1, "dimension"),
        (5_000, MAX_IMAGE_PIXELS // 5_000 + 1, "pixel_count"),
    ],
)
def test_inspect_png_rejects_dimensions_before_decode(
    width: int, height: int, reason: str
) -> None:
    with pytest.raises(IngestionError) as error:
        inspect_image(make_png_header(width, height), "image/png")

    assert error.value.code == "image_dimensions_exceeded"
    if reason == "dimension":
        assert "sides" in error.value.message.lower()
    else:
        assert "area" in error.value.message.lower()


def test_inspect_png_rejects_mime_mismatch() -> None:
    with pytest.raises(IngestionError) as error:
        inspect_image(make_png_header(20, 20), "image/jpeg")

    assert error.value.code == "content_type_mismatch"
    assert error.value.status_code == 415


def test_inspect_rejects_tiff_even_when_mime_is_tiff() -> None:
    with pytest.raises(IngestionError) as error:
        inspect_image(b"II*\x00" + bytes(32), "image/tiff")

    assert error.value.code == "unsupported_image_format"
    assert error.value.status_code == 415


def test_load_image_rejects_truncated_png_after_header_inspection() -> None:
    with pytest.raises(IngestionError) as error:
        load_image(make_png_header(20, 20), "image/png")

    assert error.value.code == "corrupted_image"
    assert error.value.status_code == 400


def test_inspect_rejects_empty_content() -> None:
    with pytest.raises(IngestionError) as error:
        inspect_image(b"", "image/png")

    assert error.value.code == "corrupted_image"
    assert error.value.status_code == 400
