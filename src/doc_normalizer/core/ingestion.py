"""Bounded inspection and decoding for uploaded JPEG and PNG images.

Header dimensions and format signatures are checked before OpenCV allocates a
raster. This limits decoded-image memory amplification but does not replace an
HTTP server/proxy request-body limit: multipart parsing may already have buffered
part of the request before this module is called.
"""

import zlib
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from doc_normalizer.config import (
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_PIXELS,
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_SIGNATURE = b"\xff\xd8\xff"
_MIN_IMAGE_DIMENSION = 2
_JPEG_SOF_MARKERS = {
    0xC0,
    0xC1,
    0xC2,
    0xC3,
    0xC5,
    0xC6,
    0xC7,
    0xC9,
    0xCA,
    0xCB,
    0xCD,
    0xCE,
    0xCF,
}
_SUPPORTED_MIME_TYPES = {
    "image/png": "PNG",
    "image/jpeg": "JPEG",
    "image/jpg": "JPEG",
}
_TIFF_SIGNATURES = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")


class IngestionError(Exception):
    """An input error carrying an HTTP status and stable machine-readable code."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class ImageInfo:
    """Verified image container and its declared raster dimensions."""

    format: str
    width: int
    height: int
    orientation: int = 1

    @property
    def pixel_count(self) -> int:
        return self.width * self.height


def _read_png_dimensions(contents: bytes) -> tuple[int, int]:
    # The PNG signature plus the complete 13-byte IHDR and CRC is 33 bytes.
    if len(contents) < 33:
        raise IngestionError(400, "corrupted_image", "The PNG header is truncated.")
    chunk_length = int.from_bytes(contents[8:12], "big")
    if chunk_length != 13 or contents[12:16] != b"IHDR":
        raise IngestionError(400, "corrupted_image", "The PNG IHDR chunk is invalid.")
    expected_crc = int.from_bytes(contents[29:33], "big")
    actual_crc = zlib.crc32(contents[12:29]) & 0xFFFFFFFF
    if expected_crc != actual_crc:
        raise IngestionError(
            400,
            "corrupted_image",
            "The PNG IHDR checksum is invalid.",
        )
    width = int.from_bytes(contents[16:20], "big")
    height = int.from_bytes(contents[20:24], "big")
    if width == 0 or height == 0:
        raise IngestionError(400, "corrupted_image", "PNG dimensions must be positive.")
    return width, height


def _read_jpeg_dimensions(contents: bytes) -> tuple[int, int]:
    if len(contents) < 4 or contents[:2] != b"\xff\xd8":
        raise IngestionError(400, "corrupted_image", "The JPEG header is truncated.")

    offset = 2
    while offset < len(contents):
        if contents[offset] != 0xFF:
            raise IngestionError(
                400,
                "corrupted_image",
                "The JPEG marker stream is invalid.",
            )
        while offset < len(contents) and contents[offset] == 0xFF:
            offset += 1
        if offset >= len(contents):
            break
        marker = contents[offset]
        offset += 1

        # Standalone markers have no length field.
        if marker in {0x01, 0xD8, 0xD9} or 0xD0 <= marker <= 0xD7:
            if marker == 0xD9:
                break
            continue
        if offset + 2 > len(contents):
            break
        segment_length = int.from_bytes(contents[offset : offset + 2], "big")
        if segment_length < 2 or offset + segment_length > len(contents):
            raise IngestionError(400, "corrupted_image", "A JPEG segment is truncated.")

        if marker in _JPEG_SOF_MARKERS:
            if segment_length < 8:
                raise IngestionError(
                    400,
                    "corrupted_image",
                    "The JPEG frame header is invalid.",
                )
            height = int.from_bytes(contents[offset + 3 : offset + 5], "big")
            width = int.from_bytes(contents[offset + 5 : offset + 7], "big")
            if width == 0 or height == 0:
                raise IngestionError(
                    400,
                    "corrupted_image",
                    "JPEG dimensions must be positive.",
                )
            return width, height

        # Scan data is entropy-coded; a frame header must precede it.
        if marker == 0xDA:
            break
        offset += segment_length

    raise IngestionError(400, "corrupted_image", "No JPEG frame dimensions were found.")


def _parse_exif_orientation(payload: bytes) -> int:
    """Read a single EXIF orientation value; malformed values default to 1."""
    if not payload.startswith(b"Exif\x00\x00"):
        return 1
    tiff = payload[6:]
    if len(tiff) < 8:
        return 1
    if tiff[:2] == b"II":
        byte_order: Literal["little", "big"] = "little"
    elif tiff[:2] == b"MM":
        byte_order = "big"
    else:
        return 1
    if int.from_bytes(tiff[2:4], byte_order) != 42:
        return 1
    directory_offset = int.from_bytes(tiff[4:8], byte_order)
    if directory_offset + 2 > len(tiff):
        return 1
    entry_count = int.from_bytes(
        tiff[directory_offset : directory_offset + 2], byte_order
    )
    entries_start = directory_offset + 2
    entries_end = entries_start + entry_count * 12
    if entries_end + 4 > len(tiff):
        return 1
    for index in range(entry_count):
        entry_start = entries_start + index * 12
        entry = tiff[entry_start : entry_start + 12]
        tag = int.from_bytes(entry[0:2], byte_order)
        if tag != 0x0112:
            continue
        value_type = int.from_bytes(entry[2:4], byte_order)
        value_count = int.from_bytes(entry[4:8], byte_order)
        if value_type != 3 or value_count != 1:
            return 1
        orientation = int.from_bytes(entry[8:10], byte_order)
        return orientation if 1 <= orientation <= 8 else 1
    return 1


def _read_jpeg_orientation(contents: bytes) -> int:
    """Read EXIF orientation from APP1 before SOS without parsing image data."""
    offset = 2
    while offset < len(contents):
        if contents[offset] != 0xFF:
            return 1
        while offset < len(contents) and contents[offset] == 0xFF:
            offset += 1
        if offset >= len(contents):
            return 1
        marker = contents[offset]
        offset += 1
        if marker in {0x01, 0xD8, 0xD9} or 0xD0 <= marker <= 0xD7:
            if marker in {0xD9}:
                return 1
            continue
        if offset + 2 > len(contents):
            return 1
        segment_length = int.from_bytes(contents[offset : offset + 2], "big")
        if segment_length < 2 or offset + segment_length > len(contents):
            return 1
        payload_start = offset + 2
        payload_end = offset + segment_length
        if marker == 0xE1:
            orientation = _parse_exif_orientation(contents[payload_start:payload_end])
            if contents[payload_start : payload_start + 6] == b"Exif\x00\x00":
                return orientation
        if marker == 0xDA:
            return 1
        offset += segment_length
    return 1


def _apply_exif_orientation(image: np.ndarray, orientation: int) -> np.ndarray:
    """Apply EXIF orientation using OpenCV; no optional imaging dependency."""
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
    if orientation == 8:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def inspect_image(contents: bytes, declared_content_type: str | None) -> ImageInfo:
    """Validate declared MIME, actual signature and dimensions without decoding."""
    if not contents:
        raise IngestionError(400, "corrupted_image", "The uploaded image is empty.")

    mime_type = (declared_content_type or "").split(";", maxsplit=1)[0].strip().lower()
    declared_format = _SUPPORTED_MIME_TYPES.get(mime_type)
    if declared_format is None:
        raise IngestionError(
            415,
            "unsupported_image_format",
            "Only JPEG and PNG images are supported.",
        )

    if contents.startswith(_PNG_SIGNATURE):
        actual_format = "PNG"
        width, height = _read_png_dimensions(contents)
        orientation = 1
    elif contents.startswith(_JPEG_SIGNATURE):
        actual_format = "JPEG"
        width, height = _read_jpeg_dimensions(contents)
        orientation = _read_jpeg_orientation(contents)
    elif contents.startswith(_TIFF_SIGNATURES):
        raise IngestionError(
            415,
            "unsupported_image_format",
            "TIFF images are not supported; use JPEG or PNG.",
        )
    else:
        raise IngestionError(
            400,
            "corrupted_image",
            "The uploaded data is not a valid JPEG or PNG image.",
        )

    if declared_format != actual_format:
        raise IngestionError(
            415,
            "content_type_mismatch",
            "The declared content type does not match the image format.",
        )

    if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
        raise IngestionError(
            413,
            "image_dimensions_exceeded",
            f"Image sides must not exceed {MAX_IMAGE_DIMENSION} pixels.",
        )
    if width * height > MAX_IMAGE_PIXELS:
        raise IngestionError(
            413,
            "image_dimensions_exceeded",
            f"Image area must not exceed {MAX_IMAGE_PIXELS} pixels.",
        )

    if min(width, height) < _MIN_IMAGE_DIMENSION:
        raise IngestionError(
            400,
            "image_dimensions_too_small",
            f"Image sides must be at least {_MIN_IMAGE_DIMENSION} pixels.",
        )
    return ImageInfo(
        format=actual_format,
        width=width,
        height=height,
        orientation=orientation,
    )


def load_image(contents: bytes, declared_content_type: str | None) -> np.ndarray:
    """Inspect image metadata before decoding with OpenCV."""
    info = inspect_image(contents, declared_content_type)
    encoded = np.frombuffer(contents, dtype=np.uint8)
    image = cv2.imdecode(
        encoded,
        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    if image is None:
        raise IngestionError(
            400,
            "corrupted_image",
            "The JPEG or PNG image data is incomplete or corrupted.",
        )
    if info.format == "JPEG":
        image = _apply_exif_orientation(image, info.orientation)
    return image
