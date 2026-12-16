import base64
import io
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import doc_normalizer.api.main as api_main
from doc_normalizer.api.main import app
from doc_normalizer.api.schemas import NormalizationResponse
from doc_normalizer.config import MAX_NORMALIZE_REQUEST_BODY_BYTES
from doc_normalizer.core.deskew import OutputImageLimitError

client = TestClient(app)


def make_png_header(width: int, height: int) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    crc = zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", len(ihdr))
        + b"IHDR"
        + ihdr
        + struct.pack(">I", crc)
    )


def test_health_check() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_normalize_endpoint_success() -> None:
    image = np.full((200, 200, 3), 255, dtype=np.uint8)
    image[50:150, 50:150] = 0

    success, encoded_image = cv2.imencode(".png", image)
    assert success

    response = client.post(
        "/v1/normalize",
        files={
            "file": (
                "test.png",
                encoded_image.tobytes(),
                "image/png",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()
    result = NormalizationResponse.model_validate(data)

    assert result.detected_skew_degrees == 0.0
    assert result.processing_time_ms > 0

    decoded_bytes = base64.b64decode(
        result.image_base64,
        validate=True,
    )

    output = cv2.imdecode(
        np.frombuffer(decoded_bytes, dtype=np.uint8),
        cv2.IMREAD_GRAYSCALE,
    )

    assert output is not None
    assert output.ndim == 2
    assert output.dtype == np.uint8
    assert output.ndim == 2
    assert output.dtype == np.uint8
    assert output.shape == (200, 200)


def test_health_remains_responsive_while_normalization_runs_in_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker_started = threading.Event()
    release_worker = threading.Event()

    def blocked_normalization(
        _contents: bytes,
        _content_type: str | None,
        _start_time: float,
    ) -> NormalizationResponse:
        worker_started.set()
        if not release_worker.wait(timeout=2):
            raise TimeoutError("Test worker was not released.")
        return NormalizationResponse(
            detected_skew_degrees=0.0,
            processing_time_ms=1.0,
            image_base64="",
        )

    monkeypatch.setattr(api_main, "_normalize_uploaded_image", blocked_normalization)

    with TestClient(app) as concurrent_client:
        safety_timer = threading.Timer(1.0, release_worker.set)
        safety_timer.daemon = True
        safety_timer.start()
        with ThreadPoolExecutor(max_workers=1) as pool:
            normalization_future = pool.submit(
                concurrent_client.post,
                "/v1/normalize",
                files={"file": ("test.png", b"image-bytes", "image/png")},
            )
            try:
                assert worker_started.wait(timeout=1.0)
                start = time.perf_counter()
                health_response = concurrent_client.get("/health")
                health_elapsed = time.perf_counter() - start
            finally:
                release_worker.set()
                safety_timer.cancel()
            normalization_response = normalization_future.result(timeout=3.0)

    assert health_response.status_code == 200
    assert health_elapsed < 0.5
    assert normalization_response.status_code == 200


def test_normalize_endpoint_rejects_invalid_image() -> None:
    response = client.post(
        "/v1/normalize",
        files={"file": ("invalid.png", b"not an image", "image/png")},
    )

    assert response.status_code == 400


def test_normalize_invalid_file_type():
    file_bytes = io.BytesIO(b"ceci est un fichier texte")
    response = client.post(
        "/v1/normalize",
        files={"file": ("test.txt", file_bytes, "text/plain")},
    )

    assert response.status_code == 415
    assert response.json()["detail"]["code"] == "unsupported_image_format"


def test_normalize_file_too_large():
    large_data = b"0" * (10 * 1024 * 1024 + 1)
    file_bytes = io.BytesIO(large_data)
    response = client.post(
        "/v1/normalize",
        files={"file": ("large_image.png", file_bytes, "image/png")},
    )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "file_too_large"


def test_normalize_rejects_request_body_over_global_limit() -> None:
    large_data = b"0" * (MAX_NORMALIZE_REQUEST_BODY_BYTES + 1)

    response = client.post(
        "/v1/normalize",
        files={"file": ("large.png", large_data, "image/png")},
    )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "request_too_large"


def test_normalize_rejects_corrupted_image():
    file_bytes = io.BytesIO(b"this is not a valid image")

    response = client.post(
        "/v1/normalize",
        files={"file": ("corrupted.png", file_bytes, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "corrupted_image"


def test_normalize_rejects_mismatched_content_type() -> None:
    image = np.full((20, 20, 3), 255, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success

    response = client.post(
        "/v1/normalize",
        files={"file": ("image.png", encoded.tobytes(), "image/jpeg")},
    )

    assert response.status_code == 415
    assert response.json()["detail"]["code"] == "content_type_mismatch"


def test_normalize_rejects_tiff_content() -> None:
    response = client.post(
        "/v1/normalize",
        files={"file": ("image.tiff", b"II*\x00" + bytes(32), "image/tiff")},
    )

    assert response.status_code == 415
    assert response.json()["detail"]["code"] == "unsupported_image_format"


def test_normalize_rejects_oversized_dimensions_before_decode() -> None:
    response = client.post(
        "/v1/normalize",
        files={
            "file": (
                "large.png",
                make_png_header(8001, 1),
                "image/png",
            )
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "image_dimensions_exceeded"


def test_normalize_rejects_too_many_pixels_before_decode() -> None:
    response = client.post(
        "/v1/normalize",
        files={"file": ("large.png", make_png_header(5000, 5000), "image/png")},
    )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "image_dimensions_exceeded"


def test_normalize_returns_413_when_expanded_output_exceeds_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = np.full((200, 200, 3), 255, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success

    def reject_output(_image: np.ndarray) -> tuple[np.ndarray, float]:
        raise OutputImageLimitError("configured output raster limit exceeded")

    monkeypatch.setattr(api_main, "deskew_image", reject_output)
    response = client.post(
        "/v1/normalize",
        files={"file": ("test.png", encoded.tobytes(), "image/png")},
    )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "output_dimensions_exceeded"


def test_normalize_rejects_missing_file() -> None:
    response = client.post("/v1/normalize", data={})

    assert response.status_code == 422


def test_normalize_rejects_multiple_files() -> None:
    image = np.full((200, 200, 3), 255, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success

    files = [
        ("file", ("first.png", encoded.tobytes(), "image/png")),
        ("file", ("second.png", encoded.tobytes(), "image/png")),
    ]

    response = client.post("/v1/normalize", files=files)

    assert response.status_code == 400


def test_normalize_rejects_extra_form_fields() -> None:
    image = np.full((200, 200, 3), 255, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success

    response = client.post(
        "/v1/normalize",
        files={
            "file": ("test.png", encoded.tobytes(), "image/png"),
        },
        data={"unexpected": "value"},
    )

    assert response.status_code == 400

    def test_normalize_handles_unexpected_pipeline_error(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def raise_unexpected_error(*args: object, **kwargs: object) -> None:
            raise RuntimeError("Internal processing failure")

        monkeypatch.setattr(
            "doc_normalizer.api.main._normalize_uploaded_image",
            raise_unexpected_error,
        )

        image = np.full((200, 200, 3), 255, dtype=np.uint8)
        success, encoded = cv2.imencode(".png", image)
        assert success

        response = client.post(
            "/v1/normalize",
            files={
                "file": ("test.png", encoded.tobytes(), "image/png"),
            },
        )

        assert response.status_code == 500
        assert "Internal processing failure" not in response.text


@pytest.mark.parametrize(("height", "width"), [(1, 1), (1, 100), (100, 1)])
@pytest.mark.parametrize(
    ("extension", "media_type"),
    [(".png", "image/png"), (".jpg", "image/jpeg")],
)
def test_normalize_rejects_images_too_small_to_process(
    height: int,
    width: int,
    extension: str,
    media_type: str,
) -> None:
    success, buffer = cv2.imencode(
        extension, np.full((height, width, 3), 255, dtype=np.uint8)
    )
    assert success

    response = TestClient(app).post(
        "/v1/normalize",
        files={"file": ("tiny" + extension, buffer.tobytes(), media_type)},
    )

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "image_dimensions_too_small"
