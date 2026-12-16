import base64
import logging
import time

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from doc_normalizer.api.middleware import (
    RequestBodyLimitMiddleware,
    max_concurrent_requests_from_environment,
)
from doc_normalizer.api.schemas import NormalizationResponse
from doc_normalizer.config import (
    MAX_FILE_SIZE_BYTES,
)
from doc_normalizer.core.deskew import (
    OutputImageLimitError,
    deskew_image,
    rotate_expanded,
)
from doc_normalizer.core.illumination import remove_shadows
from doc_normalizer.core.ingestion import (
    IngestionError,
    load_image,
)
from doc_normalizer.core.orientation import estimate_coarse_skew

app = FastAPI(
    title="Doc Image Normalizer API",
    version="0.1.0",
    description=("Document preprocessing and normalization microservice for OCR."),
)
app.add_middleware(
    RequestBodyLimitMiddleware,
    max_concurrent_requests=max_concurrent_requests_from_environment(),
)

logger = logging.getLogger(__name__)

_MAX_RESPONSE_LONG_SIDE = 3000
_RESPONSE_JPEG_QUALITY = 90


@app.exception_handler(Exception)
async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    logger.exception(
        "Unexpected error while processing request %s %s",
        request.method,
        request.url.path,
    )

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": {
                "code": "internal_server_error",
                "message": "An unexpected internal error occurred.",
            }
        },
    )


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check() -> dict[str, str]:
    """Return the service health status."""
    return {"status": "ok"}


class _ImageEncodingError(Exception):
    """Raised when OpenCV cannot encode the normalized raster."""


def _limit_long_side(image: np.ndarray) -> np.ndarray:
    """Downscale oversized results to keep responses small."""
    scale = _MAX_RESPONSE_LONG_SIDE / max(image.shape[:2])
    if scale >= 1.0:
        return image
    return np.asarray(
        cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    )


def _normalize_uploaded_image(
    contents: bytes,
    content_type: str | None,
    start_time: float,
) -> NormalizationResponse:
    """Run synchronous image decoding and normalization off the ASGI loop."""
    image = load_image(contents, content_type)
    coarse_skew = estimate_coarse_skew(image)
    if coarse_skew:
        image = rotate_expanded(image, coarse_skew)
    corrected_image, fine_skew = deskew_image(image)
    angle = coarse_skew + fine_skew
    final_image = _limit_long_side(remove_shadows(corrected_image))

    success, buffer = cv2.imencode(
        ".jpg", final_image, [cv2.IMWRITE_JPEG_QUALITY, _RESPONSE_JPEG_QUALITY]
    )
    if not success:
        raise _ImageEncodingError("Failed to encode the normalized image.")

    image_base64 = base64.b64encode(buffer.tobytes()).decode("utf-8")
    elapsed_time_ms = (time.perf_counter() - start_time) * 1000.0
    return NormalizationResponse(
        detected_skew_degrees=round(float(angle), 2),
        processing_time_ms=round(elapsed_time_ms, 2),
        image_base64=image_base64,
    )


@app.post(
    "/v1/normalize",
    response_model=NormalizationResponse,
    status_code=status.HTTP_200_OK,
)
async def normalize_document(request: Request) -> NormalizationResponse:
    """Normalize an uploaded document image and return its metadata."""
    start_time = time.perf_counter()

    async with request.form(max_files=1, max_fields=0) as form:
        file = form.get("file")

        if not isinstance(file, UploadFile):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "code": "invalid_upload",
                    "message": (
                        "Exactly one image file must be provided in the 'file' field."
                    ),
                },
            )

        contents = await file.read(MAX_FILE_SIZE_BYTES + 1)

        if len(contents) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail={
                    "code": "file_too_large",
                    "message": (
                        f"The uploaded file exceeds "
                        f"{MAX_FILE_SIZE_BYTES / (1024 * 1024):g} MiB."
                    ),
                },
            )

        try:
            return await run_in_threadpool(
                _normalize_uploaded_image,
                contents,
                file.content_type,
                start_time,
            )
        except IngestionError as error:
            raise HTTPException(
                status_code=error.status_code,
                detail={"code": error.code, "message": error.message},
            ) from error
        except OutputImageLimitError as error:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail={
                    "code": "output_dimensions_exceeded",
                    "message": str(error),
                },
            ) from error
        except _ImageEncodingError as error:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(error),
            ) from error
