# Doc Image Normalizer

A Python microservice for preprocessing scanned document images before Optical Character Recognition (OCR).

It exposes a REST API that corrects document rotation and uneven illumination, and produces a grayscale JPEG image.

![A tilted photo of a page before and after normalization](docs/before_after.jpg)

The goal is not the picture itself but what an OCR engine can read from it. Tesseract on these two images:

| Before | After (first lines, unedited) |
|---|---|
| *No words detected.* | `controle module projet total agent video`<br>`\| rapport quantite video token montant service`<br>`serveur service module regle code commande`<br>`agent methode regle total token date`<br>`adresse garantie image client controle adresse`<br>`q i commande rapport facture token etape juge` |

This is a successful synthetic example: all of the page's words are found on the output, with some stray characters. The service does not run OCR itself, and the page is straightened but not cropped. See [OCR Evaluation](#ocr-evaluation) for all cases, including failures.

## Try It

### On one photo

With Python 3.14 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/jihed01/doc-image-normalizer.git
cd doc-image-normalizer
uv sync --extra dev
uv run python scripts/try_photo.py path/to/photo.jpg
```

The result is saved in `samples/results/`. If Tesseract is installed, the text read before and after normalization is saved there too. JPEG and PNG only.

### Through the API

With the service running (see [Installation](#installation)), send a photo and decode the Base64 response into an image (on Windows PowerShell, type `curl.exe` instead of `curl`):

```bash
curl -o response.json -F "file=@photo.jpg;type=image/jpeg" http://127.0.0.1:8000/v1/normalize
python -c "import base64, json; open('normalized.jpg', 'wb').write(base64.b64decode(json.load(open('response.json'))['image_base64']))"
```

## Features

- **Document deskewing:** estimates skew from coherent near-horizontal Hough segments and uses an expanded white canvas bounded to 12,000 pixels per side and 40 megapixels.
- **Large-rotation correction:** estimates skew between 15 and 85 degrees from the alignment of character-sized components. It cannot detect upside-down pages, and leaves near-90-degree pages unchanged.
- **Shadow correction:** divides the page by its estimated background and keeps grayscale detail.
- **REST API:** accepts image uploads and returns processing metadata and the normalized image encoded in Base64.
- **Input validation and admission control:** accepts JPEG and PNG only, verifies the actual image signature against the declared MIME type, limits each file to 10 MiB and the complete multipart request to 11 MiB, rejects images with a side under 2 pixels, over 8,000 pixels per side or over 20 megapixels before raster decoding, and defaults to one active normalization per process before multipart parsing.
- **Containerized runtime:** uses a multi-stage Docker build and runs the service as a non-root user.
- **Automated quality checks:** runs linting, formatting validation, strict type checking, tests, coverage collection, and a Docker build check in GitHub Actions.

## Technology Stack

- Python 3.14
- FastAPI and Uvicorn
- OpenCV and NumPy
- Pydantic
- pytest and pytest-cov
- Ruff and Mypy
- uv
- Docker
- GitHub Actions

## Processing Pipeline

The normalization endpoint applies the following steps:

1. Reject a declared request body over 11 MiB with HTTP 413; otherwise acquire a normalization slot before multipart parsing, or return HTTP 503 with `Retry-After` when all slots are occupied.
2. Count streamed request bytes against the 11 MiB cap, then enforce the 10 MiB file limit and validate the declared MIME type.
3. Inspect the JPEG/PNG signature and dimensions; reject format mismatches and dimensions over the configured limits.
4. Decode the validated image without implicit orientation changes.
5. Apply valid JPEG EXIF orientation (values 1–8); missing or invalid orientation metadata leaves the decoded raster unchanged.
6. Correct large rotations (15 to 85 degrees), then fine skew (up to 15 degrees).
7. Check the expanded deskew raster against the 12,000-pixel side and 40-megapixel output limits before allocation.
8. Correct shadows and uneven illumination.
9. Limit the long side to 3,000 px, encode as JPEG (quality 90) and return it as Base64.

CPU-bound decode and normalization run in a worker thread so they do not synchronously block the ASGI event loop. `DOC_NORMALIZER_MAX_CONCURRENT_REQUESTS` configures the admission limit per process and defaults to `1`; values must be positive integers. A saturated process rejects new normalization requests with HTTP 503 and `Retry-After: 1`. With multiple server workers, this limit applies independently to each worker, not globally.

The request-body, file, input-image, output-image, and concurrency limits are initial operational safeguards, not benchmark-derived production capacity guarantees. The request-body middleware counts streamed chunks without buffering the full request; an upstream proxy/server body limit remains recommended as defense in depth. Measurements on the included samples and sandbox are exploratory only and do not establish production capacity.

The deskew estimator analyzes a copy downscaled to 1,600 pixels on the long side and searches for skew angles within +/-15 degrees. It rotates only when multiple distinct horizontal tracks have sufficiently long, mutually consistent supporting segments; this deterministic reliability rule is a heuristic, not a probability. Rotation uses an expanded white canvas to avoid clipping the input at the original image bounds. No representative production latency benchmark or real-world accuracy evaluation has been established.

The preprocessing pipeline is designed to prepare document images for downstream OCR. OCR itself is not performed by this service. OCR impact has only been measured on synthetic photos (see below).

## OCR Evaluation

[`scripts/benchmark/evaluate_ocr.py`](scripts/benchmark/evaluate_ocr.py) renders 36 synthetic photos (rotations from -60 to 75 degrees, with and without perspective, uneven lighting, striped tablecloth and keyboard backgrounds) and compares Tesseract word recall on the raw photo and on the API output.

| Background | Perspective | Raw photo | Normalized | Cases at 80% or more |
|---|---|---|---|---|
| Keyboard | none | 29.8% | 100.0% | 9/9 |
| Keyboard | 0.08 | 29.7% | 88.9% | 8/9 |
| Striped tablecloth | none | 30.0% | 77.8% | 7/9 |
| Striped tablecloth | 0.08 | 28.5% | 47.6% | 4/9 |
| **All 36 cases** | | **29.5%** | **78.6%** | **28/36** |

Known failure causes, visible in these results:

- The service does not detect or crop the page. A strongly patterned background can stop the OCR engine from reading a page that was correctly straightened.
- A strongly patterned background combined with perspective can prevent the rotation from being detected.

These figures measure synthetic pages with large, sharp text. They do not estimate real-world accuracy.

```bash
uv run python scripts/benchmark/evaluate_ocr.py
```

It requires Tesseract with the French language data.

## Requirements

For local development:

- Python 3.14
- [uv](https://docs.astral.sh/uv/)
- Docker, if you want to run the containerized version

## Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/jihed01/doc-image-normalizer.git
cd doc-image-normalizer
uv sync --extra dev
uv run uvicorn doc_normalizer.api.main:app
```

The interactive API documentation is then available at `http://127.0.0.1:8000/docs`.

With Docker:

```bash
docker build -t doc-image-normalizer .
docker run --rm -p 8000:8000 doc-image-normalizer
```

## Quality Checks

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy --strict src/
```

## License

This project is currently a portfolio project and does not yet define a public license.
