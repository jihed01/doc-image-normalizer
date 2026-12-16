"""Run the normalization pipeline on one photo and save the result and OCR text.

Usage: python scripts/try_photo.py path/to/photo.jpg
"""

import base64
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doc_normalizer.api.main import _normalize_uploaded_image  # noqa: E402
from doc_normalizer.core.ingestion import IngestionError  # noqa: E402

TESSERACT = shutil.which("tesseract") or r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def read_text(image_path: Path) -> str:
    result = subprocess.run(
        [TESSERACT, str(image_path), "stdout", "-l", "fra+eng"],
        capture_output=True,
    )
    return result.stdout.decode("utf-8", "replace")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python scripts/try_photo.py path/to/photo.jpg")
    source = Path(sys.argv[1])
    content_type = "image/png" if source.suffix.lower() == ".png" else "image/jpeg"

    try:
        response = _normalize_uploaded_image(
            source.read_bytes(), content_type, time.perf_counter()
        )
    except IngestionError as error:
        sys.exit(f"Image refused: {error.message}")

    output_dir = ROOT / "samples" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{source.stem}_normalized.jpg"
    output.write_bytes(base64.b64decode(response.image_base64))

    print(f"Skew detected : {response.detected_skew_degrees} degrees")
    print(f"Time          : {response.processing_time_ms:.0f} ms")
    print(f"Result image  : {output}")

    if not Path(TESSERACT).exists():
        print("Tesseract not found: OCR skipped.")
        return
    for label, path in (("original", source), ("normalized", output)):
        text = read_text(path)
        text_file = output_dir / f"{source.stem}_{label}.txt"
        text_file.write_text(text, encoding="utf-8")
        print(f"OCR {label:10s}: {len(text.split()):4d} words -> {text_file}")


if __name__ == "__main__":
    main()
