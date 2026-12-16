"""Measure OCR word recall before and after normalization on synthetic photos.

Each case renders a page of random French words, places it on a generated
tablecloth or keyboard background with a rotation, optional perspective and
uneven lighting, then compares Tesseract output on the raw photo and on the API
response. No personal or external images are used.

This is a regression measure, not an estimate of real-world accuracy: the text
is large and sharp, and there is no blur, page curvature or upside-down input.

Usage: uv run python scripts/benchmark/evaluate_ocr.py
Requires the Tesseract executable with the "fra" language data.
"""

import argparse
import base64
import collections
import re
import shutil
import statistics
import subprocess

import cv2
import numpy as np
from fastapi.testclient import TestClient

from doc_normalizer.api.main import app

PHOTO_WIDTH, PHOTO_HEIGHT = 2200, 3000
PAGE_AREA_TOP = 750
ANGLES = (-60, -30, -12, -4, 0, 7, 13, 25, 75)
PERSPECTIVES = (0.0, 0.08)
BACKGROUNDS = ("tablecloth", "keyboard")
VOCABULARY = (
    "facture montant total client date paiement service contrat livraison "
    "adresse commande produit quantite remise garantie dossier rapport projet "
    "analyse controle agent code image video token modele serveur resultat "
    "methode etape objectif module lecon juge regle"
).split()


def make_page(rng: np.random.Generator) -> tuple[np.ndarray, str]:
    page = np.full((1754, 1240, 3), 244, np.uint8)
    words: list[str] = []
    for row in range(28):
        line = [str(word) for word in rng.choice(VOCABULARY, 6)]
        words += line
        origin = (70 + int(rng.integers(0, 40)), 110 + row * 57)
        cv2.putText(
            page,
            " ".join(line),
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (40, 40, 40),
            2,
            cv2.LINE_AA,
        )
    return page, " ".join(words)


def make_background(kind: str, rng: np.random.Generator) -> np.ndarray:
    frame = np.full((PHOTO_HEIGHT, PHOTO_WIDTH, 3), (120, 140, 165), np.uint8)
    for x in range(0, PHOTO_WIDTH, 160):
        cv2.rectangle(frame, (x, 0), (x + 50, PHOTO_HEIGHT), (90, 110, 140), -1)
    for y in range(0, PHOTO_HEIGHT, 160):
        cv2.rectangle(frame, (0, y), (PHOTO_WIDTH, y + 20), (150, 165, 185), -1)
    if kind == "keyboard":
        frame[:800] = (35, 35, 38)
        for top in range(30, 700, 150):
            for left in range(30, PHOTO_WIDTH - 150, 160):
                corner = (left + 135, top + 125)
                cv2.rectangle(frame, (left, top), corner, (62, 62, 66), -1)
                cv2.rectangle(frame, (left, top), corner, (110, 110, 115), 3)
                cv2.putText(
                    frame,
                    str(rng.choice(list("AZERTYUIOPQSDFGHJKLM"))),
                    (left + 45, top + 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.8,
                    (210, 210, 210),
                    3,
                    cv2.LINE_AA,
                )
    return frame


def make_photo(
    seed: int, angle: float, perspective: float, background: str
) -> tuple[np.ndarray, str]:
    rng = np.random.default_rng(seed)
    page, text = make_page(rng)
    frame = make_background(background, rng)
    height, width = page.shape[:2]
    source = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    corners = source.copy()
    corners[0, 0] += perspective * width
    corners[1, 0] -= perspective * width
    radians = np.radians(-angle)
    rotation = np.array(
        [
            [np.cos(radians), -np.sin(radians)],
            [np.sin(radians), np.cos(radians)],
        ]
    )
    points = (corners - [width / 2, height / 2]) @ rotation.T
    area_height = PHOTO_HEIGHT - PAGE_AREA_TOP
    fit = min(
        1.0,
        PHOTO_WIDTH * 0.92 / np.ptp(points[:, 0]),
        area_height / np.ptp(points[:, 1]),
    )
    center = [PHOTO_WIDTH / 2, PAGE_AREA_TOP + area_height / 2]
    target = np.float32(points * fit + center)
    matrix = cv2.getPerspectiveTransform(source, target)
    size = (PHOTO_WIDTH, PHOTO_HEIGHT)
    warped = cv2.warpPerspective(page, matrix, size)
    mask = cv2.warpPerspective(np.full((height, width), 255, np.uint8), matrix, size)
    frame[mask > 0] = warped[mask > 0]
    shade = np.linspace(0.95, 0.5, PHOTO_WIDTH)[None, :, None]
    noisy = frame * shade + rng.normal(0, 3, frame.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8), text


def count_words(text: str) -> collections.Counter[str]:
    return collections.Counter(re.findall(r"[a-z]{3,}", text.lower()))


def word_recall(reference: str, image: np.ndarray, tesseract: str) -> float:
    encoded = cv2.imencode(".png", image)[1].tobytes()
    completed = subprocess.run(
        [tesseract, "stdin", "stdout", "-l", "fra", "--psm", "3"],
        input=encoded,
        capture_output=True,
        check=True,
    )
    expected = count_words(reference)
    found = count_words(completed.stdout.decode("utf-8", "replace"))
    return 100.0 * sum((expected & found).values()) / sum(expected.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tesseract", default=shutil.which("tesseract"))
    tesseract = parser.parse_args().tesseract
    if not tesseract:
        parser.error("Tesseract not found; pass --tesseract PATH.")

    client = TestClient(app)
    seed = 0
    results: dict[tuple[str, float], list[tuple[float, float, float]]] = {}
    print("angle  persp  background    detected  raw OCR  normalized OCR")
    for background in BACKGROUNDS:
        for perspective in PERSPECTIVES:
            for angle in ANGLES:
                seed += 1
                photo, text = make_photo(seed, angle, perspective, background)
                upload = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
                response = client.post(
                    "/v1/normalize",
                    files={"file": ("p.jpg", upload[1].tobytes(), "image/jpeg")},
                )
                response.raise_for_status()
                body = response.json()
                output = cv2.imdecode(
                    np.frombuffer(base64.b64decode(body["image_base64"]), np.uint8),
                    cv2.IMREAD_GRAYSCALE,
                )
                raw = word_recall(text, photo, tesseract)
                normalized = word_recall(text, output, tesseract)
                results.setdefault((background, perspective), []).append(
                    (raw, normalized, body["processing_time_ms"])
                )
                print(
                    f"{angle:5d}  {perspective:5.2f}  {background:12s}"
                    f"  {body['detected_skew_degrees']:8.1f}  {raw:6.1f}%"
                    f"  {normalized:13.1f}%",
                    flush=True,
                )

    print("\nbackground    persp  raw mean  normalized mean  normalized >= 80%")
    for (background, perspective), rows in results.items():
        raw_mean = statistics.mean(row[0] for row in rows)
        normalized_mean = statistics.mean(row[1] for row in rows)
        passed = sum(row[1] >= 80 for row in rows)
        print(
            f"{background:12s}  {perspective:5.2f}  {raw_mean:7.1f}%"
            f"  {normalized_mean:14.1f}%  {passed:>12d}/{len(rows)}"
        )

    every = [row for rows in results.values() for row in rows]
    times = sorted(row[2] for row in every)
    print(
        f"\n{len(every)} cases: raw {statistics.mean(r[0] for r in every):.1f}%, "
        f"normalized {statistics.mean(r[1] for r in every):.1f}%, "
        f">= 80%: {sum(r[1] >= 80 for r in every)}/{len(every)}; "
        f"server time median {statistics.median(times):.0f} ms, max {times[-1]:.0f} ms"
    )


if __name__ == "__main__":
    main()
