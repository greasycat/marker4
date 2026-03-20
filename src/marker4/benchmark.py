"""Synthetic benchmarking over degraded marker renders."""

from __future__ import annotations

from statistics import median

from marker4.constants import ROBUST_CODEWORDS
from marker4.decoding import decode_image
from marker4.encoding import encode_value
from marker4.render import matrix_to_image
from marker4.types import BenchmarkReport

import cv2
import numpy as np


def _marker_image(value: int, *, robust: bool) -> np.ndarray:
    image = matrix_to_image(encode_value(value, robust=robust), cell_px=24, quiet_zone_cells=2)
    return np.asarray(image, dtype=np.uint8)


def _random_degrade(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    degraded = image.copy()
    sigma = float(rng.uniform(0.0, 1.8))
    if sigma > 0:
        degraded = cv2.GaussianBlur(degraded, (0, 0), sigma)

    min_width = max(24, image.shape[1] // 4)
    width = int(rng.integers(min_width, image.shape[1] + 1))
    small_height = max(24, int(round(image.shape[0] * (width / image.shape[1]))))
    degraded = cv2.resize(degraded, (width, small_height), interpolation=cv2.INTER_AREA)
    degraded = cv2.resize(degraded, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)

    noise_sigma = float(rng.uniform(0.0, 14.0))
    if noise_sigma > 0:
        noise = rng.normal(0.0, noise_sigma, size=degraded.shape)
        degraded = np.clip(degraded.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if rng.random() < 0.5:
        success, encoded = cv2.imencode(".jpg", degraded, [int(cv2.IMWRITE_JPEG_QUALITY), int(rng.integers(25, 80))])
        if success:
            roundtrip = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
            if roundtrip is not None:
                degraded = roundtrip

    if rng.random() < 0.5:
        height, width = degraded.shape
        source = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
        delta_x = width * float(rng.uniform(0.0, 0.08))
        delta_y = height * float(rng.uniform(0.0, 0.08))
        destination = np.array(
            [
                [delta_x, delta_y],
                [width - 1 - delta_x, delta_y * 0.5],
                [width - 1 - delta_x * 0.5, height - 1 - delta_y],
                [delta_x * 0.5, height - 1 - delta_y * 0.25],
            ],
            dtype=np.float32,
        )
        transform = cv2.getPerspectiveTransform(source, destination)
        degraded = cv2.warpPerspective(degraded, transform, (width, height), borderValue=255)

    return degraded


def _negative_image(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    image = rng.integers(0, 256, size=shape, dtype=np.uint8)
    for _ in range(8):
        x1 = int(rng.integers(0, shape[1] - 10))
        y1 = int(rng.integers(0, shape[0] - 10))
        x2 = int(rng.integers(x1 + 5, min(shape[1], x1 + 60)))
        y2 = int(rng.integers(y1 + 5, min(shape[0], y1 + 60)))
        color = int(rng.integers(0, 256))
        cv2.rectangle(image, (x1, y1), (x2, y2), color=color, thickness=-1)
    return image


def run_benchmark(*, robust: bool = False, trials_per_value: int = 100, seed: int = 0) -> BenchmarkReport:
    if trials_per_value <= 0:
        raise ValueError("trials_per_value must be positive")

    rng = np.random.default_rng(seed)
    values = list(ROBUST_CODEWORDS if robust else range(16))
    successes: dict[int, int] = {value: 0 for value in values}
    confidence_samples: list[float] = []

    for value in values:
        base_image = _marker_image(value, robust=robust)
        for _ in range(trials_per_value):
            decoded = decode_image(_random_degrade(base_image, rng), robust=robust)
            confidence_samples.append(decoded.confidence)
            if decoded.valid and decoded.value == value:
                successes[value] += 1

    negative_trials = max(10, len(values) * trials_per_value // 4)
    false_positives = 0
    template_shape = _marker_image(values[0], robust=robust).shape
    for _ in range(negative_trials):
        decoded = decode_image(_negative_image(template_shape, rng), robust=robust)
        if decoded.valid:
            false_positives += 1

    total_trials = len(values) * trials_per_value
    success_rate = sum(successes.values()) / total_trials
    return BenchmarkReport(
        robust=robust,
        trials_per_value=trials_per_value,
        total_trials=total_trials,
        success_rate=success_rate,
        median_confidence=float(median(confidence_samples)) if confidence_samples else 0.0,
        false_positive_rate=false_positives / negative_trials,
        per_value_success={value: successes[value] / trials_per_value for value in values},
    )
