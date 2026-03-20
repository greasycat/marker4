"""Degradation helpers used by the simulate CLI command."""

from __future__ import annotations

from pathlib import Path

from marker4.decoding import decode_image
from marker4.types import SimulationCaseResult, SimulationReport

import cv2
import numpy as np


def _load_image(image: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(image, (str, Path)):
        loaded = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if loaded is None:
            raise FileNotFoundError(f"unable to read image: {image}")
        return loaded
    return np.asarray(image).astype(np.uint8)


def _jpeg_roundtrip(image: np.ndarray, quality: int) -> np.ndarray:
    success, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not success:
        raise RuntimeError("jpeg encoding failed")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        raise RuntimeError("jpeg decoding failed")
    return decoded


def _resize_roundtrip(image: np.ndarray, width: int) -> np.ndarray:
    width = max(12, min(width, image.shape[1]))
    height = max(12, int(round(image.shape[0] * (width / image.shape[1]))))
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)


def _add_noise(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, sigma, size=image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _lighting_gradient(image: np.ndarray) -> np.ndarray:
    gradient = np.tile(np.linspace(0.75, 1.25, image.shape[1], dtype=np.float32), (image.shape[0], 1))
    return np.clip(image.astype(np.float32) * gradient, 0, 255).astype(np.uint8)


def _perspective_warp(image: np.ndarray, strength: float) -> np.ndarray:
    height, width = image.shape[:2]
    source = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    inset_x = width * strength
    inset_y = height * strength
    destination = np.array(
        [
            [0 + inset_x, 0 + inset_y],
            [width - 1 - inset_x, 0 + inset_y * 0.5],
            [width - 1 - inset_x * 0.5, height - 1 - inset_y],
            [0 + inset_x * 0.5, height - 1 - inset_y * 0.25],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(image, transform, (width, height), borderValue=255)


def _degradation_cases(image: np.ndarray, rng: np.random.Generator) -> list[tuple[str, np.ndarray]]:
    return [
        ("original", image.copy()),
        ("blur_light", cv2.GaussianBlur(image, (0, 0), 0.8)),
        ("blur_heavy", cv2.GaussianBlur(image, (0, 0), 1.8)),
        ("downsample_5ppc", _resize_roundtrip(image, width=45)),
        ("downsample_3ppc", _resize_roundtrip(image, width=27)),
        ("jpeg_q50", _jpeg_roundtrip(image, 50)),
        ("jpeg_q20", _jpeg_roundtrip(image, 20)),
        ("noise_sigma10", _add_noise(image, 10.0, rng)),
        ("perspective_mild", _perspective_warp(image, 0.08)),
        ("lighting_gradient", _lighting_gradient(image)),
        (
            "combined_harsh",
            _jpeg_roundtrip(
                _add_noise(
                    _resize_roundtrip(cv2.GaussianBlur(image, (0, 0), 1.3), width=32),
                    12.0,
                    rng,
                ),
                35,
            ),
        ),
    ]


def simulate_image(
    image: str | Path | np.ndarray,
    *,
    robust: bool = False,
    seed: int = 0,
    output_dir: str | Path | None = None,
) -> SimulationReport:
    source = _load_image(image)
    rng = np.random.default_rng(seed)
    output_root = Path(output_dir) if output_dir is not None else None
    if output_root is not None:
        output_root.mkdir(parents=True, exist_ok=True)

    case_results: list[SimulationCaseResult] = []
    for name, degraded in _degradation_cases(source, rng):
        output_path: Path | None = None
        if output_root is not None:
            output_path = output_root / f"{name}.png"
            cv2.imwrite(str(output_path), degraded)
        decoded = decode_image(degraded, robust=robust)
        case_results.append(
            SimulationCaseResult(
                name=name,
                valid=decoded.valid,
                value=decoded.value,
                confidence=decoded.confidence,
                rejection_reason=decoded.rejection_reason,
                output_path=output_path,
            )
        )

    input_path = Path(str(image)) if isinstance(image, (str, Path)) else Path("<array>")
    successful_cases = sum(int(case.valid) for case in case_results)
    return SimulationReport(
        input_path=input_path,
        robust=robust,
        cases=case_results,
        successful_cases=successful_cases,
    )
