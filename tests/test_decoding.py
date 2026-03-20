from __future__ import annotations

from marker4.benchmark import run_benchmark
from marker4.decoding import decode_image
from marker4.encoding import encode_value
from marker4.render import matrix_to_image
from marker4.simulate import simulate_image

import cv2
import numpy as np


def rendered_array(value: int, *, robust: bool = False, cell_px: int = 32) -> np.ndarray:
    image = matrix_to_image(encode_value(value, robust=robust), cell_px=cell_px, quiet_zone_cells=2)
    return np.asarray(image, dtype=np.uint8)


def test_decode_roundtrip_all_values() -> None:
    for value in range(16):
        result = decode_image(rendered_array(value))
        assert result.valid, result.rejection_reason
        assert result.value == value


def test_decode_all_rotations() -> None:
    image = rendered_array(10)
    rotations = [
        image,
        cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE),
        cv2.rotate(image, cv2.ROTATE_180),
        cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE),
    ]
    for rotated in rotations:
        result = decode_image(rotated)
        assert result.valid, result.rejection_reason
        assert result.value == 10


def test_decode_rejects_random_noise() -> None:
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, size=(240, 240), dtype=np.uint8)
    result = decode_image(noise)
    assert not result.valid


def test_robust_mode_rejects_ambiguous_single_bit_error() -> None:
    matrix = encode_value(15, robust=True)
    matrix[1, 2] = 0
    image = np.asarray(matrix_to_image(matrix, cell_px=32, quiet_zone_cells=2), dtype=np.uint8)
    result = decode_image(image, robust=True)
    assert not result.valid
    assert result.codeword_distance == 1
    assert result.rejection_reason == "ambiguous robust codeword"


def test_simulate_and_benchmark_smoke(tmp_path) -> None:
    image_path = tmp_path / "marker.png"
    cv2.imwrite(str(image_path), rendered_array(12))
    report = simulate_image(image_path, output_dir=tmp_path / "sim")
    assert report.successful_cases >= 1
    assert len(report.cases) >= 5

    benchmark = run_benchmark(trials_per_value=2, seed=0)
    assert benchmark.total_trials == 32
    assert set(benchmark.per_value_success) == set(range(16))
    assert 0.0 <= benchmark.success_rate <= 1.0
