"""Image-based marker detection and decoding."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from marker4.constants import BIT_COORDS, BORDER_COORDS, INNER_FIXED_EXPECTATIONS, ROTATION_CHECK_EXPECTATIONS, WARP_SIZE
from marker4.encoding import snap_to_robust_codeword
from marker4.types import DecodeResult

import cv2
import numpy as np


def _invalid_result(reason: str, *, metadata: dict[str, object] | None = None) -> DecodeResult:
    return DecodeResult(
        valid=False,
        value=None,
        rotation=None,
        confidence=0.0,
        sampled_grid=np.zeros((5, 5), dtype=np.float32),
        binary_grid=np.zeros((5, 5), dtype=np.uint8),
        threshold=None,
        rejection_reason=reason,
        metadata=metadata or {},
    )


def _load_grayscale(image: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(image, (str, Path)):
        grayscale = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if grayscale is None:
            raise FileNotFoundError(f"unable to read image: {image}")
        return grayscale

    array = np.asarray(image)
    if array.ndim == 2:
        return array.astype(np.uint8)
    if array.ndim == 3 and array.shape[2] == 3:
        return cv2.cvtColor(array.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    if array.ndim == 3 and array.shape[2] == 4:
        return cv2.cvtColor(array.astype(np.uint8), cv2.COLOR_BGRA2GRAY)
    raise TypeError("image must be a path or a grayscale/RGB image array")


def _threshold_variants(grayscale: np.ndarray) -> list[np.ndarray]:
    _, otsu = cv2.threshold(grayscale, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        grayscale,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5,
    )
    return [otsu, cv2.bitwise_not(otsu), adaptive, cv2.bitwise_not(adaptive)]


def _order_points(points: np.ndarray) -> np.ndarray:
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).ravel()
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(diffs)]
    ordered[3] = points[np.argmax(diffs)]
    return ordered


def _warp_candidate(grayscale: np.ndarray, corners: np.ndarray) -> np.ndarray:
    ordered = _order_points(corners.astype(np.float32))
    destination = np.array(
        [
            [0, 0],
            [WARP_SIZE - 1, 0],
            [WARP_SIZE - 1, WARP_SIZE - 1],
            [0, WARP_SIZE - 1],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(ordered, destination)
    return cv2.warpPerspective(grayscale, transform, (WARP_SIZE, WARP_SIZE))


def _contours(binary: np.ndarray) -> Iterable[np.ndarray]:
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def _border_darkness(warped_gray: np.ndarray) -> float:
    border = np.concatenate(
        [
            warped_gray[0:20, :].ravel(),
            warped_gray[-20:, :].ravel(),
            warped_gray[:, 0:20].ravel(),
            warped_gray[:, -20:].ravel(),
        ]
    )
    return 1.0 - float(np.mean(border) / 255.0)


def _find_candidates(grayscale: np.ndarray) -> list[tuple[np.ndarray, float]]:
    min_area = max(64.0, grayscale.shape[0] * grayscale.shape[1] * 0.01)
    candidates: dict[tuple[int, ...], tuple[np.ndarray, float]] = {}

    for binary in _threshold_variants(grayscale):
        for contour in _contours(binary):
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            corners = approx.reshape(4, 2).astype(np.float32)
            ordered = _order_points(corners)
            width_top = np.linalg.norm(ordered[1] - ordered[0])
            width_bottom = np.linalg.norm(ordered[2] - ordered[3])
            height_left = np.linalg.norm(ordered[3] - ordered[0])
            height_right = np.linalg.norm(ordered[2] - ordered[1])
            width = max((width_top + width_bottom) / 2.0, 1.0)
            height = max((height_left + height_right) / 2.0, 1.0)
            ratio = width / height
            if not 0.65 <= ratio <= 1.35:
                continue
            warped = _warp_candidate(grayscale, ordered)
            darkness = _border_darkness(warped)
            key = tuple(int(round(value)) for value in ordered.ravel())
            previous = candidates.get(key)
            if previous is None or darkness > previous[1]:
                candidates[key] = (ordered, darkness)

    return sorted(candidates.values(), key=lambda item: item[1], reverse=True)[:12]


def _sample_cells(warped_gray: np.ndarray) -> np.ndarray:
    cell_size = warped_gray.shape[0] / 5.0
    sampled = np.zeros((5, 5), dtype=np.float32)
    for row in range(5):
        for col in range(5):
            start_y = int(round((row + 0.2) * cell_size))
            end_y = int(round((row + 0.8) * cell_size))
            start_x = int(round((col + 0.2) * cell_size))
            end_x = int(round((col + 0.8) * cell_size))
            region = warped_gray[start_y:end_y, start_x:end_x]
            sampled[row, col] = float(np.mean(region))
    return sampled


def _known_values(sampled_grid: np.ndarray) -> tuple[float, float, float]:
    black_coords = list(BORDER_COORDS) + [(1, 1), (2, 2)]
    white_coords = [(1, 3), (3, 1), (3, 3)]
    mean_black = float(np.mean([sampled_grid[row, col] for row, col in black_coords]))
    mean_white = float(np.mean([sampled_grid[row, col] for row, col in white_coords]))
    threshold = (mean_black + mean_white) / 2.0
    return mean_black, mean_white, threshold


def _select_rotation(binary_grid: np.ndarray) -> tuple[np.ndarray, int, int]:
    best_grid = binary_grid
    best_rotation = 0
    best_mismatch = len(ROTATION_CHECK_EXPECTATIONS) + 1

    for rotation in range(4):
        rotated = np.rot90(binary_grid, rotation)
        mismatch = sum(int(rotated[row, col] != expected) for (row, col), expected in ROTATION_CHECK_EXPECTATIONS.items())
        if mismatch < best_mismatch:
            best_grid = rotated
            best_rotation = (rotation * 90) % 360
            best_mismatch = mismatch

    return best_grid, best_rotation, best_mismatch


def _decode_value(oriented_grid: np.ndarray) -> int:
    value = 0
    for row, col in BIT_COORDS:
        value = (value << 1) | int(oriented_grid[row, col])
    return value


def _border_score(oriented_grid: np.ndarray) -> float:
    matches = sum(int(oriented_grid[row, col] == 1) for row, col in BORDER_COORDS)
    return matches / len(BORDER_COORDS)


def _confidence(
    *,
    mismatches: int,
    border_score: float,
    mean_black: float,
    mean_white: float,
    codeword_distance: int | None,
    robust: bool,
) -> float:
    fixed_score = max(0.0, 1.0 - (mismatches / len(ROTATION_CHECK_EXPECTATIONS)))
    separation_score = float(np.clip((mean_white - mean_black) / 255.0, 0.0, 1.0))
    scores = [fixed_score, border_score, separation_score]
    if robust:
        robust_score = 1.0 if codeword_distance is None else max(0.0, 1.0 - (codeword_distance / 4.0))
        scores.append(robust_score)
    return float(sum(scores) / len(scores))


def decode_image(image: str | Path | np.ndarray, *, robust: bool = False) -> DecodeResult:
    grayscale = _load_grayscale(image)
    candidates = _find_candidates(grayscale)

    if not candidates:
        return _invalid_result("no candidate quadrilateral found", metadata={"candidate_count": 0})

    best_invalid: DecodeResult | None = None
    best_valid: DecodeResult | None = None

    for corners, darkness in candidates:
        warped = _warp_candidate(grayscale, corners)
        sampled_grid = _sample_cells(warped)
        mean_black, mean_white, threshold = _known_values(sampled_grid)
        separation = mean_white - mean_black
        if separation < 20.0:
            candidate_result = DecodeResult(
                valid=False,
                value=None,
                rotation=None,
                confidence=0.0,
                sampled_grid=sampled_grid,
                binary_grid=np.zeros((5, 5), dtype=np.uint8),
                threshold=threshold,
                rejection_reason="insufficient threshold separation",
                metadata={"candidate_border_darkness": darkness, "candidate_count": len(candidates)},
            )
            if best_invalid is None:
                best_invalid = candidate_result
            continue

        binary_grid = (sampled_grid <= threshold).astype(np.uint8)
        oriented_grid, rotation, mismatches = _select_rotation(binary_grid)
        border_score = _border_score(oriented_grid)
        raw_value = _decode_value(oriented_grid)
        decoded_value = raw_value
        codeword_distance: int | None = None
        rejection_reason: str | None = None

        if mismatches > 1:
            rejection_reason = "fixed pattern mismatch"
        elif border_score < 0.75:
            rejection_reason = "border consistency too low"
        else:
            for (row, col), expected in INNER_FIXED_EXPECTATIONS.items():
                if oriented_grid[row, col] != expected:
                    rejection_reason = "fixed pattern mismatch"
                    break

        if rejection_reason is None and robust:
            decoded_value, codeword_distance, ambiguous = snap_to_robust_codeword(raw_value)
            if codeword_distance > 1:
                rejection_reason = "robust codeword distance too large"
            elif ambiguous:
                rejection_reason = "ambiguous robust codeword"

        confidence = _confidence(
            mismatches=mismatches,
            border_score=border_score,
            mean_black=mean_black,
            mean_white=mean_white,
            codeword_distance=codeword_distance,
            robust=robust,
        )
        result = DecodeResult(
            valid=rejection_reason is None,
            value=decoded_value if rejection_reason is None else None,
            rotation=rotation if rejection_reason is None else None,
            confidence=confidence if rejection_reason is None else confidence * 0.5,
            sampled_grid=sampled_grid,
            binary_grid=oriented_grid,
            threshold=threshold,
            rejection_reason=rejection_reason,
            codeword_distance=codeword_distance,
            metadata={
                "candidate_border_darkness": darkness,
                "candidate_count": len(candidates),
                "mean_black": mean_black,
                "mean_white": mean_white,
                "raw_value": raw_value,
                "rotation_mismatches": mismatches,
                "border_score": border_score,
            },
        )
        if result.valid and (best_valid is None or result.confidence > best_valid.confidence):
            best_valid = result
        if not result.valid and (best_invalid is None or result.confidence > best_invalid.confidence):
            best_invalid = result

    if best_valid is not None:
        return best_valid
    if best_invalid is not None:
        return best_invalid
    return _invalid_result("unable to decode candidate")
