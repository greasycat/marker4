"""Marker encoding and codebook helpers."""

from __future__ import annotations

from marker4.constants import BIT_COORDS, BORDER_COORDS, INNER_FIXED_EXPECTATIONS, MARKER_SIZE, ROBUST_CODEWORDS

import numpy as np


def ensure_supported_value(value: int, *, robust: bool = False) -> int:
    if not isinstance(value, int):
        raise TypeError("value must be an integer")
    if not 0 <= value <= 15:
        raise ValueError("value must be in range 0..15")
    if robust and value not in ROBUST_CODEWORDS:
        raise ValueError(f"robust mode only supports values {list(ROBUST_CODEWORDS)}")
    return value


def value_to_bits(value: int) -> tuple[int, int, int, int]:
    ensure_supported_value(value)
    return tuple((value >> shift) & 1 for shift in (3, 2, 1, 0))


def encode_value(value: int, *, robust: bool = False) -> np.ndarray:
    ensure_supported_value(value, robust=robust)
    matrix = np.zeros((MARKER_SIZE, MARKER_SIZE), dtype=np.uint8)

    for row, col in BORDER_COORDS:
        matrix[row, col] = 1

    for (row, col), fixed_value in INNER_FIXED_EXPECTATIONS.items():
        matrix[row, col] = fixed_value

    for bit, (row, col) in zip(value_to_bits(value), BIT_COORDS, strict=True):
        matrix[row, col] = bit

    return matrix


def hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def snap_to_robust_codeword(value: int) -> tuple[int, int, bool]:
    best_value = value
    best_distance = 5
    ambiguous = False
    for candidate in ROBUST_CODEWORDS:
        distance = hamming_distance(value, candidate)
        if distance < best_distance:
            best_value = candidate
            best_distance = distance
            ambiguous = False
        elif distance == best_distance and candidate != best_value:
            ambiguous = True
    return best_value, best_distance, ambiguous
