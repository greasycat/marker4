"""Shared constants for marker generation and decoding."""

from __future__ import annotations

from typing import Final

import numpy as np

MARKER_SIZE: Final[int] = 5
WARP_SIZE: Final[int] = 200
QUIET_ZONE_DEFAULT: Final[int] = 2
MIN_QUIET_ZONE: Final[int] = 1

BORDER_COORDS: Final[tuple[tuple[int, int], ...]] = tuple(
    (row, col)
    for row in range(MARKER_SIZE)
    for col in range(MARKER_SIZE)
    if row in (0, MARKER_SIZE - 1) or col in (0, MARKER_SIZE - 1)
)

INNER_FIXED_EXPECTATIONS: Final[dict[tuple[int, int], int]] = {
    (1, 1): 1,  # O
    (1, 3): 0,  # R
    (2, 2): 1,  # C
    (3, 1): 0,  # R
    (3, 3): 0,  # R
}

# Orientation selection uses the inner fixed cells plus three stable border cells.
ROTATION_CHECK_EXPECTATIONS: Final[dict[tuple[int, int], int]] = {
    **INNER_FIXED_EXPECTATIONS,
    (0, 2): 1,
    (2, 0): 1,
    (2, 4): 1,
}

BIT_COORDS: Final[tuple[tuple[int, int], ...]] = (
    (1, 2),  # b0 (MSB)
    (2, 1),  # b1
    (2, 3),  # b2
    (3, 2),  # b3 (LSB)
)

ROBUST_CODEWORDS: Final[tuple[int, ...]] = (0b0000, 0b0011, 0b0101, 0b0110, 0b1001, 0b1010, 0b1100, 0b1111)

CANONICAL_FIXED_GRID: Final[np.ndarray] = np.array(
    [
        [1, 1, 1, 1, 1],
        [1, 1, -1, 0, 1],
        [1, -1, 1, -1, 1],
        [1, 0, -1, 0, 1],
        [1, 1, 1, 1, 1],
    ],
    dtype=np.int8,
)
