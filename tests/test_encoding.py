from __future__ import annotations

from pathlib import Path

from marker4.encoding import encode_value
from marker4.render import layout_markers_vertically, parse_fraction, render_pdf, render_png, render_svg

import numpy as np
import pytest


def test_encode_value_layout() -> None:
    matrix = encode_value(10)
    expected = np.array(
        [
            [1, 1, 1, 1, 1],
            [1, 1, 1, 0, 1],
            [1, 0, 1, 1, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(matrix, expected)


def test_encode_rejects_invalid_robust_value() -> None:
    with pytest.raises(ValueError):
        encode_value(1, robust=True)


def test_render_outputs(tmp_path: Path) -> None:
    matrix = encode_value(12)
    png_path = tmp_path / "marker.png"
    svg_path = tmp_path / "marker.svg"
    render_png(matrix, png_path, cell_px=16)
    render_svg(matrix, svg_path, cell_size=16)
    assert png_path.exists()
    assert svg_path.exists()


def test_parse_fraction_accepts_ratio_and_decimal() -> None:
    assert parse_fraction("1/4") == pytest.approx(0.25)
    assert parse_fraction("0.5") == pytest.approx(0.5)


def test_vertical_layout_wraps_to_next_column() -> None:
    pages = layout_markers_vertically(
        [0.45, 0.45, 0.45],
        page_width_px=1000,
        page_height_px=1200,
        margin_px=100,
        gap_px=20,
    )
    assert len(pages) == 1
    assert pages[0][0] == (100, 100, 360)
    assert pages[0][1] == (100, 480, 360)
    assert pages[0][2] == (480, 100, 360)


def test_render_pdf_outputs_file(tmp_path: Path) -> None:
    matrices = [encode_value(1), encode_value(2), encode_value(3)]
    pdf_path = tmp_path / "markers.pdf"
    render_pdf(matrices, [0.25, 0.25, 0.25], pdf_path, dpi=72)
    assert pdf_path.exists()
