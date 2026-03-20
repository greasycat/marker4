"""PNG, SVG, and PDF rendering for marker matrices."""

from __future__ import annotations

from pathlib import Path
from fractions import Fraction

from marker4.constants import MIN_QUIET_ZONE, QUIET_ZONE_DEFAULT

import numpy as np
from PIL import Image


def add_quiet_zone(matrix: np.ndarray, quiet_zone_cells: int = QUIET_ZONE_DEFAULT) -> np.ndarray:
    if quiet_zone_cells < MIN_QUIET_ZONE:
        raise ValueError(f"quiet zone must be at least {MIN_QUIET_ZONE} cell")
    pad = quiet_zone_cells
    return np.pad(matrix.astype(np.uint8), pad_width=pad, mode="constant", constant_values=0)


def matrix_to_image(matrix: np.ndarray, *, cell_px: int = 64, quiet_zone_cells: int = QUIET_ZONE_DEFAULT) -> Image.Image:
    if cell_px <= 0:
        raise ValueError("cell_px must be positive")
    full = add_quiet_zone(matrix, quiet_zone_cells=quiet_zone_cells)
    pixels = np.where(full == 1, 0, 255).astype(np.uint8)
    scaled = np.repeat(np.repeat(pixels, cell_px, axis=0), cell_px, axis=1)
    return Image.fromarray(scaled, mode="L")


def render_png(matrix: np.ndarray, path: str | Path, *, cell_px: int = 64, quiet_zone_cells: int = QUIET_ZONE_DEFAULT) -> None:
    image = matrix_to_image(matrix, cell_px=cell_px, quiet_zone_cells=quiet_zone_cells)
    image.save(path, format="PNG")


def render_svg(
    matrix: np.ndarray,
    path: str | Path,
    *,
    cell_size: int = 64,
    quiet_zone_cells: int = QUIET_ZONE_DEFAULT,
) -> None:
    if cell_size <= 0:
        raise ValueError("cell_size must be positive")
    full = add_quiet_zone(matrix, quiet_zone_cells=quiet_zone_cells)
    size = full.shape[0] * cell_size
    rects: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
        'shape-rendering="crispEdges">'
    ]
    rects.append(f'<rect width="{size}" height="{size}" fill="#FFFFFF"/>')
    for row in range(full.shape[0]):
        for col in range(full.shape[1]):
            if full[row, col] == 1:
                rects.append(
                    f'<rect x="{col * cell_size}" y="{row * cell_size}" width="{cell_size}" height="{cell_size}" fill="#000000"/>'
                )
    rects.append("</svg>")
    Path(path).write_text("\n".join(rects), encoding="utf-8")


def parse_fraction(text: str) -> float:
    try:
        value = float(Fraction(text))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"invalid fraction: {text}") from exc
    if value <= 0:
        raise ValueError("fraction must be positive")
    return value


def layout_markers_vertically(
    fractions: list[float],
    *,
    page_width_px: int,
    page_height_px: int,
    margin_px: int,
    gap_px: int,
) -> list[list[tuple[int, int, int]]]:
    if page_width_px <= 0 or page_height_px <= 0:
        raise ValueError("page dimensions must be positive")
    usable_width = page_width_px - (2 * margin_px)
    usable_height = page_height_px - (2 * margin_px)
    if usable_width <= 0 or usable_height <= 0:
        raise ValueError("page margins leave no drawable area")

    pages: list[list[tuple[int, int, int]]] = [[]]
    current_page = pages[-1]
    current_x = margin_px
    current_y = margin_px
    current_column_width = 0

    for fraction in fractions:
        marker_size = int(round(usable_width * fraction))
        if marker_size <= 0:
            raise ValueError("fraction produced a zero-sized marker")
        if marker_size > usable_width or marker_size > usable_height:
            raise ValueError(f"marker fraction {fraction} does not fit on a US-letter page")

        if current_page and current_y + marker_size > page_height_px - margin_px:
            current_x += current_column_width + gap_px
            current_y = margin_px
            current_column_width = 0

        if current_page and current_x + marker_size > page_width_px - margin_px:
            current_page = []
            pages.append(current_page)
            current_x = margin_px
            current_y = margin_px
            current_column_width = 0

        current_page.append((current_x, current_y, marker_size))
        current_y += marker_size + gap_px
        current_column_width = max(current_column_width, marker_size)

    return pages


def render_pdf(
    matrices: list[np.ndarray],
    fractions: list[float],
    path: str | Path,
    *,
    dpi: int = 300,
    quiet_zone_cells: int = QUIET_ZONE_DEFAULT,
    margin_in: float = 0.5,
    gap_in: float = 0.125,
) -> None:
    if len(matrices) != len(fractions):
        raise ValueError("matrices and fractions must have the same length")
    if not matrices:
        raise ValueError("at least one marker is required")
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    if margin_in < 0 or gap_in < 0:
        raise ValueError("margin and gap must be non-negative")

    page_width_px = int(round(8.5 * dpi))
    page_height_px = int(round(11 * dpi))
    margin_px = int(round(margin_in * dpi))
    gap_px = int(round(gap_in * dpi))
    pages_layout = layout_markers_vertically(
        fractions,
        page_width_px=page_width_px,
        page_height_px=page_height_px,
        margin_px=margin_px,
        gap_px=gap_px,
    )

    image_pages: list[Image.Image] = []
    matrix_index = 0
    for page_layout in pages_layout:
        page = Image.new("L", (page_width_px, page_height_px), color=255)
        for x, y, marker_size in page_layout:
            marker_image = matrix_to_image(matrices[matrix_index], cell_px=1, quiet_zone_cells=quiet_zone_cells)
            resized = marker_image.resize((marker_size, marker_size), resample=Image.Resampling.NEAREST)
            page.paste(resized, (x, y))
            matrix_index += 1
        image_pages.append(page.convert("RGB"))

    first_page, *remaining_pages = image_pages
    first_page.save(path, format="PDF", save_all=True, append_images=remaining_pages, resolution=dpi)
