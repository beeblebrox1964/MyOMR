"""Barline detection: locate full-staff-height vertical strokes to segment measures.

Heuristic baseline: a barline is a column whose foreground run within the
staff's row band spans most of the staff height. Long note stems can
approach this height too; `min_height_ratio` gives a margin against that
false-positive risk, but very tall stems on a short staff could still be
misclassified — a known limitation of this classical-CV approach.
"""
from __future__ import annotations

import numpy as np

from src.staff.staff_detection import StaffSystem


def _max_vertical_run(column: np.ndarray) -> int:
    max_run = 0
    current = 0
    for value in column:
        if value > 0:
            current += 1
            max_run = max(max_run, current)
        else:
            current = 0
    return max_run


def detect_barlines(binary_image: np.ndarray, staff_system: StaffSystem, min_height_ratio: float = 0.8) -> list[int]:
    """Detect barline x-positions within a staff system's row band."""
    top = staff_system.line_rows[0]
    bottom = staff_system.line_rows[-1]
    band = binary_image[top : bottom + 1, :]
    min_run = int((bottom - top + 1) * min_height_ratio)

    candidate_cols = [x for x in range(band.shape[1]) if _max_vertical_run(band[:, x]) >= min_run]

    # Merge adjacent candidate columns (thick/anti-aliased barlines) into single positions.
    merged: list[int] = []
    for x in candidate_cols:
        if merged and x - merged[-1] <= 2:
            merged[-1] = x
        else:
            merged.append(x)
    return merged
