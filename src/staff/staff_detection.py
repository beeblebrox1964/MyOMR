"""Staff line detection and removal via horizontal projection profiling.

Baseline heuristic approach for Phase 1. Row-erasure staff removal will also
clip notehead pixels that overlap a staff line; Phase 2 symbol detection
should run on the pre-removal image and use this module only for pitch
reference (staff line positions), not as the sole source of clean glyphs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StaffSystem:
    """A single 5-line staff, top to bottom row indices."""

    line_rows: list[int]


def detect_staff_lines(binary_image: np.ndarray, row_threshold_ratio: float = 0.6) -> list[int]:
    """Detect staff line rows using a horizontal black-pixel projection profile."""
    row_sums = binary_image.sum(axis=1) / 255
    threshold = row_threshold_ratio * binary_image.shape[1]

    candidate_rows = [row for row, count in enumerate(row_sums) if count >= threshold]

    # Merge adjacent candidate rows (thick/anti-aliased lines) into single centers.
    merged: list[int] = []
    for row in candidate_rows:
        if merged and row - merged[-1] <= 1:
            merged[-1] = row
        else:
            merged.append(row)
    return merged


def group_into_staff_systems(line_rows: list[int], lines_per_staff: int = 5) -> list[StaffSystem]:
    """Group detected staff lines into 5-line staff systems."""
    systems: list[StaffSystem] = []
    for i in range(0, len(line_rows) - lines_per_staff + 1, lines_per_staff):
        systems.append(StaffSystem(line_rows=line_rows[i : i + lines_per_staff]))
    return systems


def remove_staff_lines(binary_image: np.ndarray, line_rows: list[int], line_thickness: int = 1) -> np.ndarray:
    """Erase detected staff-line pixel rows while leaving other rows intact."""
    result = binary_image.copy()
    for row in line_rows:
        top = max(0, row - line_thickness)
        bottom = min(binary_image.shape[0], row + line_thickness + 1)
        result[top:bottom, :] = 0
    return result
