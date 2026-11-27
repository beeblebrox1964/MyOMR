"""Notehead detection via connected-component blob analysis.

Heuristic baseline for Phase 2: filters connected components by expected
notehead size (~one staff-space diameter) and classifies each as filled
(quarter/eighth+) or open (half/whole) by foreground fill ratio. A learned
detector (YOLOv8/Detectron2 trained on DeepScores/MUSCIMA++) is the planned
upgrade path for handwritten or densely engraved scores.
"""
from __future__ import annotations

import cv2
import numpy as np

from src.detection.primitives import BoundingBox, Symbol


def _row_spans(mask: np.ndarray) -> np.ndarray:
    """Per-row horizontal foreground span (max_col - min_col + 1), 0 if the row is empty.

    Using the span (not a pixel count) correctly measures width for hollow
    shapes such as open noteheads, where a row's foreground pixels are two
    thin arcs far apart rather than a solid run.
    """
    spans = np.zeros(mask.shape[0], dtype=int)
    for row in range(mask.shape[0]):
        cols = np.flatnonzero(mask[row])
        if cols.size:
            spans[row] = cols[-1] - cols[0] + 1
    return spans


def detect_noteheads(
    binary_image: np.ndarray,
    expected_diameter: float,
    size_tolerance: float = 0.5,
    min_fill_ratio: float = 0.5,
    min_notehead_row_width_ratio: float = 0.6,
) -> list[Symbol]:
    """Detect notehead-sized blobs in a binarized image (foreground=255).

    `expected_diameter` should be the staff line spacing, since a notehead is
    conventionally sized to fill one staff space. A notehead's attached stem
    makes it one connected component with the stem in real ink, so each
    component is first cropped down to the rows wide enough to be part of a
    notehead (excluding the much-narrower stem rows) before sizing.
    """
    num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(binary_image, connectivity=8)

    low = expected_diameter * (1 - size_tolerance)
    high = expected_diameter * (1 + size_tolerance)
    min_row_width = expected_diameter * min_notehead_row_width_ratio

    symbols: list[Symbol] = []
    for label in range(1, num_labels):  # label 0 is the background
        x, y, width, height, _area = stats[label]
        component_mask = labels[y : y + height, x : x + width] == label

        row_widths = _row_spans(component_mask)
        notehead_rows = np.flatnonzero(row_widths >= min_row_width)
        if notehead_rows.size == 0:
            continue

        top_row, bottom_row = int(notehead_rows[0]), int(notehead_rows[-1])
        band_mask = component_mask[top_row : bottom_row + 1, :]
        band_cols = np.flatnonzero(band_mask.any(axis=0))
        if band_cols.size == 0:
            continue

        left_col, right_col = int(band_cols[0]), int(band_cols[-1])
        notehead_width = right_col - left_col + 1
        notehead_height = bottom_row - top_row + 1
        if not (low <= notehead_width <= high and low <= notehead_height <= high):
            continue

        sub_mask = band_mask[:, left_col : right_col + 1]
        fill_ratio = sub_mask.sum() / sub_mask.size if sub_mask.size else 0.0
        is_filled = fill_ratio >= min_fill_ratio

        abs_x = x + left_col
        abs_y = y + top_row
        symbols.append(
            Symbol(
                bbox=BoundingBox(x=int(abs_x), y=int(abs_y), width=int(notehead_width), height=int(notehead_height)),
                center=(abs_x + notehead_width / 2, abs_y + notehead_height / 2),
                is_filled=is_filled,
                fill_ratio=float(fill_ratio),
            )
        )
    return symbols

