"""Stem detection: look for a tall vertical foreground run beside a notehead."""
from __future__ import annotations

import numpy as np

from src.detection.primitives import BoundingBox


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


def has_adjacent_stem(
    binary_image: np.ndarray,
    bbox: BoundingBox,
    min_stem_length_ratio: float = 2.5,
    search_margin: int = 1,
) -> bool:
    """Return True if a vertical stem-length run is found at the notehead's left/right edge.

    Searches a vertical window around the notehead (above and below) rather than
    only within the notehead's own bounding box, since stems extend well beyond it.
    """
    stem_min_length = max(1, int(bbox.height * min_stem_length_ratio))
    top = max(0, bbox.y - bbox.height * 4)
    bottom = min(binary_image.shape[0], bbox.y + bbox.height * 5)

    image_width = binary_image.shape[1]
    left_edge = bbox.x
    right_edge = bbox.x + bbox.width - 1
    columns_to_check = set(range(max(0, left_edge - search_margin), min(image_width, left_edge + search_margin + 1)))
    columns_to_check.update(range(max(0, right_edge - search_margin), min(image_width, right_edge + search_margin + 1)))

    for col_x in columns_to_check:
        column = binary_image[top:bottom, col_x]
        if _max_vertical_run(column) >= stem_min_length:
            return True
    return False
