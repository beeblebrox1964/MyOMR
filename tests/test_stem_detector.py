"""Tests for stem detection using a synthetic notehead with/without an attached stem."""
import numpy as np

from src.detection.primitives import BoundingBox
from src.detection.stem_detector import has_adjacent_stem


def test_has_adjacent_stem_detects_tall_vertical_line() -> None:
    image = np.zeros((100, 100), dtype=np.uint8)
    bbox = BoundingBox(x=40, y=50, width=10, height=10)
    stem_x = bbox.x + bbox.width - 1
    image[10:50, stem_x] = 255  # stem extending upward from the notehead's right edge

    assert has_adjacent_stem(image, bbox) is True


def test_has_adjacent_stem_returns_false_without_stem() -> None:
    image = np.zeros((100, 100), dtype=np.uint8)
    bbox = BoundingBox(x=40, y=50, width=10, height=10)

    assert has_adjacent_stem(image, bbox) is False
