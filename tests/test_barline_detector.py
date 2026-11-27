"""Tests for barline detection, distinguishing full-height strokes from shorter stems."""
import numpy as np

from src.reconstruction.barline_detector import detect_barlines
from src.staff.staff_detection import StaffSystem


def test_detect_barlines_finds_full_height_column_only() -> None:
    staff_system = StaffSystem(line_rows=[10, 20, 30, 40, 50])
    image = np.zeros((60, 200), dtype=np.uint8)

    image[10:51, 100] = 255  # a genuine barline spanning the full staff height
    image[20:40, 50] = 255  # a shorter run (e.g. a note stem), well under the staff height

    barlines = detect_barlines(image, staff_system)

    assert barlines == [100]


def test_detect_barlines_returns_empty_without_full_height_columns() -> None:
    staff_system = StaffSystem(line_rows=[10, 20, 30, 40, 50])
    image = np.zeros((60, 200), dtype=np.uint8)
    image[20:40, 50] = 255

    assert detect_barlines(image, staff_system) == []
