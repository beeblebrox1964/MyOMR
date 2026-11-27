"""Tests for staff line detection/removal using a synthetic 5-line staff."""
import numpy as np

from src.staff.staff_detection import detect_staff_lines, group_into_staff_systems, remove_staff_lines


def _make_synthetic_staff(width: int = 200, line_rows: tuple[int, ...] = (10, 20, 30, 40, 50)) -> np.ndarray:
    image = np.zeros((60, width), dtype=np.uint8)
    for row in line_rows:
        image[row, :] = 255
    return image


def test_detect_staff_lines_finds_all_five_lines() -> None:
    expected_rows = [10, 20, 30, 40, 50]
    image = _make_synthetic_staff(line_rows=tuple(expected_rows))
    detected = detect_staff_lines(image)
    assert detected == expected_rows


def test_group_into_staff_systems_groups_five_lines() -> None:
    systems = group_into_staff_systems([10, 20, 30, 40, 50])
    assert len(systems) == 1
    assert systems[0].line_rows == [10, 20, 30, 40, 50]


def test_remove_staff_lines_clears_line_rows() -> None:
    image = _make_synthetic_staff()
    cleaned = remove_staff_lines(image, [10, 20, 30, 40, 50])
    assert cleaned[10, :].sum() == 0
    assert cleaned[20, :].sum() == 0
