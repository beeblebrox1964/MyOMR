"""Integration test for the Phase 2 pipeline against a synthetic page image."""
import cv2
import numpy as np

from src.pipeline import run_phase2


def _build_synthetic_page(tmp_path):
    image = np.full((150, 300), 255, dtype=np.uint8)

    line_rows = (30, 46, 62, 78, 94)  # spacing 16px, leaves room for a full-size notehead in each space
    for row in line_rows:
        cv2.line(image, (10, row), (290, row), 0, 1)

    # Filled notehead (radius 6) centered in the space between lines at rows 62 and 78,
    # sized to stay clear of the row band each staff line erases during removal.
    center = (100, 70)
    cv2.ellipse(image, center, (6, 6), 0, 0, 360, 0, -1)
    # Stem touching the notehead (as in real ink) and extending well above the staff.
    cv2.line(image, (center[0] + 5, 20), (center[0] + 5, center[1]), 0, 1)

    path = tmp_path / "page.png"
    cv2.imwrite(str(path), image)
    return str(path)


def test_run_phase2_detects_one_quarter_note(tmp_path) -> None:
    image_path = _build_synthetic_page(tmp_path)

    result = run_phase2(image_path)

    assert result.phase1.staff_system_count == 1
    assert len(result.notes) == 1
    assert result.notes[0].duration == "quarter"

