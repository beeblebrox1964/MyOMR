"""Integration test for the Phase 4 pipeline: stacked noteheads grouped into a chord."""
import cv2
import numpy as np

from src.pipeline import run_phase4


def _build_synthetic_page(tmp_path):
    image = np.full((150, 300), 255, dtype=np.uint8)

    line_rows = (30, 46, 62, 78, 94)  # spacing 16px
    for row in line_rows:
        cv2.line(image, (10, row), (290, row), 0, 1)

    # Two stacked noteheads (a third apart) sharing one stem, forming a chord.
    lower_center = (100, 70)  # space between lines 62/78 -> A4
    upper_center = (100, 54)  # space between lines 46/62 -> C5
    cv2.ellipse(image, lower_center, (6, 6), 0, 0, 360, 0, -1)
    cv2.ellipse(image, upper_center, (5, 5), 0, 0, 360, 0, -1)
    cv2.line(image, (105, 20), (105, 70), 0, 1)

    path = tmp_path / "page.png"
    cv2.imwrite(str(path), image)
    return str(path)


def test_run_phase4_groups_stacked_noteheads_into_one_chord(tmp_path) -> None:
    image_path = _build_synthetic_page(tmp_path)
    output_path = str(tmp_path / "output.musicxml")

    result = run_phase4(image_path, output_path=output_path)

    assert len(result.measures) == 1
    assert len(result.measures[0]) == 1  # one chord event, not two separate notes

    chord_event = result.measures[0][0]
    assert chord_event.duration == "quarter"
    assert sorted(chord_event.pitches) == ["A4", "C5"]
    assert (tmp_path / "output.musicxml").exists()
