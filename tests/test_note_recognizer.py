"""Tests for combining notehead detection with pitch/duration classification."""
import numpy as np

from src.classification.note_recognizer import recognize_notes
from src.detection.primitives import BoundingBox, Symbol
from src.staff.staff_detection import StaffSystem


def test_recognize_notes_orders_left_to_right_and_classifies() -> None:
    staff_system = StaffSystem(line_rows=[10, 20, 30, 40, 50])
    image = np.zeros((100, 200), dtype=np.uint8)

    # Second note (further right) gets a stem; first note does not.
    second_bbox = BoundingBox(x=100, y=45, width=10, height=10)
    image[5:45, second_bbox.x + second_bbox.width - 1] = 255

    first_symbol = Symbol(bbox=BoundingBox(x=20, y=45, width=10, height=10), center=(25.0, 50.0), is_filled=True, fill_ratio=0.9)
    second_symbol = Symbol(bbox=second_bbox, center=(105.0, 50.0), is_filled=True, fill_ratio=0.9)

    notes = recognize_notes([second_symbol, first_symbol], staff_system, image)

    assert [note.bbox.x for note in notes] == [20, 100]
    assert notes[0].duration == "eighth_or_shorter"
    assert notes[1].duration == "quarter"
    assert notes[0].pitch == "E4"
