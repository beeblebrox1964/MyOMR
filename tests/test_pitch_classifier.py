"""Tests for treble-clef pitch classification."""
from src.classification.pitch_classifier import estimate_pitch, step_offset_to_pitch
from src.staff.staff_detection import StaffSystem


def test_step_offset_to_pitch_covers_the_staff() -> None:
    assert step_offset_to_pitch(0) == "E4"  # bottom line
    assert step_offset_to_pitch(1) == "F4"  # first space
    assert step_offset_to_pitch(4) == "B4"  # middle line
    assert step_offset_to_pitch(5) == "C5"  # middle space
    assert step_offset_to_pitch(8) == "F5"  # top line


def test_step_offset_to_pitch_handles_ledger_lines_below_staff() -> None:
    assert step_offset_to_pitch(-1) == "D4"
    assert step_offset_to_pitch(-2) == "C4"  # middle C


def test_estimate_pitch_from_staff_system() -> None:
    # Staff lines top-to-bottom at rows 10,20,30,40,50 => bottom line (E4) at row 50.
    staff_system = StaffSystem(line_rows=[10, 20, 30, 40, 50])

    assert estimate_pitch(50, staff_system) == "E4"
    assert estimate_pitch(30, staff_system) == "B4"
    assert estimate_pitch(10, staff_system) == "F5"
