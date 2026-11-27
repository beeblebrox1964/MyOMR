"""Pitch classification: map a notehead's vertical staff position to a note name.

Treble-clef only for Phase 2. Assumes the bottom staff line is E4 and each
half-staff-space step corresponds to one diatonic (white-key) step upward.
Bass/alto clef support and accidentals are left for a later phase.
"""
from __future__ import annotations

from src.staff.staff_detection import StaffSystem

_TREBLE_STEP_SEQUENCE = ("E", "F", "G", "A", "B", "C", "D")  # one entry per diatonic step, starting at the bottom line


def step_offset_to_pitch(step_offset: int, base_octave: int = 4) -> str:
    """Convert a diatonic step offset from the treble-clef bottom line (E4) to a pitch name."""
    letter_index = step_offset % len(_TREBLE_STEP_SEQUENCE)
    octaves_up = step_offset // len(_TREBLE_STEP_SEQUENCE)
    letter = _TREBLE_STEP_SEQUENCE[letter_index]

    octave = base_octave + octaves_up
    if letter in ("C", "D"):  # a new octave starts at C, ahead of this septet's base
        octave += 1
    return f"{letter}{octave}"


def estimate_pitch(notehead_center_y: float, staff_system: StaffSystem) -> str:
    """Estimate the treble-clef pitch name for a notehead given its staff system."""
    line_rows = staff_system.line_rows
    bottom_line_row = line_rows[-1]
    staff_space = (line_rows[-1] - line_rows[0]) / (len(line_rows) - 1)
    half_space = staff_space / 2

    step_offset = round((bottom_line_row - notehead_center_y) / half_space)
    return step_offset_to_pitch(step_offset)
