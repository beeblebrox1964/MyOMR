"""Tests for grouping simultaneous noteheads (same x-position) into chords."""
from src.classification.note_recognizer import RecognizedNote
from src.detection.primitives import BoundingBox
from src.reconstruction.chord_grouper import group_into_chords


def _note_at(x: int, pitch: str, duration: str = "quarter") -> RecognizedNote:
    return RecognizedNote(pitch=pitch, duration=duration, bbox=BoundingBox(x=x, y=0, width=10, height=10))


def test_group_into_chords_merges_notes_within_tolerance() -> None:
    notes = [_note_at(10, "C4"), _note_at(12, "E4"), _note_at(14, "G4")]

    chords = group_into_chords(notes, x_tolerance=5)

    assert len(chords) == 1
    assert chords[0].pitches == ["C4", "E4", "G4"]
    assert chords[0].duration == "quarter"


def test_group_into_chords_keeps_far_apart_notes_separate() -> None:
    notes = [_note_at(10, "C4"), _note_at(50, "E4")]

    chords = group_into_chords(notes, x_tolerance=5)

    assert len(chords) == 2
    assert chords[0].pitches == ["C4"]
    assert chords[1].pitches == ["E4"]


def test_group_into_chords_with_no_notes_returns_empty() -> None:
    assert group_into_chords([], x_tolerance=5) == []


def test_group_into_chords_bbox_spans_all_member_noteheads() -> None:
    notes = [_note_at(10, "C4"), _note_at(12, "E4")]

    chords = group_into_chords(notes, x_tolerance=5)

    assert chords[0].bbox.x == 10
    assert chords[0].bbox.width == 12
