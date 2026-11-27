"""Tests for grouping recognized notes into measures by barline x-position."""
from src.classification.note_recognizer import RecognizedNote
from src.detection.primitives import BoundingBox
from src.reconstruction.measure_builder import split_into_measures


def _note_at(x: int) -> RecognizedNote:
    return RecognizedNote(pitch="C4", duration="quarter", bbox=BoundingBox(x=x, y=0, width=1, height=1))


def test_split_into_measures_without_barlines_returns_single_measure() -> None:
    notes = [_note_at(5), _note_at(15)]
    assert split_into_measures(notes, []) == [notes]


def test_split_into_measures_without_barlines_or_notes_returns_empty() -> None:
    assert split_into_measures([], []) == []


def test_split_into_measures_groups_by_barline_position() -> None:
    notes = [_note_at(5), _note_at(15), _note_at(25), _note_at(35)]

    measures = split_into_measures(notes, [20, 30])

    assert [[n.bbox.x for n in measure] for measure in measures] == [[5, 15], [25], [35]]
