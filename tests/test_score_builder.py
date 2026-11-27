"""Tests for building a music21 Score from recognized measures."""
from src.classification.note_recognizer import RecognizedNote
from src.detection.primitives import BoundingBox
from src.export.musicxml_export import build_score
from src.reconstruction.chord_grouper import RecognizedChord


def _note(pitch: str, duration: str) -> RecognizedNote:
    return RecognizedNote(pitch=pitch, duration=duration, bbox=BoundingBox(x=0, y=0, width=1, height=1))


def _chord(pitches: list[str], duration: str) -> RecognizedChord:
    return RecognizedChord(pitches=pitches, duration=duration, bbox=BoundingBox(x=0, y=0, width=1, height=1))


def test_build_score_creates_one_measure_per_group_with_correct_durations() -> None:
    measures = [[_note("C4", "quarter"), _note("E4", "half")], []]

    score = build_score(measures)

    part = score.parts[0]
    written_measures = list(part.getElementsByClass("Measure"))
    assert len(written_measures) == 2

    first_notes = list(written_measures[0].notes)
    assert [n.pitch.nameWithOctave for n in first_notes] == ["C4", "E4"]
    assert [n.quarterLength for n in first_notes] == [1.0, 2.0]

    assert len(list(written_measures[1].notesAndRests)) == 1  # empty measure becomes a whole rest


def test_build_score_with_no_measures_produces_single_rest_measure() -> None:
    score = build_score([])

    part = score.parts[0]
    written_measures = list(part.getElementsByClass("Measure"))
    assert len(written_measures) == 1
    assert len(list(written_measures[0].notesAndRests)) == 1


def test_build_score_writes_chord_events_as_music21_chords() -> None:
    measures = [[_chord(["C4", "E4", "G4"], "quarter")]]

    score = build_score(measures)

    written_measure = list(score.parts[0].getElementsByClass("Measure"))[0]
    written_chords = list(written_measure.getElementsByClass("Chord"))
    assert len(written_chords) == 1
    assert sorted(p.nameWithOctave for p in written_chords[0].pitches) == ["C4", "E4", "G4"]
    assert written_chords[0].quarterLength == 1.0
