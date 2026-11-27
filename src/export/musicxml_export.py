"""Export recognized scores to MusicXML using music21.

`build_score`/`export_score` build a real score from Phase 3/4 measures.
`export_placeholder_score` remains for callers that only have Phase 1/2
output (no measures yet).
"""
from __future__ import annotations

from typing import Union

from music21 import chord, metadata, note, stream

from src.classification.note_recognizer import RecognizedNote
from src.reconstruction.chord_grouper import RecognizedChord

_DURATION_TO_QUARTER_LENGTH = {
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth_or_shorter": 0.5,
}

RecognizedEvent = Union[RecognizedNote, RecognizedChord]


def export_placeholder_score(output_path: str, title: str = "OMR Output") -> None:
    """Write a placeholder one-measure rest score to `output_path` as MusicXML."""
    score = stream.Score()
    score.metadata = metadata.Metadata(title=title)

    part = stream.Part()
    measure = stream.Measure(number=1)
    measure.append(note.Rest(quarterLength=4))
    part.append(measure)
    score.append(part)

    score.write("musicxml", fp=output_path)


def _to_music21_element(event: RecognizedEvent) -> note.GeneralNote:
    quarter_length = _DURATION_TO_QUARTER_LENGTH.get(event.duration, 1.0)
    pitches = getattr(event, "pitches", None)
    if pitches is not None:
        return chord.Chord(pitches, quarterLength=quarter_length)
    return note.Note(event.pitch, quarterLength=quarter_length)


def build_score(measures: list[list[RecognizedEvent]], title: str = "OMR Output") -> stream.Score:
    """Build a single-part music21 Score from Phase 3/4 measures.

    Each measure's events are placed back-to-back by `quarterLength` as a
    single voice (no rests between notes within a measure, no multi-voice
    separation yet — see `src.reconstruction` for current limitations).
    Accepts a mix of single-pitch `RecognizedNote` and multi-pitch
    `RecognizedChord` events.
    """
    score = stream.Score()
    score.metadata = metadata.Metadata(title=title)
    part = stream.Part()

    measures_to_write = measures or [[]]
    for index, measure_events in enumerate(measures_to_write, start=1):
        measure = stream.Measure(number=index)
        if not measure_events:
            measure.append(note.Rest(quarterLength=4.0))
        else:
            for event in measure_events:
                measure.append(_to_music21_element(event))
        part.append(measure)

    score.append(part)
    return score


def export_score(score: stream.Score, output_path: str) -> None:
    """Write a music21 Score to `output_path` as MusicXML."""
    score.write("musicxml", fp=output_path)

