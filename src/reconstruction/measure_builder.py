"""Group recognized notes (or chords) into measures using detected barline x-positions."""
from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")  # RecognizedNote or RecognizedChord — both expose `.bbox.x`


def split_into_measures(notes: list[T], barline_xs: list[int]) -> list[list[T]]:
    """Split notes/chords (already sorted left-to-right) into measures at each barline x-position."""
    if not barline_xs:
        return [notes] if notes else []

    boundaries = sorted(barline_xs)
    measures: list[list[T]] = [[] for _ in range(len(boundaries) + 1)]

    for recognized_note in notes:
        measure_index = 0
        for boundary in boundaries:
            if recognized_note.bbox.x < boundary:
                break
            measure_index += 1
        measures[measure_index].append(recognized_note)

    return [measure for measure in measures if measure]
