"""Group notes that share (approximately) the same horizontal position into chords.

Multi-voice separation is not addressed here: any noteheads clustered at the
same x-position are merged into a single chord regardless of whether they
belong to independent rhythmic voices sharing the staff.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.classification.note_recognizer import RecognizedNote
from src.detection.primitives import BoundingBox


@dataclass
class RecognizedChord:
    pitches: list[str]
    duration: str
    bbox: BoundingBox


def _cluster_to_chord(cluster: list[RecognizedNote]) -> RecognizedChord:
    min_x = min(recognized_note.bbox.x for recognized_note in cluster)
    min_y = min(recognized_note.bbox.y for recognized_note in cluster)
    max_x = max(recognized_note.bbox.x + recognized_note.bbox.width for recognized_note in cluster)
    max_y = max(recognized_note.bbox.y + recognized_note.bbox.height for recognized_note in cluster)

    return RecognizedChord(
        pitches=[recognized_note.pitch for recognized_note in cluster],
        duration=cluster[0].duration,  # secondary noteheads' duration classification noise is a known limitation
        bbox=BoundingBox(x=min_x, y=min_y, width=max_x - min_x, height=max_y - min_y),
    )


def group_into_chords(notes: list[RecognizedNote], x_tolerance: float) -> list[RecognizedChord]:
    """Merge notes within `x_tolerance` pixels of a cluster's leftmost note into one chord.

    `notes` must already be sorted left-to-right (as returned by `recognize_notes`).
    """
    if not notes:
        return []

    chords: list[RecognizedChord] = []
    current_cluster = [notes[0]]

    for current_note in notes[1:]:
        if current_note.bbox.x - current_cluster[0].bbox.x <= x_tolerance:
            current_cluster.append(current_note)
        else:
            chords.append(_cluster_to_chord(current_cluster))
            current_cluster = [current_note]

    chords.append(_cluster_to_chord(current_cluster))
    return chords
