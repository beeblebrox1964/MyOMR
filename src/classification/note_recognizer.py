"""Combine detected noteheads with pitch/duration classification into recognized notes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.classification.duration_classifier import classify_duration
from src.classification.pitch_classifier import estimate_pitch
from src.detection.primitives import BoundingBox, Symbol
from src.detection.stem_detector import has_adjacent_stem
from src.staff.staff_detection import StaffSystem


@dataclass
class RecognizedNote:
    pitch: str
    duration: str
    bbox: BoundingBox


def recognize_notes(
    noteheads: list[Symbol],
    staff_system: StaffSystem,
    stem_search_image: np.ndarray,
) -> list[RecognizedNote]:
    """Classify each detected notehead's pitch and duration, in left-to-right reading order."""
    notes = []
    for symbol in noteheads:
        has_stem = has_adjacent_stem(stem_search_image, symbol.bbox)
        pitch = estimate_pitch(symbol.center[1], staff_system)
        duration = classify_duration(symbol.is_filled, has_stem)
        notes.append(RecognizedNote(pitch=pitch, duration=duration, bbox=symbol.bbox))

    notes.sort(key=lambda recognized_note: recognized_note.bbox.x)
    return notes
