"""Symbol classification (Phase 2) — assign pitch/duration attributes to detected symbols.

Heuristic baseline: staff-position pitch mapping (treble clef only) and a
fill/stem-based duration rule. A CNN classifier trained on labeled symbol
crops is the planned upgrade for accidentals, other clefs, and reliable
beam/flag-based duration.
"""
from src.classification.duration_classifier import classify_duration
from src.classification.note_recognizer import RecognizedNote, recognize_notes
from src.classification.pitch_classifier import estimate_pitch, step_offset_to_pitch

__all__ = [
    "RecognizedNote",
    "classify_duration",
    "estimate_pitch",
    "recognize_notes",
    "step_offset_to_pitch",
]
