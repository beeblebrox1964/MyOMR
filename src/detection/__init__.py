"""Symbol detection (Phase 2) — noteheads and stems implemented via classical CV heuristics.

Beams, clefs, rests, and accidentals are not yet detected. A learned detector
(YOLOv8/Detectron2 trained on DeepScores/MUSCIMA++) is the planned upgrade
path for handwritten or densely engraved scores.
"""
from src.detection.notehead_detector import detect_noteheads
from src.detection.primitives import BoundingBox, Symbol
from src.detection.stem_detector import has_adjacent_stem

__all__ = ["BoundingBox", "Symbol", "detect_noteheads", "has_adjacent_stem"]
