"""Duration classification heuristic based on notehead fill and stem presence.

Beam/flag detection (needed to distinguish eighth notes and shorter from
quarter notes) is not yet implemented; filled noteheads without a detected
stem are reported as "eighth_or_shorter" pending that work.
"""
from __future__ import annotations


def classify_duration(is_filled: bool, has_stem: bool) -> str:
    if is_filled and has_stem:
        return "quarter"
    if is_filled and not has_stem:
        return "eighth_or_shorter"
    if not is_filled and has_stem:
        return "half"
    return "whole"
