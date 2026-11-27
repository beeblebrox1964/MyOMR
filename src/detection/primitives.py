"""Shared detection primitives."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int


@dataclass
class Symbol:
    """A detected notehead-like blob, prior to pitch/duration classification."""

    bbox: BoundingBox
    center: tuple[float, float]  # (x, y) in image coordinates
    is_filled: bool
    fill_ratio: float
