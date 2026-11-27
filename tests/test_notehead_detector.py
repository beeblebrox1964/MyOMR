"""Tests for notehead detection using synthetic filled/open blobs."""
import cv2
import numpy as np

from src.detection.notehead_detector import detect_noteheads


def _draw_notehead(image: np.ndarray, center: tuple[int, int], diameter: int, filled: bool) -> None:
    radius = diameter // 2
    thickness = -1 if filled else 2
    cv2.ellipse(image, center, (radius, radius - 1), 0, 0, 360, 255, thickness)


def test_detect_noteheads_distinguishes_filled_and_open() -> None:
    image = np.zeros((100, 200), dtype=np.uint8)
    diameter = 20
    _draw_notehead(image, (40, 50), diameter, filled=True)
    _draw_notehead(image, (140, 50), diameter, filled=False)

    symbols = detect_noteheads(image, expected_diameter=diameter)

    assert len(symbols) == 2
    symbols.sort(key=lambda s: s.center[0])
    filled_symbol, open_symbol = symbols
    assert filled_symbol.is_filled is True
    assert open_symbol.is_filled is False


def test_detect_noteheads_ignores_blobs_outside_expected_size() -> None:
    image = np.zeros((100, 200), dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (15, 15), 255, -1)  # tiny speck, far smaller than expected diameter

    symbols = detect_noteheads(image, expected_diameter=20)

    assert symbols == []
