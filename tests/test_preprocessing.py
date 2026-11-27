"""Tests for preprocessing utilities using synthetic images (no external dataset needed)."""
import cv2
import numpy as np

from src.preprocessing.image_prep import binarize, denoise


def _make_synthetic_page() -> np.ndarray:
    image = np.full((200, 400), 255, dtype=np.uint8)
    cv2.line(image, (10, 100), (390, 100), 0, 1)
    cv2.circle(image, (50, 100), 5, 0, -1)
    return image


def test_binarize_produces_binary_output() -> None:
    image = _make_synthetic_page()
    binary = binarize(image)
    unique_values = set(np.unique(binary).tolist())
    assert unique_values <= {0, 255}


def test_denoise_removes_small_speckles() -> None:
    image = np.zeros((50, 50), dtype=np.uint8)
    image[10, 10] = 255  # isolated single-pixel speckle
    image[20:25, 20:25] = 255  # a real 5x5 blob to preserve
    denoised = denoise(image)
    assert denoised[10, 10] == 0
    assert denoised[22, 22] == 255
