"""Image preprocessing utilities: loading, binarization, deskewing, denoising."""
from __future__ import annotations

import cv2
import numpy as np


def load_image(path: str) -> np.ndarray:
    """Load an image from disk as grayscale."""
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def binarize(image: np.ndarray) -> np.ndarray:
    """Adaptive/Otsu threshold binarization (foreground=255, background=0)."""
    blurred = cv2.GaussianBlur(image, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def deskew(binary_image: np.ndarray) -> np.ndarray:
    """Estimate and correct page rotation using the minimum-area bounding box of foreground pixels."""
    coords = np.column_stack(np.where(binary_image > 0))
    if coords.size == 0:
        return binary_image

    angle = cv2.minAreaRect(coords)[-1]
    angle = -(90 + angle) if angle < -45 else -angle

    height, width = binary_image.shape
    center = (width // 2, height // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        binary_image,
        rotation_matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def denoise(binary_image: np.ndarray, min_component_area: int = 4) -> np.ndarray:
    """Remove small speckle noise by dropping tiny connected components.

    Uses component area rather than morphological opening so thin (1px)
    staff lines and stems, which have a small footprint per row/column but
    substantial total area, are preserved instead of being eroded away.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_image, connectivity=8)
    cleaned = np.zeros_like(binary_image)
    for label in range(1, num_labels):  # label 0 is the background
        if stats[label, cv2.CC_STAT_AREA] >= min_component_area:
            cleaned[labels == label] = 255
    return cleaned


def preprocess_image(path: str) -> np.ndarray:
    """Full preprocessing pipeline: load -> binarize -> deskew -> denoise."""
    image = load_image(path)
    binary = binarize(image)
    deskewed = deskew(binary)
    return denoise(deskewed)
