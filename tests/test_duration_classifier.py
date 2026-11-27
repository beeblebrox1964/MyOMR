"""Tests for the duration classification heuristic."""
from src.classification.duration_classifier import classify_duration


def test_classify_duration_quarter() -> None:
    assert classify_duration(is_filled=True, has_stem=True) == "quarter"


def test_classify_duration_half() -> None:
    assert classify_duration(is_filled=False, has_stem=True) == "half"


def test_classify_duration_whole() -> None:
    assert classify_duration(is_filled=False, has_stem=False) == "whole"


def test_classify_duration_eighth_or_shorter() -> None:
    assert classify_duration(is_filled=True, has_stem=False) == "eighth_or_shorter"
