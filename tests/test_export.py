"""Tests for the MusicXML export stub."""
from pathlib import Path

from src.export.musicxml_export import export_placeholder_score


def test_export_placeholder_score_writes_file(tmp_path: Path) -> None:
    output_path = tmp_path / "placeholder.musicxml"
    export_placeholder_score(str(output_path), title="Test Score")
    assert output_path.exists()
    assert output_path.stat().st_size > 0
