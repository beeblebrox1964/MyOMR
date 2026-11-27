"""FastAPI service exposing the OMR pipeline.

Phase 1-4: accepts an image, detects notes (and chords) across all staff
systems, groups them into measures, and can return either JSON diagnostics
or a MusicXML file. Multi-voice and multi-part (e.g. grand staff) scores are
not yet supported — see `src.reconstruction` for current limitations.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from src.pipeline import run_phase4


app = FastAPI(title="OMR Service", version="0.4.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _save_upload_to_temp(file: UploadFile) -> str:
    suffix = Path(file.filename or "upload.png").suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        return tmp.name


@app.post("/recognize")
async def recognize(file: UploadFile = File(...)) -> JSONResponse:
    tmp_path = _save_upload_to_temp(file)

    try:
        result = run_phase4(tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return JSONResponse(
        {
            "staff_line_rows": result.phase1.staff_line_rows,
            "staff_system_count": result.phase1.staff_system_count,
            "measures": [
                [{"pitches": event.pitches, "duration": event.duration} for event in measure]
                for measure in result.measures
            ],
            "note": "Single voice/part only: multi-voice and multi-part scores are not yet implemented.",
        }
    )


@app.post("/recognize/musicxml")
async def recognize_musicxml(file: UploadFile = File(...)) -> FileResponse:
    tmp_path = _save_upload_to_temp(file)
    output_fd, output_path = tempfile.mkstemp(suffix=".musicxml")
    os.close(output_fd)  # music21 reopens the path itself; only the secure name is needed here

    try:
        run_phase4(tmp_path, output_path=output_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return FileResponse(
        output_path,
        media_type="application/vnd.recordare.musicxml+xml",
        filename="recognized.musicxml",
    )

