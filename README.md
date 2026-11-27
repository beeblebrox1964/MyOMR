# OMR — Optical Music Recognition

Converts scanned/photographed sheet music into structured MusicXML/MIDI.

## Status

- **Phase 1 (implemented):** image preprocessing (binarize, deskew, denoise) and staff line detection/removal.
- **Phase 2 (implemented, heuristic baseline):** notehead detection (connected components), stem detection, treble-clef pitch classification, and fill/stem-based duration classification.
- **Phase 3 (implemented, heuristic baseline):** notes assigned to their nearest staff system, grouped into measures via barline detection, and exported as a single-part MusicXML score via `music21`.
- **Phase 4 (implemented, heuristic baseline):** simultaneous noteheads (same x-position) grouped into chords.
- **Phase 5 (planned):** multi-voice separation, ties/slurs, dynamics, handwritten scores, learned (YOLOv8/Detectron2) symbol detection.
- **Phase 6 (planned):** production API hardening and web viewer/editor.

## Project structure

```text
src/
├── preprocessing/   # image loading, binarization, deskew, denoise
├── staff/           # staff line detection & removal
├── detection/        # notehead + stem detection (heuristic baseline)
├── classification/   # pitch/duration classification + note recognition
├── reconstruction/    # barline detection + measure/chord grouping
├── export/           # music21 score building + MusicXML export
├── pipeline.py        # orchestrates the phases
└── api/main.py         # FastAPI service
tests/                 # pytest suite (synthetic-image based, no dataset required)
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run tests

```powershell
pytest
```

## Run the API

```powershell
uvicorn src.api.main:app --reload
```

- `POST /recognize` accepts an image file and returns JSON diagnostics: `staff_line_rows`, `staff_system_count`, and `measures` (each a list of `{pitches, duration}` events, where `pitches` has one entry for a single note or several for a chord).
- `POST /recognize/musicxml` accepts an image file and returns the reconstructed score as a downloadable `.musicxml` file.

Multiple voices and multi-part (e.g. grand staff) scores are not yet supported.
