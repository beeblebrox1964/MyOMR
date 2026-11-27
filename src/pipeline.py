"""End-to-end OMR pipeline orchestration.

Phase 1 (implemented): preprocessing + staff detection/removal.
Phase 2 (implemented): notehead/stem detection + pitch/duration classification
  for the first staff system, treble clef only, single-voice.
Phase 3 (implemented): notes across all staff systems (assigned by nearest
  staff), grouped into measures via barline detection, and exported as
  MusicXML.
Phase 4 (implemented): simultaneous noteheads grouped into chords. Multi-voice
  separation, ties/slurs, and multi-part scores are not yet supported — see
  `src.reconstruction` for current limitations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.classification.note_recognizer import RecognizedNote, recognize_notes
from src.detection.notehead_detector import detect_noteheads
from src.detection.primitives import Symbol
from src.export.musicxml_export import build_score, export_score
from src.preprocessing.image_prep import preprocess_image
from src.reconstruction.barline_detector import detect_barlines
from src.reconstruction.chord_grouper import RecognizedChord, group_into_chords
from src.reconstruction.measure_builder import split_into_measures
from src.staff.staff_detection import StaffSystem, detect_staff_lines, group_into_staff_systems, remove_staff_lines



@dataclass
class Phase1Result:
    preprocessed_image: np.ndarray
    staff_free_image: np.ndarray
    staff_line_rows: list[int]
    staff_system_count: int


def run_phase1(image_path: str) -> Phase1Result:
    """Run preprocessing + staff detection/removal on an input image."""
    preprocessed = preprocess_image(image_path)
    line_rows = detect_staff_lines(preprocessed)
    staff_systems = group_into_staff_systems(line_rows)
    staff_free = remove_staff_lines(preprocessed, line_rows)

    return Phase1Result(
        preprocessed_image=preprocessed,
        staff_free_image=staff_free,
        staff_line_rows=line_rows,
        staff_system_count=len(staff_systems),
    )


def _average_line_spacing(staff_system: StaffSystem) -> float:
    line_rows = staff_system.line_rows
    return (line_rows[-1] - line_rows[0]) / (len(line_rows) - 1)


@dataclass
class Phase2Result:
    phase1: Phase1Result
    notes: list[RecognizedNote]


def run_phase2(image_path: str) -> Phase2Result:
    """Run Phase 1, then detect and classify notes on the first staff system.

    Only the first detected staff system is processed; multi-staff/multi-part
    scores require Phase 3 semantic reconstruction to associate staves
    correctly across systems and parts.
    """
    phase1 = run_phase1(image_path)
    staff_systems = group_into_staff_systems(phase1.staff_line_rows)
    if not staff_systems:
        return Phase2Result(phase1=phase1, notes=[])

    staff_system = staff_systems[0]
    staff_spacing = _average_line_spacing(staff_system)

    # Notehead detection runs on the staff-free image to avoid noteheads
    # merging with staff-line pixels into oversized connected components.
    noteheads = detect_noteheads(phase1.staff_free_image, expected_diameter=staff_spacing)

    # Stem detection runs on the pre-removal image, since row-erasure staff
    # removal leaves small gaps in stems that cross staff-line rows.
    notes = recognize_notes(noteheads, staff_system, phase1.preprocessed_image)

    return Phase2Result(phase1=phase1, notes=notes)


def _staff_system_center(staff_system: StaffSystem) -> float:
    return (staff_system.line_rows[0] + staff_system.line_rows[-1]) / 2


def _nearest_staff_system_index(center_y: float, staff_systems: list[StaffSystem]) -> int:
    distances = [abs(center_y - _staff_system_center(system)) for system in staff_systems]
    return distances.index(min(distances))


@dataclass
class Phase3Result:
    phase1: Phase1Result
    measures: list[list[RecognizedNote]]
    output_path: str | None


def run_phase3(image_path: str, output_path: str | None = None) -> Phase3Result:
    """Run Phases 1-2 across all staff systems, segment into measures, and export MusicXML.

    Noteheads are detected once across the whole page, then assigned to
    whichever staff system is vertically nearest before pitch/duration
    classification. Each staff system's notes are split into measures by its
    own detected barlines; measures are concatenated in top-to-bottom system
    order into a single part (no multi-part/grand-staff support yet).
    """
    phase1 = run_phase1(image_path)
    staff_systems = group_into_staff_systems(phase1.staff_line_rows)

    all_measures: list[list[RecognizedNote]] = []
    if staff_systems:
        staff_spacing = _average_line_spacing(staff_systems[0])
        noteheads = detect_noteheads(phase1.staff_free_image, expected_diameter=staff_spacing)

        symbols_per_system: list[list[Symbol]] = [[] for _ in staff_systems]
        for symbol in noteheads:
            system_index = _nearest_staff_system_index(symbol.center[1], staff_systems)
            symbols_per_system[system_index].append(symbol)

        for staff_system, symbols in zip(staff_systems, symbols_per_system):
            notes = recognize_notes(symbols, staff_system, phase1.preprocessed_image)
            barline_xs = detect_barlines(phase1.preprocessed_image, staff_system)
            all_measures.extend(split_into_measures(notes, barline_xs))

    score = build_score(all_measures)
    if output_path:
        export_score(score, output_path)

    return Phase3Result(phase1=phase1, measures=all_measures, output_path=output_path)


@dataclass
class Phase4Result:
    phase1: Phase1Result
    measures: list[list[RecognizedChord]]
    output_path: str | None


def run_phase4(
    image_path: str,
    output_path: str | None = None,
    chord_x_tolerance_ratio: float = 0.5,
) -> Phase4Result:
    """Run Phases 1-3, additionally grouping simultaneous noteheads into chords.

    Multi-voice separation (independent rhythmic lines sharing a staff) is
    not supported: all noteheads clustered at the same x-position are merged
    into one chord regardless of intended voice.
    """
    phase1 = run_phase1(image_path)
    staff_systems = group_into_staff_systems(phase1.staff_line_rows)

    all_measures: list[list[RecognizedChord]] = []
    if staff_systems:
        staff_spacing = _average_line_spacing(staff_systems[0])
        noteheads = detect_noteheads(phase1.staff_free_image, expected_diameter=staff_spacing)

        symbols_per_system: list[list[Symbol]] = [[] for _ in staff_systems]
        for symbol in noteheads:
            system_index = _nearest_staff_system_index(symbol.center[1], staff_systems)
            symbols_per_system[system_index].append(symbol)

        chord_x_tolerance = staff_spacing * chord_x_tolerance_ratio
        for staff_system, symbols in zip(staff_systems, symbols_per_system):
            notes = recognize_notes(symbols, staff_system, phase1.preprocessed_image)
            chords = group_into_chords(notes, chord_x_tolerance)
            barline_xs = detect_barlines(phase1.preprocessed_image, staff_system)
            all_measures.extend(split_into_measures(chords, barline_xs))

    score = build_score(all_measures)
    if output_path:
        export_score(score, output_path)

    return Phase4Result(phase1=phase1, measures=all_measures, output_path=output_path)

