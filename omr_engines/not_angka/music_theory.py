"""Music theory mappings for Indonesian Not Angka to Western staff notation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

DIVISIONS = 24  # Ticks per quarter note (divisible by 2, 3, 4, 6, 8, 12, 24)

# Pitch class (0=C .. 11=B) -> (preferred major fifths, canonical sharp/flat label)
PC_TO_FIFTHS: Dict[int, int] = {
    0: 0,
    1: -5,
    2: 2,
    3: -3,
    4: 4,
    5: -1,
    6: 6,
    7: 1,
    8: -4,
    9: 3,
    10: -2,
    11: 5,
}

FIFTHS_TO_MAJOR_LABEL: Dict[int, str] = {
    -7: "Cb",
    -6: "Gb",
    -5: "Db",
    -4: "Ab",
    -3: "Eb",
    -2: "Bb",
    -1: "F",
    0: "C",
    1: "G",
    2: "D",
    3: "A",
    4: "E",
    5: "B",
    6: "F#",
    7: "C#",
}

FIFTHS_TO_PC: Dict[int, int] = {
    -7: 11,
    -6: 6,
    -5: 1,
    -4: 8,
    -3: 3,
    -2: 10,
    -1: 5,
    0: 0,
    1: 7,
    2: 2,
    3: 9,
    4: 4,
    5: 11,
    6: 6,
    7: 1,
}

# Major diatonic scale degrees 1..7 -> (step, diatonic_alter) for every fifths in -7..+7
_STEPS = ["C", "D", "E", "F", "G", "A", "B"]
_STEP_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_MAJOR_INTERVALS = [0, 2, 4, 5, 7, 9, 11]
_FIFTHS_TO_TONIC_STEP_ALTER: Dict[int, Tuple[str, int]] = {
    -7: ("C", -1),
    -6: ("G", -1),
    -5: ("D", -1),
    -4: ("A", -1),
    -3: ("E", -1),
    -2: ("B", -1),
    -1: ("F", 0),
    0: ("C", 0),
    1: ("G", 0),
    2: ("D", 0),
    3: ("A", 0),
    4: ("E", 0),
    5: ("B", 0),
    6: ("F", 1),
    7: ("C", 1),
}


def _build_degree_scale_table() -> Dict[int, Dict[int, Tuple[str, int, int]]]:
    table: Dict[int, Dict[int, Tuple[str, int, int]]] = {}
    for fifths, (tonic_step, tonic_alter) in _FIFTHS_TO_TONIC_STEP_ALTER.items():
        tonic_idx = _STEPS.index(tonic_step)
        tonic_pc = (_STEP_SEMITONES[tonic_step] + tonic_alter) % 12
        scale: Dict[int, Tuple[str, int, int]] = {}
        for deg in range(1, 8):
            step = _STEPS[(tonic_idx + deg - 1) % 7]
            target_pc = (tonic_pc + _MAJOR_INTERVALS[deg - 1]) % 12
            raw_diff = (target_pc - _STEP_SEMITONES[step]) % 12
            if raw_diff > 6:
                raw_diff -= 12
            scale[deg] = (step, raw_diff, _MAJOR_INTERVALS[deg - 1])
        table[fifths] = scale
    return table


DEGREE_SCALE_BY_FIFTHS: Dict[int, Dict[int, Tuple[str, int, int]]] = _build_degree_scale_table()

# Normalized note-name tokens -> (fifths, tonic_pc)
_NOTE_NAME_TO_FIFTHS: Dict[str, Tuple[int, int]] = {
    "c": (0, 0),
    "do": (0, 0),
    "cis": (7, 1),
    "c#": (7, 1),
    "db": (-5, 1),
    "des": (-5, 1),
    "d": (2, 2),
    "re": (2, 2),
    "ré": (2, 2),
    "dis": (-3, 3),
    "d#": (-3, 3),
    "eb": (-3, 3),
    "es": (-3, 3),
    "mib": (-3, 3),
    "e": (4, 4),
    "mi": (4, 4),
    "f": (-1, 5),
    "fa": (-1, 5),
    "fis": (6, 6),
    "f#": (6, 6),
    "gb": (-6, 6),
    "ges": (-6, 6),
    "solb": (-6, 6),
    "g": (1, 7),
    "sol": (1, 7),
    "gis": (-4, 8),
    "g#": (-4, 8),
    "ab": (-4, 8),
    "as": (-4, 8),
    "lab": (-4, 8),
    "a": (3, 9),
    "la": (3, 9),
    "ais": (-2, 10),
    "a#": (-2, 10),
    "bb": (-2, 10),
    "bes": (-2, 10),
    "sib": (-2, 10),
    "b": (5, 11),
    "si": (5, 11),
    "cb": (-7, 11),
    "ces": (-7, 11),
}

# Minor tonic name -> relative major fifths
_MINOR_NAME_TO_MAJOR_FIFTHS: Dict[str, int] = {
    "a": 0,
    "la": 0,
    "e": 1,
    "mi": 1,
    "b": 2,
    "si": 2,
    "f#": 3,
    "fis": 3,
    "c#": 4,
    "cis": 4,
    "g#": 5,
    "gis": 5,
    "d#": 6,
    "dis": 6,
    "eb": -6,
    "es": -6,
    "a#": 7,
    "ais": 7,
    "bb": -5,
    "bes": -5,
    "d": -1,
    "re": -1,
    "ré": -1,
    "g": -2,
    "sol": -2,
    "c": -3,
    "do": -3,
    "f": -4,
    "fa": -4,
    "ab": -7,
    "as": -7,
}


@dataclass(frozen=True)
class KeyInfo:
    tonic_pc: int
    fifths: int
    mode: str
    canonical_key: str
    base_midi: int


@dataclass(frozen=True)
class Pitch:
    step: str
    alter: int
    octave: int
    midi: int


@dataclass(frozen=True)
class TimeSignature:
    beats: int
    beat_type: int
    beat_ticks: int
    measure_ticks: int
    canonical: str


def _normalize_note_token(token: str) -> str:
    t = token.strip().lower()
    t = t.replace("♭", "b").replace("♯", "#")
    t = t.replace("minor", "").replace("mineur", "").replace("mayor", "").replace("major", "")
    t = re.sub(r"[^a-z#é]", "", t)
    return t


def parse_key_signature(key_str: str, mode_override: Optional[str] = None) -> KeyInfo:
    """Parse Indonesian/Western Not Angka key declarations like '1 = G', 'Do = Es', '6 = E'."""
    raw = (key_str or "1 = C").strip()
    raw_lower = raw.lower()

    detected_mode = "major"
    if any(w in raw_lower for w in ("minor", "mineur", "mol", "moll")):
        detected_mode = "minor"
    elif re.search(r"(^|\s)(6|l[aáà])\s*=", raw_lower):
        detected_mode = "minor"

    if mode_override:
        ov = mode_override.strip().lower()
        if ov in ("minor", "mineur"):
            detected_mode = "minor"
        elif ov in ("major", "majeur", "mayor"):
            detected_mode = "major"

    # Handle relative notation like "1 = G (rel. E minor)" -> prioritize left side before '('
    head = raw.split("(", 1)[0].strip()

    # Check explicit "6 = X" or "La = X"
    m_minor = re.match(r"^\s*(?:6|l[aáà])\s*=\s*(.+)$", head, flags=re.IGNORECASE)
    if m_minor:
        note_tok = _normalize_note_token(m_minor.group(1))
        fifths = _MINOR_NAME_TO_MAJOR_FIFTHS.get(note_tok)
        if fifths is None:
            # Fallback via major note + 3 semitones
            pair = _NOTE_NAME_TO_FIFTHS.get(note_tok, (0, 0))
            rel_major_pc = (pair[1] + 3) % 12
            fifths = PC_TO_FIFTHS[rel_major_pc]
        tonic_pc = FIFTHS_TO_PC[fifths]
        canonical = f"1 = {FIFTHS_TO_MAJOR_LABEL[fifths]}"
        base_midi = (48 + tonic_pc) if tonic_pc >= 8 else (60 + tonic_pc)
        return KeyInfo(tonic_pc=tonic_pc, fifths=fifths, mode="minor", canonical_key=canonical, base_midi=base_midi)

    # Check "1 = X" or "Do = X" / "Dó = X" or bare note "G" / "Eb"
    m_major = re.match(r"^\s*(?:1|d[oóò])?\s*=?\s*([A-Za-zéÉ#♭♯]+(?:\s*(?:minor|mineur|major|mayor))?)", head, flags=re.IGNORECASE)
    note_tok = _normalize_note_token(m_major.group(1)) if m_major else ""
    if not note_tok:
        note_tok = _normalize_note_token(head)

    # Handle "G minor" (if caller wrote key="E minor" without "6 =")
    if detected_mode == "minor" and "=" not in head and note_tok in _MINOR_NAME_TO_MAJOR_FIFTHS:
        fifths = _MINOR_NAME_TO_MAJOR_FIFTHS[note_tok]
        tonic_pc = FIFTHS_TO_PC[fifths]
    else:
        pair = _NOTE_NAME_TO_FIFTHS.get(note_tok)
        if pair is None:
            # Try single-letter prefix (e.g. "Gm" or "Am")
            m_short = re.match(r"^([a-g][b#]?)(?:m|min)?$", note_tok)
            if m_short and m_short.group(1) in _NOTE_NAME_TO_FIFTHS:
                pair = _NOTE_NAME_TO_FIFTHS[m_short.group(1)]
                if note_tok.endswith("m") or note_tok.endswith("min"):
                    detected_mode = "minor"
            else:
                pair = (0, 0)
        fifths, tonic_pc = pair

    canonical = f"1 = {FIFTHS_TO_MAJOR_LABEL[fifths]}"
    base_midi = (48 + tonic_pc) if tonic_pc >= 8 else (60 + tonic_pc)
    return KeyInfo(
        tonic_pc=tonic_pc,
        fifths=fifths,
        mode=detected_mode,
        canonical_key=canonical,
        base_midi=base_midi,
    )


def not_angka_to_pitch(
    deg: int,
    alt: int,
    oct_offset: int,
    key_info: KeyInfo,
    voice: str,
    tb_octave_shift: bool = True,
) -> Pitch:
    """Convert a Not Angka degree (1..7), chromatic alteration (-1/0/+1), and octave dots to Pitch.

    Matches export_not_angka.qml:
      base_midi = 48 + tonic_pc if tonic_pc >= 8 else 60 + tonic_pc
      T and B voices in Indonesian SATB Not Angka are written +1 octave higher,
      so converting back shifts T and B down by 12 semitones when tb_octave_shift=True.
    """
    if deg < 1 or deg > 7:
        raise ValueError(f"Not Angka degree must be 1..7, got {deg}")

    scale = DEGREE_SCALE_BY_FIFTHS[key_info.fifths]
    step, diatonic_alter, semitone_in_major = scale[deg]
    total_alter = diatonic_alter + alt

    voice_norm = voice.strip().upper()
    voice_shift = -12 if (tb_octave_shift and voice_norm in ("T", "B")) else 0

    midi = key_info.base_midi + semitone_in_major + alt + (12 * oct_offset) + voice_shift

    # Compute exact written octave consistent with MusicXML (C4 = MIDI 60 => octave 4)
    # Using midi - total_alter aligns step pitch class with octave boundary cleanly
    base_step_midi = midi - total_alter
    # Step natural PC should match _STEP_SEMITONES[step]
    octave = (base_step_midi // 12) - 1

    # Enharmonic safety if double sharp/flat would exceed [-2, 2]
    if total_alter > 2 or total_alter < -2:
        pc = midi % 12
        enharmonic_steps = [
            ("C", 0), ("C", 1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
            ("F", 1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
        ]
        step, total_alter = enharmonic_steps[pc]
        octave = ((midi - total_alter) // 12) - 1

    return Pitch(step=step, alter=total_alter, octave=octave, midi=midi)


def parse_time_signature(ts_str: str) -> TimeSignature:
    """Parse time signature string and compute beat/measure ticks at DIVISIONS=24."""
    raw = (ts_str or "4/4").strip()
    if raw.upper() == "C":
        beats, beat_type = 4, 4
    elif raw in ("¢", "C|", "c|"):
        beats, beat_type = 2, 2
    else:
        m = re.search(r"(\d+)\s*/\s*(\d+)", raw)
        if not m:
            beats, beat_type = 4, 4
        else:
            beats = max(1, int(m.group(1)))
            beat_type = int(m.group(2))
            if beat_type not in (1, 2, 4, 8, 16):
                beat_type = 4

    # In Not Angka, a bare digit represents one beat unit corresponding to beat_type:
    # - x/4: 1 digit = 1 quarter = 24 ticks
    # - x/8 (6/8, 9/8, 12/8): 1 digit = 1 eighth = 12 ticks
    # - x/2 (2/2, 3/2): 1 digit = 1 half = 48 ticks
    beat_ticks = (DIVISIONS * 4) // beat_type
    measure_ticks = beats * beat_ticks
    return TimeSignature(
        beats=beats,
        beat_type=beat_type,
        beat_ticks=beat_ticks,
        measure_ticks=measure_ticks,
        canonical=f"{beats}/{beat_type}",
    )


def parse_tempo(tempo_str: str) -> Optional[int]:
    """Extract integer BPM from strings like '80', '♩ = 80', 'Moderato (88)'."""
    if not tempo_str:
        return None
    m = re.search(r"(\d{2,3})", str(tempo_str))
    if not m:
        return None
    bpm = int(m.group(1))
    if 20 <= bpm <= 300:
        return bpm
    return None
