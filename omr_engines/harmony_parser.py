"""Chord symbol parser and MusicXML <harmony> element builder."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any
import xml.etree.ElementTree as ET

_SOLFEGE_TO_STEP: dict[str, str] = {
    "do": "C",
    "ré": "D",
    "re": "D",
    "mi": "E",
    "fa": "F",
    "sol": "G",
    "la": "A",
    "si": "B",
}

_KIND_MAP: list[tuple[str, str]] = [
    ("m7b5", "half-diminished"),
    ("m7-5", "half-diminished"),
    ("ø7", "half-diminished"),
    ("ø", "half-diminished"),
    ("maj9", "major-ninth"),
    ("M9", "major-ninth"),
    ("Δ9", "major-ninth"),
    ("maj7", "major-seventh"),
    ("M7", "major-seventh"),
    ("Δ7", "major-seventh"),
    ("Δ", "major-seventh"),
    ("dim7", "diminished-seventh"),
    ("°7", "diminished-seventh"),
    ("dim", "diminished"),
    ("°", "diminished"),
    ("aug", "augmented"),
    ("+", "augmented"),
    ("sus4", "suspended-fourth"),
    ("sus2", "suspended-second"),
    ("sus", "suspended-fourth"),
    ("m9", "minor-ninth"),
    ("min9", "minor-ninth"),
    ("m7", "minor-seventh"),
    ("min7", "minor-seventh"),
    ("-7", "minor-seventh"),
    ("m6", "minor-sixth"),
    ("min6", "minor-sixth"),
    ("m", "minor"),
    ("min", "minor"),
    ("add9", "major"),
    ("13", "dominant-13th"),
    ("11", "dominant-11th"),
    ("9", "dominant-ninth"),
    ("7", "dominant"),
    ("6", "major-sixth"),
    ("5", "power"),
    ("", "major"),
]

_ROOT_RE = re.compile(
    r"^(Do|Ré|Re|Mi|Fa|Sol|La|Si|[A-G])([#♯b♭]?)(.*)$"
)
_BASS_RE = re.compile(r"^(Do|Ré|Re|Mi|Fa|Sol|La|Si|[A-G])([#♯b♭]?)$")
_VALID_QUAL_RE = re.compile(
    r"^(?:maj9|maj7|M9|M7|Δ9|Δ7|Δ|m7b5|m7-5|ø7|ø|dim7|°7|dim|°|aug|\+|"
    r"sus4|sus2|sus|min9|min7|min6|min|m9|m7|m6|m|-7|add9|13|11|9|7|6|5|)$"
)


@dataclass(frozen=True)
class ParsedChord:
    """Normalized chord symbol ready for MusicXML <harmony> serialization."""

    root_step: str
    root_alter: int
    kind: str
    kind_text: str
    bass_step: str | None = None
    bass_alter: int = 0


def _parse_alter(acc: str) -> int:
    if acc in ("#", "♯"):
        return 1
    if acc in ("b", "♭"):
        return -1
    return 0


def _normalize_step(token: str) -> str | None:
    if len(token) == 1 and "A" <= token <= "G":
        return token
    return _SOLFEGE_TO_STEP.get(token.lower())


def parse_chord_symbol(text: str, allow_bare_a: bool = False) -> ParsedChord | None:
    """Parse an international or French chord symbol (e.g. Am7, F#m7b5, G7/B, Sol7)."""
    cleaned = text.strip()
    if not cleaned or len(cleaned) > 14:
        return None
    bass_step: str | None = None
    bass_alter = 0
    has_slash = "/" in cleaned
    main_part = cleaned
    if has_slash:
        parts = cleaned.split("/", 1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            return None
        main_part, bass_part = parts
        bm = _BASS_RE.match(bass_part)
        if not bm:
            return None
        bass_step = _normalize_step(bm.group(1))
        if bass_step is None:
            return None
        bass_alter = _parse_alter(bm.group(2))

    m = _ROOT_RE.match(main_part)
    if not m:
        return None
    raw_root, raw_acc, raw_qual = m.group(1), m.group(2), m.group(3)
    step = _normalize_step(raw_root)
    if step is None or not _VALID_QUAL_RE.match(raw_qual):
        return None

    is_solfege = len(raw_root) > 1
    is_bare = not raw_acc and not raw_qual and not has_slash
    if is_bare and ((raw_root == "A" and not allow_bare_a) or is_solfege):
        return None

    kind = next((k for prefix, k in _KIND_MAP if raw_qual == prefix), "major")
    return ParsedChord(
        root_step=step,
        root_alter=_parse_alter(raw_acc),
        kind=kind,
        kind_text=raw_qual,
        bass_step=bass_step,
        bass_alter=bass_alter,
    )


def build_harmony_element(chord: ParsedChord) -> ET.Element:
    """Build a MusicXML <harmony> element."""
    harmony = ET.Element("harmony")
    root_el = ET.SubElement(harmony, "root")
    ET.SubElement(root_el, "root-step").text = chord.root_step
    if chord.root_alter:
        ET.SubElement(root_el, "root-alter").text = str(chord.root_alter)
    kind_el = ET.SubElement(harmony, "kind", text=chord.kind_text)
    kind_el.text = chord.kind
    if chord.bass_step:
        bass_el = ET.SubElement(harmony, "bass")
        ET.SubElement(bass_el, "bass-step").text = chord.bass_step
        if chord.bass_alter:
            ET.SubElement(bass_el, "bass-alter").text = str(chord.bass_alter)
    return harmony


def insert_harmony_before_note(
    measure_el: ET.Element,
    cx: float,
    chord_el: ET.Element,
    note_xs: list[float | None],
    x_range: tuple[float, float] | None = None,
) -> None:
    """Insert <harmony> directly before the closest non-chord <note> in x."""
    notes = [n for n in measure_el.findall("note") if n.find("chord") is None]
    if not notes:
        measure_el.insert(0, chord_el)
        return
    if any(x is None for x in note_xs) and x_range is not None:
        n = len(notes)
        x0, x1 = x_range
        note_xs = [x0 + ((i + 0.5) / n) * max(1.0, x1 - x0) for i in range(n)]
    target = min(
        zip(notes, note_xs),
        key=lambda pair: abs((pair[1] if pair[1] is not None else 0.0) - cx),
    )[0]
    measure_el.insert(list(measure_el).index(target), chord_el)


def resolve_measure_by_imgpos(
    xml_ms: list[ET.Element],
    part_staffs: list[Any],
    sys_idx: int,
    cx: float,
    imgpos_fn: Any,
    all_page_ms: list[list[ET.Element]] | None = None,
    all_staffs: list[Any] | None = None,
) -> ET.Element | None:
    """Find the exact XML <measure> on (part, sys_idx) containing the closest note in x."""
    if not part_staffs:
        return None
    best: tuple[float, int] | None = None
    sources = (
        [(p_ms, [s for s in all_staffs if s.part_index == pi]) for pi, p_ms in enumerate(all_page_ms)]
        if (all_page_ms and all_staffs)
        else [(xml_ms, part_staffs)]
    )
    for prefer_pitched in (True, False):
        for p_ms, p_staffs in sources:
            if not p_staffs:
                continue
            for m_idx, m_el in enumerate(p_ms):
                if m_idx >= len(xml_ms):
                    break
                for n_el in m_el.findall("note"):
                    if n_el.find("chord") is not None:
                        continue
                    if prefer_pitched and n_el.find("rest") is not None:
                        continue
                    pos = imgpos_fn(n_el)
                    if pos is None:
                        continue
                    st = min(p_staffs, key=lambda s: abs(pos[1] - (s.min_y + s.max_y) / 2.0))
                    if st.system_index != sys_idx:
                        continue
                    dist = abs(pos[0] - cx)
                    if best is None or dist < best[0]:
                        best = (dist, m_idx)
        if best is not None:
            return xml_ms[best[1]]
    return None


def clear_existing_dynamics(parts: list[ET.Element], offsets: list[int], p_counts: dict[int, int]) -> None:
    """Remove pre-existing OMR <dynamics> before injecting exact PDF dynamics."""
    for p_i, p_el in enumerate(parts):
        for m_el in p_el.findall("measure")[offsets[p_i] : offsets[p_i] + p_counts[p_i]]:
            for d_el in list(m_el.findall("direction")):
                if d_el.find("./direction-type/dynamics") is not None:
                    m_el.remove(d_el)
