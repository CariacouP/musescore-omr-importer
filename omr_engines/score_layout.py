"""Score layout classification: instrument/voice naming, rehearsal marks, and expressions."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from omr_engines.harmony_parser import (
    build_harmony_element,
    insert_harmony_before_note,
    parse_chord_symbol,
)
from omr_engines.homr_geometry import MeasureBox, PageGeometry, StaffBox
from omr_engines.musicxml_credits import group_text_lines, join_line_text
from omr_engines.text_ocr import TextBox

_IMGPOS_RE = re.compile(r"imgpos:\s*([-\d.]+)\s*,\s*([-\d.]+)")


def extract_note_imgpos(note_el: ET.Element) -> tuple[float, float] | None:
    """Extract (x, y) pixel coordinates from homr's <!-- imgpos: x, y --> comment."""
    for child in note_el:
        if child.tag is ET.Comment and child.text:
            m = _IMGPOS_RE.search(child.text)
            if m:
                return float(m.group(1)), float(m.group(2))
    return None


def attacked_notes_in_measure(measure_el: ET.Element) -> list[ET.Element]:
    """Collect attacked primary-voice notes, skipping secondary voices, rests, chords, ties, closed slurs."""
    notes = measure_el.findall("note")
    voices = [(n.findtext("voice") or "").strip() for n in notes if (n.findtext("voice") or "").strip()]
    primary_voice = "1" if "1" in voices else (voices[0] if voices else None)
    primary_notes = [
        n for n in notes
        if (primary_voice is None or not (n.findtext("voice") or "").strip() or (n.findtext("voice") or "").strip() == primary_voice)
        and n.find("rest") is None and n.find("chord") is None
    ]
    slurs_per_note = [
        {s.get("type") for s in notations.findall("slur")} if (notations := n.find("notations")) is not None else set()
        for n in primary_notes
    ]
    attacked: list[ET.Element] = []
    in_slur = False
    for idx, note in enumerate(primary_notes):
        ties = {t.get("type") for t in note.findall("tie")}
        if (notations := note.find("notations")) is not None:
            ties.update(t.get("type") for t in notations.findall("tied"))
        slur_types = slurs_per_note[idx]
        if not ("stop" in ties and "start" not in ties) and not (in_slur and "start" not in slur_types):
            attacked.append(note)
        closes_later = any("stop" in slurs_per_note[k] for k in range(idx + 1, len(primary_notes)))
        start_valid = "start" in slur_types and closes_later
        in_slur = (in_slur or start_valid) and "stop" not in slur_types
    return attacked

INSTRUMENT_KEYWORDS: frozenset[str] = frozenset({
    "piano", "pno", "pno.", "klavier", "organ", "orgue", "org", "org.",
    "pedale", "pédale", "pedal", "ped", "ped.", "man", "man.", "recit", "récit",
    "g.o", "g.o.", "positif", "violon", "violin", "vln", "vn", "viola", "alto-v",
    "vla", "cello", "violoncelle", "vc", "vlc", "contrabass", "contrebasse",
    "double bass", "cb", "strings", "cordes", "flute", "flûte", "fl", "piccolo",
    "oboe", "hautbois", "ob", "clarinet", "clarinette", "cl", "bassoon", "basson",
    "fg", "bsn", "horn", "cor", "hn", "trumpet", "trompette", "tpt", "trp",
    "trombone", "tbn", "tuba", "timpani", "timbales", "harp", "harpe",
    "guitar", "guitare", "gtr", "percussion", "perc", "orchestra", "orchestre",
    "synth", "accompagnement", "acc", "acc.",
})

VOCAL_KEYWORDS: frozenset[str] = frozenset({
    "soprano", "sop", "sop.", "alto", "mezzo", "tenor", "ténor", "baritone",
    "baryton", "bass", "basse", "choir", "chœur", "choeur", "voice", "voix",
    "s", "a", "t", "b", "s.", "a.", "t.", "b.", "sa", "tb", "satb",
})

EXPRESSION_RE = re.compile(
    r"^(p{1,3}|f{1,3}|mp|mf|sfz?|fp|cresc\.?|dim\.?|decresc\.?|rit\.?|rall\.?|"
    r"accel\.?|a tempo|allarg\.?|morendo|espress\.?|espressivo|dolce|legato|"
    r"stacc\.?|ten\.?|sost\.?|ped\.?|pizz\.?|arco|div\.?|unis\.?|a2|a\s*2|"
    r"solo|tutti|récit|recit|g\.o\.?|pos\.?|man\.?|8'|4'|16'|allegro|andante|"
    r"adagio|largo|moderato|presto|vivace|lento|maestoso|cantabile)$",
    re.IGNORECASE,
)

_REHEARSAL_RE = re.compile(r"^(?:\[([A-Z0-9]{1,2})\]|([A-HJ-Z]))$")

DYNAMIC_TAGS: frozenset[str] = frozenset({
    "pppppp", "ppppp", "pppp", "ppp", "pp", "p", "mp", "mf", "pf",
    "f", "ff", "fff", "ffff", "fffff", "ffffff", "fp", "fz",
    "sf", "sfp", "sfpp", "sfz", "sfzp", "sfzz", "rf", "rfz",
})


def is_dynamic_token(text: str) -> str | None:
    """Return normalized MusicXML <dynamics> tag name when text is a dynamic marking."""
    low = text.strip().lower()
    return low if low in DYNAMIC_TAGS else None


def is_expression_marking(text: str) -> bool:
    """Return True when token is a known dynamic, tempo, organ, or orchestral technique."""
    return bool(EXPRESSION_RE.match(text.strip()))


def is_rehearsal_mark(text: str) -> str | None:
    """Return normalized rehearsal label if text looks like a rehearsal mark (e.g. [A], B)."""
    m = _REHEARSAL_RE.match(text.strip())
    if not m:
        return None
    return m.group(1) or m.group(2)


def _classify_label_role(label: str) -> str:
    tokens = [t.strip(".,:;()[]").lower() for t in label.split() if t.strip(".,:;()[]")]
    if any(t in INSTRUMENT_KEYWORDS for t in tokens):
        return "instrument"
    if any(t in VOCAL_KEYWORDS for t in tokens):
        return "vocal"
    if any(t.startswith(("viol", "piano", "org", "flut", "flût", "tromp", "clar")) for t in tokens):
        return "instrument"
    return "unknown"


def _match_staff_for_margin_line(line_cy: float, staffs: list[StaffBox]) -> StaffBox | None:
    if not staffs:
        return None
    best = min(staffs, key=lambda s: abs(line_cy - (s.min_y + s.max_y) / 2.0))
    span = max(60.0, (best.max_y - best.min_y) * 2.2)
    if abs(line_cy - (best.min_y + best.max_y) / 2.0) <= span:
        return best
    return None


def apply_instrument_labels(
    root: ET.Element, geom: PageGeometry, boxes: list[TextBox]
) -> tuple[set[int], int]:
    """Detect left-margin part names on page 0 and return (instrumental_parts, updated_count)."""
    score_parts = root.findall("./part-list/score-part")
    xml_parts = root.findall("part")
    instrumental: set[int] = set()
    for p_idx, st in enumerate(geom.staffs):
        if st.is_grand_staff:
            instrumental.add(st.part_index)
    for p_idx, p_el in enumerate(xml_parts):
        staves_txt = p_el.findtext("./measure[1]/attributes/staves")
        if staves_txt and staves_txt.isdigit() and int(staves_txt) >= 2:
            instrumental.add(p_idx)
        pname = (score_parts[p_idx].findtext("part-name") or "") if p_idx < len(score_parts) else ""
        if _classify_label_role(pname) == "instrument":
            instrumental.add(p_idx)

    if geom.page_index != 0 or not geom.staffs or not score_parts:
        return instrumental, 0

    first_sys = [s for s in geom.staffs if s.system_index == 0] or list(geom.staffs)
    min_x = min(s.min_x for s in first_sys)
    top_y = min(s.min_y for s in first_sys) - max(30.0, first_sys[0].unit_size * 2.0)
    bot_y = max(s.max_y for s in first_sys) + max(30.0, first_sys[-1].unit_size * 2.0)
    margin_boxes = [
        b for b in boxes
        if b.confidence >= 0.35
        and b.x1 <= min_x + first_sys[0].unit_size
        and top_y <= b.cy <= bot_y
        and any(ch.isalpha() for ch in b.text)
    ]

    named = 0
    by_part: dict[int, list[str]] = {}
    for line in group_text_lines(margin_boxes, min_tol=12.0):
        phrase = join_line_text(line)
        if not phrase:
            continue
        cy = sum(b.cy for b in line) / len(line)
        st = _match_staff_for_margin_line(cy, first_sys)
        if st is None or st.part_index >= len(score_parts):
            continue
        by_part.setdefault(st.part_index, []).append(phrase)

    for p_idx, phrases in by_part.items():
        label = " / ".join(phrases) if len(phrases) > 1 and all(len(p) <= 2 for p in phrases) else " ".join(phrases)
        sp = score_parts[p_idx]
        pn = sp.find("part-name")
        if pn is None:
            pn = ET.SubElement(sp, "part-name")
        pn.text = label
        named += 1
        if _classify_label_role(label) == "instrument":
            instrumental.add(p_idx)
        elif _classify_label_role(label) == "vocal" and not any(
            s.part_index == p_idx and s.is_grand_staff for s in geom.staffs
        ):
            instrumental.discard(p_idx)
    return instrumental, named


def emit_direction_line(
    measure_el: ET.Element,
    line: list[TextBox],
    placement: str,
    p_idx: int,
    m_box: MeasureBox | None,
    note_xs: list[float | None],
) -> tuple[int, int]:
    """Emit chord harmonies, dynamics, rehearsal marks, or expression/handwritten directions."""
    if placement == "above" and len(line) > 1 and is_rehearsal_mark(line[0].text) and (line[1].x0 - line[0].x1) > max(40.0, line[0].height * 2.0):
        d1, h1 = emit_direction_line(measure_el, [line[0]], placement, p_idx, m_box, note_xs)
        d2, h2 = emit_direction_line(measure_el, line[1:], placement, p_idx, m_box, note_xs)
        return d1 + d2, h1 + h2

    xr = (m_box.x0, m_box.x1) if m_box is not None else None
    dyn_boxes = [b for b in line if is_dynamic_token(b.text) is not None]
    if dyn_boxes:
        for box in dyn_boxes:
            if (dyn := is_dynamic_token(box.text)) is not None:
                d_el = ET.Element("direction", placement=placement)
                ET.SubElement(ET.SubElement(ET.SubElement(d_el, "direction-type"), "dynamics"), dyn)
                insert_harmony_before_note(measure_el, box.cx, d_el, note_xs, xr)
        rest = [b for b in line if is_dynamic_token(b.text) is None]
        if not rest:
            return len(dyn_boxes), 0
        d_rest, h_rest = emit_direction_line(measure_el, rest, placement, p_idx, m_box, note_xs)
        return len(dyn_boxes) + d_rest, h_rest

    if placement == "above":
        allow_a = len(line) > 1 and any(parse_chord_symbol(b.text) is not None for b in line)
        parsed = [parse_chord_symbol(b.text, allow_bare_a=allow_a) for b in line]
        if parsed and all(c is not None for c in parsed):
            for box, chord in zip(line, parsed):
                if chord is not None:
                    insert_harmony_before_note(measure_el, box.cx, build_harmony_element(chord), note_xs, xr)
            return 0, len(parsed)
        if len(line) == 1 and p_idx == 0 and (reh := is_rehearsal_mark(line[0].text)) is not None:
            d_el = ET.Element("direction", placement="above")
            ET.SubElement(ET.SubElement(d_el, "direction-type"), "rehearsal").text = reh
            measure_el.insert(0, d_el)
            return 1, 0

    phrase = join_line_text(line)
    if not phrase:
        return 0, 0
    attrs = {"font-style": "italic"} if any(b.source == "ocr" and b.confidence < 0.78 for b in line) else {}
    d_el = ET.Element("direction", placement=placement)
    ET.SubElement(ET.SubElement(d_el, "direction-type"), "words", **attrs).text = phrase
    measure_el.insert(0, d_el)
    return 1, 0
