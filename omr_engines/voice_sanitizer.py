"""Sanitize per-measure voice timelines to prevent overflowing measures and spurious rests."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from omr_engines.score_layout import extract_note_imgpos


def _elem_dur(el: ET.Element) -> int:
    if (el.tag == "note" and el.find("chord") is None) or el.tag == "forward":
        try:
            return max(0, int(el.findtext("duration") or 0))
        except ValueError:
            return 0
    return 0


def _seg_dur(items: list[ET.Element]) -> int:
    return sum(_elem_dur(el) for el in items)


def _split_voice_segments(measure_el: ET.Element) -> list[tuple[ET.Element | None, list[ET.Element]]]:
    segments: list[tuple[ET.Element | None, list[ET.Element]]] = [(None, [])]
    for child in list(measure_el):
        if child.tag == "backup":
            segments.append((child, []))
        elif child.tag in ("note", "forward"):
            segments[-1][1].append(child)
    return segments


def _drop_trailing_forwards(measure_el: ET.Element, items: list[ET.Element]) -> int:
    removed = 0
    while items and items[-1].tag == "forward":
        fwd = items.pop()
        measure_el.remove(fwd)
        removed += 1
    return removed


_DUR_TYPES: tuple[tuple[float, str, bool], ...] = (
    (4.0, "whole", False), (3.0, "half", True), (2.0, "half", False),
    (1.5, "quarter", True), (1.0, "quarter", False), (0.75, "eighth", True),
    (0.5, "eighth", False), (0.375, "16th", True), (0.25, "16th", False), (0.125, "32nd", False),
)


def _set_note_duration_type(el: ET.Element, new_dur: int, divisions: int) -> None:
    if (dur_el := el.find("duration")) is not None:
        dur_el.text = str(new_dur)
    for dot in list(el.findall("dot")):
        el.remove(dot)
    if el.tag != "note":
        return
    beats_q = new_dur / float(max(1, divisions))
    _, best_type, dotted = min(_DUR_TYPES, key=lambda item: abs(item[0] - beats_q))
    if (type_el := el.find("type")) is None:
        type_el = ET.Element("type")
        ins = next((i + 1 for i, c in enumerate(list(el)) if c.tag in ("duration", "voice")), len(el))
        el.insert(ins, type_el)
    type_el.text = best_type
    if dotted:
        el.insert(list(el).index(type_el) + 1, ET.Element("dot"))


def _trim_primary_rests(measure_el: ET.Element, items: list[ET.Element], expected: int) -> int:
    removed = 0
    while (total := _seg_dur(items)) > expected:
        excess = total - expected
        cands = [
            (i, el, _elem_dur(el))
            for i, el in enumerate(items)
            if (
                el.tag == "forward"
                or (
                    el.tag == "note"
                    and el.find("chord") is None
                    and (r_el := el.find("rest")) is not None
                    and r_el.get("measure") != "yes"
                )
            )
            and 0 < _elem_dur(el) <= excess + max(1, expected // 4)
        ]
        if not cands:
            break
        idx, target, d = min(cands, key=lambda c: (0 if c[1].tag == "forward" else 1, abs(c[2] - excess), -c[0]))
        if target.tag == "forward" and d > excess:
            if (dur_el := target.find("duration")) is not None:
                dur_el.text = str(d - excess)
        else:
            measure_el.remove(target)
            items.pop(idx)
        removed += 1
    return removed


def _clip_voice_overflow(measure_el: ET.Element, items: list[ET.Element], expected: int, divisions: int) -> int:
    fixes = 0
    while (total := _seg_dur(items)) > expected and items:
        excess = total - expected
        last_idx = next((i for i in range(len(items) - 1, -1, -1) if items[i].tag == "forward" or items[i].find("chord") is None), None)
        if last_idx is None:
            break
        anchor = items[last_idx]
        d = _elem_dur(anchor)
        group = items[last_idx:]
        if d <= excess or d <= 0:
            for el in group:
                measure_el.remove(el)
            del items[last_idx:]
            fixes += 1
            if d == 0:
                break
        else:
            for el in group:
                _set_note_duration_type(el, d - excess, divisions)
            fixes += 1
            break
    return fixes


def _align_underfilled_secondary_voice(
    measure_el: ET.Element, prim_items: list[ET.Element], sec_items: list[ET.Element], expected: int
) -> int:
    sec_dur = _seg_dur(sec_items)
    if sec_dur <= 0 or sec_dur >= expected or not sec_items:
        return 0
    first_sec = sec_items[0]
    if first_sec.tag != "note" or first_sec.find("rest") is not None:
        return 0
    if (p2 := extract_note_imgpos(first_sec)) is None:
        return 0
    v1_onsets: list[tuple[int, float]] = []
    t = 0
    for el in prim_items:
        if el.tag == "note" and el.find("chord") is None:
            if (p1 := extract_note_imgpos(el)) is not None:
                v1_onsets.append((t, p1[0]))
            t += _elem_dur(el)
        elif el.tag == "forward":
            t += _elem_dur(el)
    x1_0 = next((x for onset, x in v1_onsets if onset == 0), None)
    cands = [(onset, x) for onset, x in v1_onsets if onset > 0 and onset + sec_dur <= expected]
    if x1_0 is None or not cands:
        return 0
    best_t, best_x = min(cands, key=lambda pair: abs(p2[0] - pair[1]))
    if abs(p2[0] - best_x) <= 80.0 and abs(p2[0] - best_x) + 60.0 < abs(p2[0] - x1_0):
        fwd = ET.Element("forward")
        ET.SubElement(fwd, "duration").text = str(best_t)
        measure_el.insert(list(measure_el).index(first_sec), fwd)
        sec_items.insert(0, fwd)
        return 1
    return 0


def _read_div_time(measure_el: ET.Element, div: int, beats: int, bt: int) -> tuple[int, int, int]:
    if (d := measure_el.findtext("./attributes/divisions")) and d.isdigit():
        div = max(1, int(d))
    if (b := measure_el.findtext("./attributes/time/beats")) and b.isdigit():
        beats = max(1, int(b))
    if (t := measure_el.findtext("./attributes/time/beat-type")) and t.isdigit():
        bt = max(1, int(t))
    return div, beats, bt


def sanitize_measure_voices(root: ET.Element) -> int:
    """Clean rest-only voices, trailing forwards, excess rests, and voice alignment/overflow."""
    fixes = 0
    for part in root.findall("part"):
        divisions, beats, beat_type = 1, 4, 4
        for measure_el in part.findall("measure"):
            divisions, beats, beat_type = _read_div_time(measure_el, divisions, beats, beat_type)
            expected = max(1, int(round(divisions * beats * 4.0 / beat_type)))
            skip_trim = measure_el.get("implicit") == "yes" or measure_el.find("./note/rest[@measure='yes']") is not None

            raw_segs = _split_voice_segments(measure_el)
            kept: list[tuple[ET.Element | None, list[ET.Element]]] = []
            for idx, (b_el, items) in enumerate(raw_segs):
                if idx > 0:
                    has_pitch = any(c.tag == "note" and c.find("rest") is None for c in items)
                    voices = {(c.findtext("voice") or "").strip() for c in items if c.tag == "note" and c.findtext("voice")}
                    if not has_pitch and "1" not in voices:
                        for el in items:
                            measure_el.remove(el)
                        if b_el is not None:
                            measure_el.remove(b_el)
                        fixes += 1
                        continue
                fixes += _drop_trailing_forwards(measure_el, items)
                if idx > 0 and not items:
                    if b_el is not None:
                        measure_el.remove(b_el)
                    fixes += 1
                    continue
                kept.append((b_el, items))

            if not kept:
                continue
            if not skip_trim:
                fixes += _trim_primary_rests(measure_el, kept[0][1], expected)
                if _seg_dur(kept[0][1]) > expected:
                    fixes += _clip_voice_overflow(measure_el, kept[0][1], expected, divisions)
                if _seg_dur(kept[0][1]) <= expected:
                    for _, sec_items in kept[1:]:
                        sec_dur = _seg_dur(sec_items)
                        if sec_dur > expected:
                            fixes += _clip_voice_overflow(measure_el, sec_items, expected, divisions)
                        elif 0 < sec_dur < expected:
                            fixes += _align_underfilled_secondary_voice(measure_el, kept[0][1], sec_items, expected)

            for idx in range(1, len(kept)):
                b_el = kept[idx][0]
                if b_el is not None and (dur_el := b_el.find("duration")) is not None:
                    prev_dur = _seg_dur(kept[idx - 1][1])
                    target_b = min(expected, prev_dur) if (not skip_trim and prev_dur > 0) else prev_dur
                    if target_b > 0 and dur_el.text != str(target_b):
                        dur_el.text = str(target_b)
                        fixes += 1
    fixes += equalize_part_measures(root)
    return fixes


def equalize_part_measures(root: ET.Element) -> int:
    """Pad shorter <part> elements with whole-measure rests so all parts share equal length."""
    parts = root.findall("part")
    if len(parts) < 2:
        return 0
    ref_ms = max((p.findall("measure") for p in parts), key=len)
    max_m, added = len(ref_ms), 0
    for p in parts:
        ms = p.findall("measure")
        if len(ms) >= max_m:
            continue
        div, beats, bt = 1, 4, 4
        for m in ms:
            div, beats, bt = _read_div_time(m, div, beats, bt)
        for idx in range(len(ms), max_m):
            m_el = ET.SubElement(p, "measure", number=str(idx + 1))
            if (ref_t := ref_ms[idx].find("./attributes/time")) is not None:
                ET.SubElement(m_el, "attributes").append(ET.fromstring(ET.tostring(ref_t)))
                _, beats, bt = _read_div_time(m_el, div, beats, bt)
            n = ET.SubElement(m_el, "note")
            ET.SubElement(n, "rest", measure="yes")
            ET.SubElement(n, "duration").text = str(max(1, int(round(div * beats * 4.0 / bt))))
            ET.SubElement(n, "voice").text = "1"
            added += 1
    return added
