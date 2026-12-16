"""Volta (1st/2nd ending) detection and cross-part barline synchronization."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from omr_engines.harmony_parser import resolve_measure_by_imgpos
from omr_engines.homr_geometry import MeasureBox, PageGeometry, StaffBox
from omr_engines.score_layout import extract_note_imgpos
from omr_engines.text_tokens import TextBox

VOLTA_RE = re.compile(r"^([1-9](?:\s*[\.,\-–]\s*[1-9])*)\.$")


def _normalize_volta_num(text: str) -> str | None:
    m = VOLTA_RE.match(text.strip())
    if not m:
        return None
    nums = re.findall(r"[1-9]", m.group(1))
    return ", ".join(nums) if nums else None


def _get_or_create_barline(measure_el: ET.Element, location: str) -> ET.Element:
    for bl in measure_el.findall("barline"):
        if (bl.get("location") or "right") == location:
            return bl
    bl = ET.Element("barline", location=location)
    if location == "left":
        measure_el.insert(0, bl)
    else:
        measure_el.append(bl)
    return bl


def _set_ending(measure_el: ET.Element, location: str, number: str, ending_type: str) -> None:
    bl = _get_or_create_barline(measure_el, location)
    for old in list(bl.findall("ending")):
        bl.remove(old)
    ending_el = ET.Element("ending", number=number, type=ending_type)
    repeat_idx = next((i for i, child in enumerate(bl) if child.tag == "repeat"), None)
    if repeat_idx is None:
        bl.append(ending_el)
    else:
        bl.insert(repeat_idx, ending_el)


def _set_repeat(measure_el: ET.Element, location: str, direction: str) -> bool:
    bl = _get_or_create_barline(measure_el, location)
    if any(r.get("direction") == direction for r in bl.findall("repeat")):
        return False
    bl.append(ET.Element("repeat", direction=direction))
    return True


def _resolve_measure_idx(
    box: TextBox,
    staff: StaffBox,
    part0_page_ms: list[ET.Element],
    part0_staffs: list[StaffBox],
    measures: tuple[MeasureBox, ...],
    page_offset: int,
) -> int | None:
    m_el = resolve_measure_by_imgpos(part0_page_ms, part0_staffs, staff.system_index, box.cx, extract_note_imgpos)
    if m_el is not None:
        return page_offset + part0_page_ms.index(m_el)
    cands = [m for m in measures if m.part_index == 0 and m.system_index == staff.system_index]
    cands = cands or [m for m in measures if m.system_index == staff.system_index]
    if not cands:
        return None
    mb = next((m for m in cands if m.x0 <= box.cx <= m.x1), None) or min(
        cands, key=lambda m: min(abs(box.cx - m.x0), abs(box.cx - m.x1))
    )
    return page_offset + mb.measure_index if mb.measure_index < len(part0_page_ms) else None


def detect_volta_markers(
    geom: PageGeometry,
    boxes: list[TextBox],
    part0_page_ms: list[ET.Element],
    page_offset: int,
) -> list[tuple[int, int, str]]:
    """Detect volta markers (1., 2., etc.) above staves as (sys_idx, global_m_idx, num)."""
    if not geom.staffs or not part0_page_ms:
        return []
    staffs = sorted(geom.staffs, key=lambda s: (s.min_y, s.part_index))
    part0_staffs = [s for s in staffs if s.part_index == 0] or staffs
    min_staff_x = min(s.min_x for s in staffs)
    seen: dict[tuple[int, int], str] = {}
    for box in boxes:
        num = _normalize_volta_num(box.text)
        if num is None or box.confidence < 0.35 or box.x0 <= min_staff_x + 40.0:
            continue
        st_below = min((s for s in staffs if s.min_y > box.cy), key=lambda s: s.min_y - box.cy, default=None)
        if st_below is None or (st_below.min_y - box.cy) > max(140.0, st_below.unit_size * 10.0):
            continue
        g_idx = _resolve_measure_idx(box, st_below, part0_page_ms, part0_staffs, geom.measures, page_offset)
        if g_idx is not None:
            seen.setdefault((geom.page_index * 1000 + st_below.system_index, g_idx), num)
    return [(sys_idx, g_idx, num) for (sys_idx, g_idx), num in sorted(seen.items())]


def _has_nearby_backward_repeat(parts: list[ET.Element], m_idx: int) -> bool:
    for part in parts:
        ms = part.findall("measure")
        for k in range(max(0, m_idx - 1), min(len(ms), m_idx + 3)):
            if any(r.get("direction") == "backward" for r in ms[k].findall("./barline/repeat")):
                return True
    return False


def apply_volta_endings(parts: list[ET.Element], volta_markers: list[tuple[int, int, str]]) -> int:
    """Replace mismatched OMR endings and apply synchronized volta brackets across all parts."""
    if not parts or not volta_markers:
        return 0
    by_sys: dict[int, list[tuple[int, str]]] = {}
    for sys_idx, g_idx, num in volta_markers:
        by_sys.setdefault(sys_idx, []).append((g_idx, num))

    applied = 0
    for sys_markers in by_sys.values():
        markers = sorted(sys_markers, key=lambda item: item[0])
        if len({num for _, num in markers}) < 2 and not any(_has_nearby_backward_repeat(parts, g) for g, _ in markers):
            continue
        lo, hi = markers[0][0], markers[-1][0]
        for part in parts:
            ms = part.findall("measure")
            for idx in range(lo, min(len(ms), hi + 1)):
                for bl in ms[idx].findall("barline"):
                    for old in list(bl.findall("ending")):
                        bl.remove(old)
                    if not list(bl):
                        ms[idx].remove(bl)
        for i, (m_start, num) in enumerate(markers):
            is_last = i == len(markers) - 1
            m_end = m_start if is_last else max(m_start, markers[i + 1][0] - 1)
            end_type = "discontinue" if is_last else "stop"
            for part in parts:
                ms = part.findall("measure")
                if m_start < len(ms) and m_end < len(ms):
                    _set_ending(ms[m_start], "left", num, "start")
                    _set_ending(ms[m_end], "right", num, end_type)
                    applied += 1
    return applied


def sync_part_barlines(parts: list[ET.Element]) -> int:
    """Propagate repeat barlines and endings consistently across every part."""
    if len(parts) < 2:
        return 0
    all_ms = [p.findall("measure") for p in parts]
    count = min(len(ms) for ms in all_ms)
    synced = 0
    for m_idx in range(count):
        for loc, direction in (("left", "forward"), ("right", "backward")):
            if any(
                (bl.get("location") or "right") == loc and any(r.get("direction") == direction for r in bl.findall("repeat"))
                for ms in all_ms for bl in ms[m_idx].findall("barline")
            ):
                for ms in all_ms:
                    if _set_repeat(ms[m_idx], loc, direction):
                        synced += 1
        for loc in ("left", "right"):
            src_end = next(
                (
                    end_el
                    for ms in all_ms
                    for bl in ms[m_idx].findall("barline")
                    if (bl.get("location") or "right") == loc
                    for end_el in bl.findall("ending")
                ),
                None,
            )
            if src_end is not None:
                for ms in all_ms:
                    if not any(
                        (bl.get("location") or "right") == loc and bl.findall("ending")
                        for bl in ms[m_idx].findall("barline")
                    ):
                        _set_ending(ms[m_idx], loc, src_end.get("number", "1"), src_end.get("type", "stop"))
                        synced += 1
    return synced


def _scan_measure_dynamics(measure_el: ET.Element) -> tuple[list[tuple[int, str]], list[tuple[int, ET.Element]]]:
    cur = 0
    dyns: list[tuple[int, str]] = []
    anchors: list[tuple[int, ET.Element]] = []
    for child in measure_el:
        if child.tag == "direction" and (dyn_el := child.find("./direction-type/dynamics")) is not None:
            for sub in dyn_el:
                dyns.append((cur, sub.tag))
                break
        elif child.tag == "note" and child.find("chord") is None:
            anchors.append((cur, child))
            cur += int(child.findtext("duration") or 0)
        elif child.tag == "backup":
            cur = max(0, cur - int(child.findtext("duration") or 0))
        elif child.tag == "forward":
            cur += int(child.findtext("duration") or 0)
    return dyns, anchors


def propagate_shared_dynamics(parts: list[ET.Element], instrumental_parts: set[int]) -> int:
    """Copy missing vocal dynamics across choir parts as hidden playback markings (print-object='no')."""
    vocal_idxs = [i for i in range(len(parts)) if i not in instrumental_parts]
    if len(vocal_idxs) < 2:
        return 0
    vocal_ms = [parts[i].findall("measure") for i in vocal_idxs]
    divs = [1] * len(vocal_idxs)
    count = min(len(ms) for ms in vocal_ms)
    added = 0
    for m_idx in range(count):
        states: list[tuple[list[tuple[int, str]], list[tuple[int, ET.Element]]]] = []
        for vi, ms in enumerate(vocal_ms):
            if (d_txt := ms[m_idx].findtext("./attributes/divisions")) is not None and d_txt.isdigit():
                divs[vi] = max(1, int(d_txt))
            states.append(_scan_measure_dynamics(ms[m_idx]))
        for src_vi, (src_dyns, _) in enumerate(states):
            for pos, dyn_tag in src_dyns:
                for dst_vi, (dst_dyns, dst_anchors) in enumerate(states):
                    if dst_vi == src_vi or any(abs(ep - pos) < divs[dst_vi] for ep, _ in dst_dyns):
                        continue
                    d_el = ET.Element("direction", placement="below")
                    dyn_el = ET.SubElement(ET.SubElement(d_el, "direction-type"), "dynamics")
                    dyn_el.set("print-object", "no")
                    ET.SubElement(dyn_el, dyn_tag)
                    m_el = vocal_ms[dst_vi][m_idx]
                    target = next((n for np, n in dst_anchors if np >= pos), None)
                    if target is not None:
                        m_el.insert(list(m_el).index(target), d_el)
                    elif dst_anchors:
                        m_el.insert(list(m_el).index(dst_anchors[-1][1]) + 1, d_el)
                    else:
                        m_el.append(d_el)
                    dst_dyns.append((pos, dyn_tag))
                    added += 1
    return added
