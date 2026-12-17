"""Physics-based page scaling, margins, and header/footer credit placement for MusicXML."""

from __future__ import annotations

import re
from statistics import median
from typing import Any
import xml.etree.ElementTree as ET

from omr_engines.homr_geometry import PageGeometry
from omr_engines.text_tokens import TextBox


def group_text_lines(boxes: list[TextBox], min_tol: float = 10.0) -> list[list[TextBox]]:
    """Group text boxes into horizontal lines sorted top-to-bottom, left-to-right."""
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: (b.cy, b.x0))
    lines: list[list[TextBox]] = [[ordered[0]]]
    for box in ordered[1:]:
        tol = max(min_tol, lines[-1][0].height * 0.9)
        if abs(box.cy - lines[-1][0].cy) <= tol:
            lines[-1].append(box)
        else:
            lines.append([box])
    for line in lines:
        line.sort(key=lambda b: b.x0)
    return lines


def join_line_text(line: list[TextBox]) -> str:
    """Join boxes on a line and normalize spacing before punctuation."""
    raw = " ".join(b.text for b in line).strip()
    raw = re.sub(r"\s+-([A-Za-zÀ-ÖØ-öø-ÿ])", r"-\1", raw)
    return re.sub(r"\s+([,.;:!?])", r"\1", raw)


def _split_line_columns(line: list[TextBox]) -> list[list[TextBox]]:
    if not line:
        return []
    cols: list[list[TextBox]] = [[line[0]]]
    for box in line[1:]:
        prev = cols[-1][-1]
        if (box.x0 - prev.x1) > max(180.0, prev.height * 5.0):
            cols.append([box])
        else:
            cols[-1].append(box)
    return cols


def apply_page_defaults(root: ET.Element, geom: PageGeometry, dpi: int = 300) -> tuple[float, float]:
    """Populate <defaults> scaling and balanced <page-layout> margins from PageGeometry."""
    eff_dpi = float(max(72, dpi))
    w_mm = (geom.image_width / eff_dpi) * 25.4 if geom.image_width > 0 else 210.0
    h_mm = (geom.image_height / eff_dpi) * 25.4 if geom.image_height > 0 else 297.0
    if geom.staffs:
        med_u = median(s.unit_size for s in geom.staffs)
        staff_h_mm = min(7.056, max(4.8, 4.0 * (med_u / eff_dpi) * 25.4))
    else:
        staff_h_mm = 7.056

    page_w_t = round(w_mm * 40.0 / staff_h_mm, 2)
    page_h_t = round(h_mm * 40.0 / staff_h_mm, 2)
    margin_t = round(15.0 * 40.0 / staff_h_mm, 2)

    defaults = root.find("defaults")
    if defaults is None:
        defaults = ET.Element("defaults")
        insert_pos = next((i + 1 for i, c in enumerate(list(root)) if c.tag in ("work", "identification")), 0)
        root.insert(insert_pos, defaults)
    defaults.clear()
    scaling = ET.SubElement(defaults, "scaling")
    ET.SubElement(scaling, "millimeters").text = f"{staff_h_mm:.3f}"
    ET.SubElement(scaling, "tenths").text = "40"
    layout = ET.SubElement(defaults, "page-layout")
    ET.SubElement(layout, "page-height").text = f"{page_h_t:.2f}"
    ET.SubElement(layout, "page-width").text = f"{page_w_t:.2f}"
    margins = ET.SubElement(layout, "page-margins", type="both")
    for tag in ("left-margin", "right-margin", "top-margin", "bottom-margin"):
        ET.SubElement(margins, tag).text = f"{margin_t:.2f}"
    return page_w_t, page_h_t


def _credit_coords(
    seg: list[TextBox], img_w: int, img_h: int, page_tenths: tuple[float, float], is_right: bool, is_center: bool
) -> tuple[float, float, int]:
    pw, ph = page_tenths
    fw = float(img_w or 2480)
    fh = float(img_h or 3509)
    x0_n = min(b.x0 for b in seg) / fw
    x1_n = max(b.x1 for b in seg) / fw
    y0_n = min(b.y0 for b in seg) / fh
    h_px = max(b.height for b in seg)
    font_pt = int(round(max(8.0, min(26.0, (h_px / 300.0) * 72.0 * 1.15))))
    if is_right:
        def_x = round(x1_n * pw, 1)
    elif is_center:
        def_x = round(((x0_n + x1_n) / 2.0) * pw, 1)
    else:
        def_x = round(x0_n * pw, 1)
    def_y = round(max(40.0, ph * (1.0 - y0_n)), 1)
    return def_x, def_y, font_pt


def _pick_title_index(lines: list[list[TextBox]]) -> int:
    return max(
        range(len(lines)),
        key=lambda i: (int(len(t := join_line_text(lines[i])) >= 2 and not re.match(r"^\W*\d+\W*$", t)), max(b.height for b in lines[i]), -i),
    )


def _set_creator(root: ET.Element, role: str, text: str) -> None:
    if (ident := root.find("identification")) is None:
        ident = ET.Element("identification")
        root.insert(next((i + 1 for i, c in enumerate(list(root)) if c.tag in ("work", "movement-title")), 0), ident)
    if not any(c.get("type") == role and (c.text or "").strip() for c in ident.findall("creator")):
        ET.SubElement(ident, "creator", type=role).text = text


def inject_header_credits(
    root: ET.Element, header_boxes: list[TextBox], img_w: int, img_h: int = 0, page_tenths: tuple[float, float] = (1190.0, 1684.0)
) -> int:
    """Populate <work-title>, <identification>, and non-overlapping positioned <credit> blocks."""
    lines = group_text_lines(header_boxes, min_tol=24.0)
    if not lines or not (title_text := join_line_text(lines[(title_idx := _pick_title_index(lines))])):
        return 0
    if (work := root.find("work")) is None:
        work = ET.Element("work")
        root.insert(0, work)
    if (wt := work.find("work-title")) is None:
        wt = ET.SubElement(work, "work-title")
    injected = 0
    if not (wt.text or "").strip() or (lines[title_idx][0].source == "pdf"):
        wt.text = title_text
        injected += 1

    existing = {(cw.text or "").strip() for cw in root.findall("./credit/credit-words") if cw.text}
    pw, ph = page_tenths
    page_w = float(img_w or 2480)
    right_segs: list[tuple[str, list[TextBox]]] = []
    other_segs: list[tuple[str, list[TextBox], float, float]] = []
    for idx, line in enumerate(lines):
        if idx == title_idx:
            continue
        for seg in _split_line_columns(line):
            phrase = join_line_text(seg)
            if not phrase or phrase in existing:
                continue
            cx = sum(b.cx for b in seg) / len(seg)
            x0_s, span = min(b.x0 for b in seg), max(b.x1 for b in seg) - min(b.x0 for b in seg)
            if x0_s > page_w * 0.50 or (cx > page_w * 0.62 and span <= page_w * 0.45):
                right_segs.append((phrase, seg))
            else:
                other_segs.append((phrase, seg, cx, span))

    cols: dict[str, tuple[str, str, list[str], list[TextBox]]] = {}
    if right_segs:
        cols["composer"] = ("right", "bottom", [p for p, _ in right_segs], right_segs[0][1])
    if other_segs:
        all_narrow_left = all(cx < page_w * 0.35 and sp <= page_w * 0.35 for _, _, cx, sp in other_segs)
        if all_narrow_left:
            cols["lyricist"] = ("left", "bottom", [p for p, _, _, _ in other_segs], other_segs[0][1])
        else:
            all_left = all(cx < page_w * 0.40 for _, _, cx, _ in other_segs)
            cols["subtitle"] = ("left" if all_left else "center", "top", [p for p, _, _, _ in other_segs], other_segs[0][1])

    top_y = ph - 75.0
    sub_count = len(cols["subtitle"][2]) if "subtitle" in cols else 0
    sub_y = top_y - 45.0
    bot_y = max(40.0, sub_y - (45.0 + 22.0 * sub_count if sub_count else 35.0))
    insert_idx = max((i + 1 for i, c in enumerate(list(root)) if c.tag in ("work", "identification", "defaults")), default=0)

    def emit_credit(ctype: str, text: str, seg: list[TextBox], justify: str, valign: str, dy: float) -> None:
        nonlocal insert_idx, injected
        if not text or text in existing:
            return
        existing.add(text)
        dx, _, fsize = _credit_coords(seg, img_w, img_h, page_tenths, justify == "right", justify == "center")
        dx = round(pw * 0.5, 1) if justify == "center" else dx
        if ctype in ("composer", "lyricist"):
            fsize = min(fsize, 11)
        cr = ET.Element("credit", page="1")
        ET.SubElement(cr, "credit-type").text = ctype
        ET.SubElement(cr, "credit-words", **{"default-x": f"{dx:.1f}", "default-y": f"{max(40.0, dy):.1f}", "justify": justify, "halign": justify, "valign": valign, "font-size": str(fsize)}).text = text
        root.insert(insert_idx, cr)
        insert_idx += 1
        injected += 1

    emit_credit("title", title_text, lines[title_idx], "center", "top", top_y)
    sub_is_left = "subtitle" in cols and cols["subtitle"][0] == "left"
    for ctype, (justify, valign, phrases, first_seg) in cols.items():
        text = "\n".join(phrases)
        display_text = text
        if ctype == "lyricist" and "\n" not in text and len(text) > 22:
            mid = len(text) // 2
            sp_idx = min((i for i, ch in enumerate(text) if ch == " "), key=lambda i: abs(i - mid), default=-1)
            if sp_idx > 0:
                display_text = text[:sp_idx] + "\n" + text[sp_idx + 1 :]
        y_pos = sub_y if (ctype == "subtitle" or (ctype == "composer" and sub_is_left)) else bot_y
        emit_credit(ctype, display_text, first_seg, justify, valign, y_pos)
        if ctype in ("composer", "lyricist"):
            _set_creator(root, ctype, text.replace("\n", "; "))
    return injected


_PAGE_NUM_RE = re.compile(r"^(?:page\s*\d+(?:\s*/\s*\d+)?|\d+\s*/\s*\d+|[-–—]\s*\d+\s*[-–—]|\d+\.?)$", re.IGNORECASE)


def inject_footer_rights(
    root: ET.Element, footer_boxes: list[TextBox], page_tenths: tuple[float, float] = (1190.0, 1684.0), page_num: int = 1
) -> int:
    """Populate merged bottom-centered <credit-type>rights</credit-type> and <identification>/<rights>."""
    lines = group_text_lines(footer_boxes, min_tol=14.0)
    if not lines:
        return 0
    existing = {part.strip() for cw in root.findall("./credit/credit-words") if cw.text for part in cw.text.splitlines() if part.strip()}
    kept: list[str] = []
    for line in lines:
        phrase = join_line_text(line)
        if not phrase or _PAGE_NUM_RE.match(phrase) or phrase in existing or phrase in kept:
            continue
        kept.append(phrase)
    if not kept:
        return 0
    merged = "\n".join(kept)
    insert_idx = max((i + 1 for i, c in enumerate(list(root)) if c.tag in ("work", "identification", "defaults", "credit")), default=0)
    cr = ET.Element("credit", page=str(max(1, page_num)))
    ET.SubElement(cr, "credit-type").text = "rights"
    ET.SubElement(cr, "credit-words", **{"default-x": f"{page_tenths[0] * 0.5:.1f}", "default-y": "45.0", "justify": "center", "valign": "bottom", "font-size": "9"}).text = merged
    root.insert(insert_idx, cr)
    if page_num == 1:
        if (ident := root.find("identification")) is None:
            ident = ET.Element("identification")
            root.insert(next((i + 1 for i, c in enumerate(list(root)) if c.tag in ("work", "movement-title")), 0), ident)
        if ident.find("rights") is None:
            ET.SubElement(ident, "rights").text = " ".join(kept)
    return 1


def strip_forced_breaks(root: ET.Element) -> int:
    """Remove forced new-system and new-page attributes/elements emitted by OMR."""
    stripped = 0
    for m_el in root.findall("./part/measure"):
        for pr in list(m_el.findall("print")):
            if any(pr.attrib.pop(a, None) is not None for a in ("new-system", "new-page")):
                stripped += 1
            if not pr.attrib and len(pr) == 0:
                m_el.remove(pr)
    return stripped
