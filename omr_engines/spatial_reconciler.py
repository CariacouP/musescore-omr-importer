"""Spatial reconciliation between PageGeometry (notes/measures/staffs) and TextBox OCR."""

from __future__ import annotations

from dataclasses import dataclass
import re
import xml.etree.ElementTree as ET

from omr_engines.barline_sync import apply_volta_endings, detect_volta_markers, propagate_shared_dynamics, sync_part_barlines
from omr_engines.harmony_parser import clear_existing_dynamics, parse_chord_symbol, resolve_measure_by_imgpos
from omr_engines.homr_geometry import MeasureBox, PageGeometry, StaffBox
from omr_engines.lyric_aligner import align_lyrics_dp, cluster_verse_rows, write_lyric
from omr_engines.musicxml_credits import apply_page_defaults, group_text_lines, inject_footer_rights, inject_header_credits, strip_forced_breaks
from omr_engines.score_layout import apply_instrument_labels, attacked_notes_in_measure, emit_direction_line, extract_note_imgpos, is_dynamic_token, is_expression_marking
from omr_engines.text_ocr import TextBox


@dataclass(frozen=True)
class ReconciliationReport:
    """Counts of text elements reconciled into a MusicXML tree."""

    lyrics_injected: int = 0
    directions_injected: int = 0
    credits_injected: int = 0
    harmonies_injected: int = 0
    instruments_named: int = 0


def _find_measure(box: TextBox, staff: StaffBox, measures: tuple[MeasureBox, ...]) -> MeasureBox | None:
    cands = [m for m in measures if m.part_index == staff.part_index and m.system_index == staff.system_index]
    cands = cands or [m for m in measures if m.system_index == staff.system_index] or list(measures)
    return next((m for m in cands if m.x0 <= box.cx <= m.x1), None) or (
        min(cands, key=lambda m: min(abs(box.cx - m.x0), abs(box.cx - m.x1))) if cands else None
    )


def _align_monotonic(syls: list[TextBox], notes: list[ET.Element], note_xs: list[float]) -> list[tuple[ET.Element, TextBox]]:
    return align_lyrics_dp(syls, notes, note_xs, max_dist=180.0)


def _classify_page_boxes(
    geom: PageGeometry, boxes: list[TextBox], instrumental_parts: set[int]
) -> tuple[
    list[TextBox], list[TextBox], dict[tuple[int, int, str], list[TextBox]],
    dict[tuple[int, int, int, str], list[tuple[int, TextBox]]], dict[tuple[int, int], MeasureBox],
]:
    header, footer, dirs, lyrics, m_lookup = [], [], {}, {}, {}
    if not geom.staffs:
        return header, footer, dirs, lyrics, m_lookup
    staffs = sorted(geom.staffs, key=lambda s: (s.min_y, s.part_index))
    min_staff_x = min(s.min_x for s in staffs)
    header_limit = staffs[0].min_y - max(45.0, staffs[0].unit_size * 4.5)
    top_right_ys = [
        b.cy for b in boxes
        if geom.page_index == 0 and geom.image_width > 0 and b.confidence >= 0.35
        and b.cy < staffs[0].min_y - max(25.0, staffs[0].unit_size * 2.0)
        and b.cx > geom.image_width * 0.60 and not is_expression_marking(b.text) and parse_chord_symbol(b.text) is None
    ]
    footer_cues = ("©", "copyright", "droits", "all rights", "édition", "edition", "imslp", "cpdl", "www.", "http")
    footer_ys = [b.cy for b in boxes if b.cy > staffs[-1].max_y and any(cue in b.text.lower() for cue in footer_cues)]
    bottom_limit = max(staffs[-1].max_y + max(100.0, staffs[-1].unit_size * 6.0), geom.image_height * 0.90 if geom.image_height > 0 else float("inf"))
    raw_lyrics: dict[tuple[int, int, int], list[tuple[TextBox, MeasureBox]]] = {}
    for box in boxes:
        txt = box.text.strip()
        if box.confidence < 0.35 or re.match(r"^\d+\.?$", txt) or re.match(r"^[Jd♩♪]\s*=\s*\d*$", txt):
            continue
        is_top_credit = (
            geom.page_index == 0 and geom.image_width > 0
            and not is_expression_marking(txt) and parse_chord_symbol(txt) is None
            and (
                (box.cx > geom.image_width * 0.60 and box.cy < staffs[0].min_y - max(25.0, staffs[0].unit_size * 2.0))
                or (box.cx < geom.image_width * 0.45 and any(abs(box.cy - ry) <= 20.0 for ry in top_right_ys))
            )
        )
        if (geom.page_index == 0 and box.cy < header_limit) or is_top_credit:
            if any(ch.isalnum() for ch in txt) or txt in {",", ".", ":", ";", "-", "—", "–"}:
                header.append(box)
            continue
        if geom.page_index > 0 and box.cy < header_limit and parse_chord_symbol(txt) is None and not is_expression_marking(txt):
            continue
        if any(abs(box.cy - fy) <= 18.0 for fy in footer_ys) or (box.cy > bottom_limit and not txt.endswith("-")):
            footer.append(box)
            continue
        if not any(ch.isalnum() for ch in txt) or box.x1 < min_staff_x - 5.0:
            continue
        if any(s.min_y - 0.3 * s.unit_size <= box.cy <= s.max_y + 0.3 * s.unit_size for s in staffs) and not is_expression_marking(txt):
            continue
        st_above = max((s for s in staffs if s.max_y <= box.cy), key=lambda s: s.max_y, default=None)
        st_below = min((s for s in staffs if s.min_y >= box.cy), key=lambda s: s.min_y, default=None)
        if is_dynamic_token(txt) is not None and parse_chord_symbol(txt) is None:
            d_ab = (box.cy - st_above.max_y) if st_above is not None else float("inf")
            d_bl = (st_below.min_y - box.cy) if st_below is not None else float("inf")
            use_below = st_above is not None and (st_below is None or d_ab <= d_bl)
            target = (st_above if use_below else st_below) or staffs[0]
            if (m_box := _find_measure(box, target, geom.measures)) is not None:
                key = (target.part_index, m_box.measure_index)
                m_lookup[key] = m_box
                dirs.setdefault((*key, "below" if use_below else "above"), []).append(box)
            continue
        inter_sys = st_above is not None and st_below is not None and st_above.system_index != st_below.system_index
        in_verse_stack = (
            inter_sys and st_above.part_index not in instrumental_parts
            and (txt.endswith("-") or txt.startswith("-") or any(
                st_above.max_y < ob.cy < box.cy - 4.0 and (box.cy - ob.cy) <= max(28.0, st_above.unit_size * 2.4)
                and not is_expression_marking(ob.text) and parse_chord_symbol(ob.text) is None
                for ob in boxes
            ))
        )
        tight_above = (
            (not in_verse_stack and (st_below.min_y - box.cy) < (box.cy - st_above.max_y) * 0.75) if inter_sys
            else ((st_below.min_y - box.cy) <= 1.8 * st_below.unit_size
                  if (st_below is not None and st_above is not None and st_above.part_index not in instrumental_parts)
                  else ((st_below.min_y - box.cy) <= 3.5 * st_below.unit_size and (st_below.min_y - box.cy) < (box.cy - st_above.max_y) * 0.65 if (st_below and st_above) else False))
        )
        is_above = st_below is not None and (
            st_above is None or is_expression_marking(txt) or parse_chord_symbol(txt) is not None or tight_above
        )
        target = st_below if is_above else (st_above or st_below or staffs[0])
        if (m_box := _find_measure(box, target, geom.measures)) is None:
            continue
        key = (target.part_index, m_box.measure_index)
        m_lookup[key] = m_box
        is_above_vocal_lyric = (
            is_above and target.is_grand_staff and target.staff_number == 1 and target.part_index not in instrumental_parts
            and not is_expression_marking(txt) and parse_chord_symbol(txt) is None and any(ch.isalpha() for ch in txt)
        )
        if is_above_vocal_lyric:
            raw_lyrics.setdefault((target.part_index, -target.staff_number, m_box.measure_index), []).append((box, m_box))
        elif is_above:
            dirs.setdefault((*key, "above"), []).append(box)
        elif target.part_index in instrumental_parts or is_expression_marking(txt):
            dirs.setdefault((*key, "below"), []).append(box)
        else:
            raw_lyrics.setdefault((target.part_index, target.staff_number, m_box.measure_index), []).append((box, m_box))

    by_sys: dict[tuple[int, int, int], list[tuple[int, int, TextBox]]] = {}
    for (p_idx, st_num, m_idx), items in raw_lyrics.items():
        for box, m_box in items:
            by_sys.setdefault((p_idx, st_num, m_box.system_index), []).append((p_idx, m_idx, box))
    for (p_idx, st_num, sys_idx), items in by_sys.items():
        u = next((s.unit_size for s in staffs if s.part_index == p_idx and s.staff_number == abs(st_num) and s.system_index == sys_idx), 10.0)
        verse_map = cluster_verse_rows([it[2] for it in items], u)
        for idx, (_, m_idx, box) in enumerate(items):
            lyrics.setdefault((p_idx, st_num, sys_idx, verse_map[idx]), []).append((m_idx, box))
    return header, footer, dirs, lyrics, m_lookup


def reconcile_text_into_musicxml(
    root: ET.Element, page_geometries: list[PageGeometry], page_text_boxes: list[list[TextBox]], dpi: int = 300
) -> ReconciliationReport:
    """Inject scaling defaults, headers, instrument names, chords, directions, and lyrics."""
    parts = root.findall("part")
    if not parts or not page_geometries:
        return ReconciliationReport()
    lyr_cnt = dir_cnt = cred_cnt = harm_cnt = inst_cnt = 0
    offsets, in_word_state, instrumental_parts = [0] * len(parts), {}, set()
    all_volta_markers: list[tuple[int, int, str]] = []
    page_tenths = (1190.0, 1684.0)
    if page_geometries[0].image_width > 0 and page_geometries[0].staffs:
        page_tenths = apply_page_defaults(root, page_geometries[0], dpi=dpi)

    for geom, boxes in zip(page_geometries, page_text_boxes):
        inst_page, named_cnt = apply_instrument_labels(root, geom, boxes)
        instrumental_parts |= inst_page
        inst_cnt += named_cnt
        header, footer, dirs, lyrics, m_lookup = _classify_page_boxes(geom, boxes, instrumental_parts)
        if geom.page_index == 0 and header:
            cred_cnt += inject_header_credits(root, header, geom.image_width, geom.image_height, page_tenths)
        if footer:
            cred_cnt += inject_footer_rights(root, footer, page_tenths, page_num=geom.page_index + 1)
        p_counts = {
            p_i: (geom.xml_measure_counts[p_i] if p_i < len(geom.xml_measure_counts)
                  else max((m.measure_index + 1 for m in geom.measures if m.part_index == p_i), default=0))
            for p_i in range(len(parts))
        }
        part0_page_ms = parts[0].findall("measure")[offsets[0] : offsets[0] + p_counts[0]]
        all_volta_markers.extend(detect_volta_markers(geom, boxes, part0_page_ms, offsets[0]))
        if any(b.source == "pdf" and is_dynamic_token(b.text) is not None for b in boxes):
            clear_existing_dynamics(parts, offsets, p_counts)
        all_page_ms = [parts[p_i].findall("measure")[offsets[p_i] : offsets[p_i] + p_counts[p_i]] for p_i in range(len(parts))]
        for (p_idx, local_m, placement), d_boxes in sorted(dirs.items()):
            if p_idx < len(parts) and (g_idx := offsets[p_idx] + local_m) < len(all_ms := parts[p_idx].findall("measure")):
                page_ms = all_page_ms[p_idx]
                part_staffs = [s for s in geom.staffs if s.part_index == p_idx]
                mb = m_lookup.get((p_idx, local_m))
                for line in group_text_lines(d_boxes):
                    for sub in ([[b] for b in line] if any(is_dynamic_token(b.text) for b in line) else [line]):
                        m_el = (
                            resolve_measure_by_imgpos(
                                page_ms, part_staffs, mb.system_index, sub[0].cx, extract_note_imgpos,
                                all_page_ms=all_page_ms, all_staffs=list(geom.staffs),
                            ) if mb else None
                        ) or all_ms[g_idx]
                        n_xs = [pos[0] if (pos := extract_note_imgpos(n)) is not None else None for n in m_el.findall("note") if n.find("chord") is None]
                        d_add, h_add = emit_direction_line(m_el, sub, placement, p_idx, mb, n_xs)
                        dir_cnt, harm_cnt = dir_cnt + d_add, harm_cnt + h_add

        for (p_idx, st_num, sys_idx, verse), items in sorted(lyrics.items()):
            if p_idx >= len(parts):
                continue
            is_above_lyr, abs_st = st_num < 0, abs(st_num)
            xml_ms = parts[p_idx].findall("measure")[offsets[p_idx] : offsets[p_idx] + p_counts[p_idx]]
            part_staffs = [s for s in geom.staffs if s.part_index == p_idx]
            is_multi = len({s.staff_number for s in part_staffs}) > 1
            st_filter = abs_st if is_multi else None
            st_staffs = [s for s in part_staffs if s.staff_number == abs_st] if is_multi else part_staffs
            sys_notes = [
                (n_el, pos[0])
                for m_el in xml_ms for n_el in attacked_notes_in_measure(m_el, staff_number=st_filter, upper_voice_only=is_above_lyr)
                if (pos := extract_note_imgpos(n_el)) is not None and st_staffs
                and min(st_staffs, key=lambda s: abs(pos[1] - (s.min_y + s.max_y) / 2.0)).system_index == sys_idx
            ]
            in_word = in_word_state.get((p_idx, st_num, verse), False)
            u = next((s.unit_size for s in st_staffs if s.system_index == sys_idx), 10.0)
            max_dist = max(120.0, u * 12.0)
            place = "above" if is_above_lyr else None
            if sys_notes:
                aligned = align_lyrics_dp(
                    [b for _, b in items], [n for n, _ in sys_notes], [x for _, x in sys_notes], max_dist=max_dist
                )
                for n_el, box in aligned:
                    in_word = write_lyric(n_el, box, verse, in_word, placement=place)
                    lyr_cnt += 1
            else:
                by_m: dict[int, list[TextBox]] = {}
                for m_idx, box in items:
                    by_m.setdefault(m_idx, []).append(box)
                for m_idx, m_boxes in sorted(by_m.items()):
                    if m_idx < len(xml_ms) and (att := attacked_notes_in_measure(xml_ms[m_idx], staff_number=st_filter, upper_voice_only=is_above_lyr)):
                        mb = m_lookup[(p_idx, m_idx)]
                        anc = [a for a in geom.notes if a.part_index == p_idx and a.measure_index == m_idx and not a.is_tied_continue and not a.is_slur_continue]
                        xs = [a.x for a in anc] if len(anc) == len(att) else [mb.x0 + ((i + 0.5) / len(att)) * max(1.0, mb.x1 - mb.x0) for i in range(len(att))]
                        for n_el, box in align_lyrics_dp(m_boxes, att, xs, max_dist=max(max_dist, mb.x1 - mb.x0)):
                            in_word = write_lyric(n_el, box, verse, in_word, placement=place)
                            lyr_cnt += 1
            in_word_state[(p_idx, st_num, verse)] = in_word
        for p_idx in range(len(parts)):
            offsets[p_idx] += p_counts[p_idx]
    apply_volta_endings(parts, all_volta_markers)
    sync_part_barlines(parts)
    propagate_shared_dynamics(parts, instrumental_parts)
    strip_forced_breaks(root)
    return ReconciliationReport(lyr_cnt, dir_cnt, cred_cnt, harm_cnt, inst_cnt)
