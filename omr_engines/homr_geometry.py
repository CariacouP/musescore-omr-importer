"""Typed page geometry contract and direct homr Python API runner."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from omr_engines.system_aligner import assign_document_system_slots, parse_page_with_slots, regroup_page_systems

Point2D = tuple[float, float]


@dataclass(frozen=True)
class NoteAnchor:
    """Image-space anchor for a single recognized notehead."""
    x: float; y: float; measure_index: int; part_index: int; note_index: int
    is_tied_continue: bool = False; is_slur_continue: bool = False


@dataclass(frozen=True)
class MeasureBox:
    """Horizontal measure bounds in input image pixel coordinates."""
    measure_index: int; part_index: int; system_index: int
    x0: float; x1: float; min_y: float; max_y: float


@dataclass(frozen=True)
class StaffBox:
    """Detected staff vertical/horizontal bounds in input image pixel coordinates."""
    staff_index: int; system_index: int; part_index: int
    min_x: float; max_x: float; min_y: float; max_y: float; unit_size: float
    is_grand_staff: bool = False; staff_number: int = 1


@dataclass(frozen=True)
class PageGeometry:
    """Complete spatial geometry extracted for one page image."""
    page_index: int; image_width: int; image_height: int
    staffs: tuple[StaffBox, ...]; measures: tuple[MeasureBox, ...]; notes: tuple[NoteAnchor, ...]
    title: str = ""; xml_measure_counts: tuple[int, ...] = ()


def _assign_system_parts(multi_staffs: list[Any]) -> list[tuple[int, ...]]:
    default = [tuple(range(len(getattr(m, "staffs", [])))) for m in multi_staffs]
    if len({len(s) for s in default}) <= 1:
        return default
    try:
        from homr.staff_parsing import _assign_parts  # type: ignore[import-untyped]
        return _assign_parts(multi_staffs) or default
    except Exception:
        return default


def _staff_to_box(
    idx: int, sys_idx: int, part_idx: int, staff: Any, to_in: Callable[[Point2D], Point2D],
    is_grand: bool, staff_num: int = 1,
) -> StaffBox:
    x0, y0 = to_in((float(staff.min_x), float(staff.min_y)))
    x1, y1 = to_in((float(staff.max_x), float(staff.max_y)))
    unit = float(getattr(staff, "average_unit_size", 10.0))
    _, y_unit = to_in((float(staff.min_x), float(staff.min_y) + unit))
    return StaffBox(idx, sys_idx, part_idx, min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1), max(1.0, abs(y_unit - y0)), is_grand, staff_num)


def _build_staff_boxes(
    multi_staffs: list[Any], to_input_image: Callable[[Point2D], Point2D], system_parts: list[tuple[int, ...]] | None = None
) -> list[StaffBox]:
    boxes, idx = [], 0
    resolved_parts = system_parts if system_parts is not None else _assign_system_parts(multi_staffs)
    for sys_idx, (multi, slots) in enumerate(zip(multi_staffs, resolved_parts)):
        for local_i, staff in enumerate(getattr(multi, "staffs", [])):
            part_idx, is_grand = (slots[local_i] if local_i < len(slots) else local_i), bool(getattr(staff, "is_grandstaff", False))
            sub = staff.split() if (is_grand and callable(getattr(staff, "split", None))) else None
            if sub is not None and len(sub) == 2:
                boxes.extend([_staff_to_box(idx, sys_idx, part_idx, sub[0], to_input_image, True, 1), _staff_to_box(idx + 1, sys_idx, part_idx, sub[1], to_input_image, True, 2)])
                idx += 2
            else:
                boxes.append(_staff_to_box(idx, sys_idx, part_idx, staff, to_input_image, is_grand, 1))
                idx += 1
    return boxes


def _staff_for(staffs: list[StaffBox], part_idx: int, system_idx: int) -> StaffBox | None:
    return next((s for s in staffs if s.part_index == part_idx and s.system_index == system_idx), None) or next((s for s in staffs if s.system_index == system_idx), None) or (staffs[0] if staffs else None)


def extract_page_geometry(
    page_index: int, image_shape: tuple[int, ...], multi_staffs: list[Any], result_staffs: list[list[Any]],
    to_input_image: Callable[[Point2D], Point2D], title: str = "", system_parts: list[tuple[int, ...]] | None = None,
) -> PageGeometry:
    """Convert homr staff, measure, and note symbols into PageGeometry."""
    img_h = int(image_shape[0]) if len(image_shape) >= 1 else 0
    img_w = int(image_shape[1]) if len(image_shape) >= 2 else 0
    staff_boxes = _build_staff_boxes(multi_staffs, to_input_image, system_parts=system_parts)
    measures: list[MeasureBox] = []
    notes: list[NoteAnchor] = []

    for part_idx, voice in enumerate(result_staffs):
        m_idx = sys_idx = note_idx = 0
        in_slur = in_tie = has_content = False
        bar_xs: list[float] = []
        pending: list[tuple[int, float | None, float | None, bool, bool]] = []

        def flush(x_end: float | None) -> None:
            nonlocal m_idx, note_idx, has_content
            st = _staff_for(staff_boxes, part_idx, sys_idx)
            s_x0, s_x1 = (st.min_x, st.max_x) if st else (0.0, float(img_w or 1000))
            s_y0, s_y1 = (st.min_y, st.max_y) if st else (0.0, 0.0)
            x0 = bar_xs[-1] if bar_xs else s_x0
            x1 = x_end if (x_end is not None and x_end > x0) else s_x1
            measures.append(MeasureBox(m_idx, part_idx, sys_idx, x0, x1, s_y0, s_y1))
            cnt, mid_y = max(1, len(pending)), (s_y0 + s_y1) / 2.0
            for k, (ni, nx, ny, tc, sc) in enumerate(pending):
                fx = nx if nx is not None else x0 + ((k + 0.5) / cnt) * (x1 - x0)
                notes.append(NoteAnchor(fx, ny if ny is not None else mid_y, m_idx, part_idx, ni, tc, sc))
            pending.clear()
            if x_end is not None:
                bar_xs.append(x_end)
            m_idx += 1
            note_idx, has_content = 0, False

        for sym in voice:
            rhythm, coords = str(getattr(sym, "rhythm", "")), getattr(sym, "image_coordinates", None)
            if rhythm == "newline":
                if pending or has_content:
                    flush(None)
                sys_idx += 1
                bar_xs.clear()
            elif rhythm.startswith("barline"):
                bx = float(coords[0]) if coords is not None else None
                if pending or has_content or m_idx > 0:
                    flush(bx)
                elif bx is not None:
                    bar_xs.append(bx)
            elif rhythm.startswith(("rest", "measureRest")):
                has_content = True
            elif rhythm.startswith("note"):
                slur_s, art_s = str(getattr(sym, "slur", "")), str(getattr(sym, "articulation", ""))
                s_start, s_stop = "slur_start" in slur_s or "(" in slur_s, "slur_stop" in slur_s or ")" in slur_s
                t_start, t_stop = "tie_start" in slur_s or "tie" in art_s, "tie_stop" in slur_s
                nx = float(coords[0]) if coords is not None else None
                ny = float(coords[1]) if coords is not None else None
                pending.append((note_idx, nx, ny, in_tie or t_stop, in_slur and not s_start))
                note_idx += 1
                has_content = True
                in_slur = (in_slur or s_start) and not s_stop
                in_tie = (in_tie or t_start) and not t_stop
        if pending or has_content or not any(m.part_index == part_idx for m in measures):
            flush(None)

    return PageGeometry(page_index, img_w, img_h, tuple(staff_boxes), tuple(measures), tuple(notes), title.strip())


def _collect_page_comments(xml_el: ET.Element, all_comments: list[list[list[str | None]]]) -> tuple[int, ...]:
    parts_el = xml_el.findall("part")
    for p_i, p_el in enumerate(parts_el):
        while len(all_comments) <= p_i:
            all_comments.append([])
        for m_el in p_el.findall("measure"):
            all_comments[p_i].append([
                next((c.text for c in n if c.tag is ET.Comment and c.text and "imgpos:" in c.text), None)
                for n in m_el.findall("note")
            ])
    return tuple(len(p.findall("measure")) for p in parts_el)


def _load_pdf_margin_boxes(source_input: Path | None, page_indices: list[int], dpi: int = 300) -> list[list[Any]]:
    if source_input is None or not source_input.is_file() or source_input.suffix.lower() != ".pdf":
        return [[] for _ in page_indices]
    try:
        from omr_engines.text_ocr import _extract_pdf_text_boxes
        return [_extract_pdf_text_boxes(source_input, page_index=i, dpi=dpi) for i in page_indices]
    except Exception:
        return [[] for _ in page_indices]


def _write_merged_xml(page_xmls: list[Path], all_comments: list[list[list[str | None]]], output_path: Path, hm: Any) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(page_xmls) == 1:
        output_path.write_bytes(page_xmls[0].read_bytes())
        return
    merged, _, _ = hm.process_concat([str(p) for p in page_xmls])
    for p_el, p_cmts in zip(merged.findall("part"), all_comments):
        for m_el, m_cmts in zip(p_el.findall("measure"), p_cmts):
            for n_el, c_txt in zip(m_el.findall("note"), m_cmts):
                if c_txt is not None:
                    n_el.append(ET.Comment(c_txt))
    ET.ElementTree(merged).write(output_path, encoding="utf-8", xml_declaration=True)


def run_homr_direct(
    image_paths: list[Path], work_dir: Path, output_path: Path, source_input: Path | None = None
) -> tuple[Path, list[PageGeometry]]:
    """Run homr Python primitives directly, capturing PageGeometry alongside MusicXML."""
    import cv2  # type: ignore[import-untyped]
    import homr.main as hm  # type: ignore[import-untyped]
    from homr.staff_parsing import Config as StaffParsingConfig  # type: ignore[import-untyped]

    use_gpu = hm.cuda_available() or hm.rocm_available()
    seg_gpu = use_gpu or hm.coreml_available()
    hm.download_weights(seg_gpu, use_gpu, False)
    if getattr(hm, "_reader", None) is None:
        hm.download_ocr_weights()
    cfg = hm.ProcessingConfig(False, False, False, False, -1, use_gpu, seg_gpu, False, True)
    xml_args, t_cfg = hm.XmlGeneratorArguments(), StaffParsingConfig()
    t_cfg.use_gpu_inference, t_cfg.use_coreml_encoder = cfg.transformer_use_gpu, cfg.coreml_encoder
    detected, expected_staffs, last_err = [], 0, None
    try:
        for orig_idx, img_path in enumerate(image_paths):
            raw_img = cv2.imread(str(img_path))
            try:
                ms, proc_img, debug, title_fut, _, to_in = hm.detect_staffs_in_image(str(img_path), cfg)
                ms = hm.repair_systems(debug, ms)
            except Exception as exc:
                last_err = exc
                continue
            if not ms:
                continue
            if expected_staffs > 1:
                ms = regroup_page_systems(ms, expected_staffs, type(ms[0]))
            elif expected_staffs == 0 and (counts := [len(m.staffs) for m in ms if len(m.staffs) > 1]):
                expected_staffs = max(set(counts), key=counts.count)
            detected.append((orig_idx, raw_img.shape if raw_img is not None else (0, 0, 0), ms, proc_img, debug, title_fut, to_in))
        if not detected:
            raise RuntimeError(str(last_err) if last_err else "No staffs found on any page")
        page_boxes = _load_pdf_margin_boxes(source_input, [d[0] for d in detected])
        doc_slots, ref_grand = assign_document_system_slots([d[2] for d in detected], [d[6] for d in detected], page_boxes)
        has_var = bool(ref_grand) and any(len(s) != len(ref_grand) for ps in doc_slots for s in ps)
        geometries, page_xmls, all_comments, inherited_times, known_clefs = [], [], [], None, {}
        for idx, (orig_idx, raw_shape, ms, proc_img, debug, title_fut, to_in) in enumerate(detected):
            result_staffs = (
                parse_page_with_slots(debug, ms, proc_img, doc_slots[idx], ref_grand, t_cfg, to_in, known_clefs)
                if (has_var and ms) else hm.parse_staffs(debug, ms, proc_img, selected_staff=-1, config=t_cfg, page_to_input_image=to_in)
            )
            title = str(title_fut.result(60) or "")
            geom = extract_page_geometry(orig_idx, raw_shape, ms, result_staffs, to_in, title, doc_slots[idx] if has_var else None)
            xml_el = hm.generate_xml(xml_args, result_staffs, title, inherited_times)
            geometries.append(replace(geom, xml_measure_counts=_collect_page_comments(xml_el, all_comments)))
            page_xml = work_dir / f"homr_page_{idx + 1:03d}.musicxml"
            ET.ElementTree(xml_el).write(page_xml, encoding="utf-8", xml_declaration=True)
            page_xmls.append(page_xml)
            inherited_times = hm.last_time_signatures(xml_el)
    finally:
        for _, _, _, _, debug_ref, _, _ in detected:
            if debug_ref is not None:
                debug_ref.clean_debug_files_from_previous_runs()
    _write_merged_xml(page_xmls, all_comments, output_path, hm)
    return output_path, geometries
