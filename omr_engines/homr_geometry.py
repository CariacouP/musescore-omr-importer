"""Typed page geometry contract and direct homr Python API runner."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

Point2D = tuple[float, float]


@dataclass(frozen=True)
class NoteAnchor:
    """Image-space anchor for a single recognized notehead."""
    x: float
    y: float
    measure_index: int
    part_index: int
    note_index: int
    is_tied_continue: bool = False
    is_slur_continue: bool = False


@dataclass(frozen=True)
class MeasureBox:
    """Horizontal measure bounds in input image pixel coordinates."""
    measure_index: int
    part_index: int
    system_index: int
    x0: float
    x1: float
    min_y: float
    max_y: float


@dataclass(frozen=True)
class StaffBox:
    """Detected staff vertical/horizontal bounds in input image pixel coordinates."""
    staff_index: int
    system_index: int
    part_index: int
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    unit_size: float
    is_grand_staff: bool = False


@dataclass(frozen=True)
class PageGeometry:
    """Complete spatial geometry extracted for one page image."""
    page_index: int
    image_width: int
    image_height: int
    staffs: tuple[StaffBox, ...]
    measures: tuple[MeasureBox, ...]
    notes: tuple[NoteAnchor, ...]
    title: str = ""
    xml_measure_counts: tuple[int, ...] = ()


def _assign_system_parts(multi_staffs: list[Any]) -> list[tuple[int, ...]]:
    default = [tuple(range(len(getattr(m, "staffs", [])))) for m in multi_staffs]
    if len({len(s) for s in default}) <= 1:
        return default
    try:
        from homr.staff_parsing import _assign_parts  # type: ignore[import-untyped]
        return _assign_parts(multi_staffs) or default
    except Exception:
        return default


def _build_staff_boxes(
    multi_staffs: list[Any], to_input_image: Callable[[Point2D], Point2D]
) -> list[StaffBox]:
    boxes: list[StaffBox] = []
    idx, system_parts = 0, _assign_system_parts(multi_staffs)
    for sys_idx, (multi, slots) in enumerate(zip(multi_staffs, system_parts)):
        for local_i, staff in enumerate(getattr(multi, "staffs", [])):
            x0, y0 = to_input_image((float(staff.min_x), float(staff.min_y)))
            x1, y1 = to_input_image((float(staff.max_x), float(staff.max_y)))
            unit = float(getattr(staff, "average_unit_size", 10.0))
            _, y_unit = to_input_image((float(staff.min_x), float(staff.min_y) + unit))
            part_idx = slots[local_i] if local_i < len(slots) else local_i
            boxes.append(StaffBox(
                idx, sys_idx, part_idx, min(x0, x1), max(x0, x1),
                min(y0, y1), max(y0, y1), max(1.0, abs(y_unit - y0)),
                bool(getattr(staff, "is_grandstaff", False)),
            ))
            idx += 1
    return boxes


def _staff_for(staffs: list[StaffBox], part_idx: int, system_idx: int) -> StaffBox | None:
    return (
        next((s for s in staffs if s.part_index == part_idx and s.system_index == system_idx), None)
        or next((s for s in staffs if s.system_index == system_idx), None)
        or (staffs[0] if staffs else None)
    )


def extract_page_geometry(
    page_index: int,
    image_shape: tuple[int, ...],
    multi_staffs: list[Any],
    result_staffs: list[list[Any]],
    to_input_image: Callable[[Point2D], Point2D],
    title: str = "",
) -> PageGeometry:
    """Convert homr staff, measure, and note symbols into PageGeometry."""
    img_h = int(image_shape[0]) if len(image_shape) >= 1 else 0
    img_w = int(image_shape[1]) if len(image_shape) >= 2 else 0
    staff_boxes = _build_staff_boxes(multi_staffs, to_input_image)
    measures: list[MeasureBox] = []
    notes: list[NoteAnchor] = []

    for part_idx, voice in enumerate(result_staffs):
        m_idx = sys_idx = note_idx = 0
        in_slur = in_tie = False
        bar_xs: list[float] = []
        pending: list[tuple[int, float | None, float | None, bool, bool]] = []

        def flush(x_end: float | None) -> None:
            nonlocal m_idx, note_idx
            st = _staff_for(staff_boxes, part_idx, sys_idx)
            s_x0, s_x1 = (st.min_x, st.max_x) if st else (0.0, float(img_w or 1000))
            s_y0, s_y1 = (st.min_y, st.max_y) if st else (0.0, 0.0)
            x0 = bar_xs[-1] if bar_xs else s_x0
            x1 = x_end if (x_end is not None and x_end > x0) else s_x1
            measures.append(MeasureBox(m_idx, part_idx, sys_idx, x0, x1, s_y0, s_y1))
            cnt = max(1, len(pending))
            mid_y = (s_y0 + s_y1) / 2.0
            for k, (ni, nx, ny, tc, sc) in enumerate(pending):
                fx = nx if nx is not None else x0 + ((k + 0.5) / cnt) * (x1 - x0)
                notes.append(NoteAnchor(fx, ny if ny is not None else mid_y, m_idx, part_idx, ni, tc, sc))
            pending.clear()
            if x_end is not None:
                bar_xs.append(x_end)
            m_idx += 1
            note_idx = 0

        for sym in voice:
            rhythm = str(getattr(sym, "rhythm", ""))
            coords = getattr(sym, "image_coordinates", None)
            if rhythm == "newline":
                if pending:
                    flush(None)
                sys_idx += 1
                bar_xs.clear()
            elif rhythm.startswith("barline"):
                bx = float(coords[0]) if coords is not None else None
                if pending or m_idx > 0:
                    flush(bx)
                elif bx is not None:
                    bar_xs.append(bx)
            elif rhythm.startswith("note"):
                slur_s = str(getattr(sym, "slur", ""))
                art_s = str(getattr(sym, "articulation", ""))
                s_start = "slur_start" in slur_s or "(" in slur_s
                s_stop = "slur_stop" in slur_s or ")" in slur_s
                t_start = "tie_start" in slur_s or "tie" in art_s
                t_stop = "tie_stop" in slur_s
                nx = float(coords[0]) if coords is not None else None
                ny = float(coords[1]) if coords is not None else None
                pending.append((note_idx, nx, ny, in_tie or t_stop, in_slur and not s_start))
                note_idx += 1
                in_slur = (in_slur or s_start) and not s_stop
                in_tie = (in_tie or t_start) and not t_stop
        if pending or not any(m.part_index == part_idx for m in measures):
            flush(None)

    return PageGeometry(
        page_index, img_w, img_h, tuple(staff_boxes), tuple(measures), tuple(notes), title.strip()
    )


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


def run_homr_direct(
    image_paths: list[Path], work_dir: Path, output_path: Path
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
    cfg = hm.ProcessingConfig(
        False, False, False, False, -1, use_gpu, seg_gpu, False, True
    )
    xml_args = hm.XmlGeneratorArguments()
    geometries: list[PageGeometry] = []
    page_xmls: list[Path] = []
    all_comments: list[list[list[str | None]]] = []
    inherited_times: list[Any] | None = None

    for idx, img_path in enumerate(image_paths):
        raw_img = cv2.imread(str(img_path))
        raw_shape = raw_img.shape if raw_img is not None else (0, 0, 0)
        debug_ref = None
        try:
            multi_staffs, proc_img, debug, title_fut, _, to_input = hm.detect_staffs_in_image(str(img_path), cfg)
            debug_ref = debug
            multi_staffs = hm.repair_systems(debug, multi_staffs)
            t_cfg = StaffParsingConfig()
            t_cfg.use_gpu_inference, t_cfg.use_coreml_encoder = cfg.transformer_use_gpu, cfg.coreml_encoder
            result_staffs = hm.parse_staffs(debug, multi_staffs, proc_img, selected_staff=-1, config=t_cfg, page_to_input_image=to_input)
            title = str(title_fut.result(60) or "")
            geom = extract_page_geometry(idx, raw_shape, multi_staffs, result_staffs, to_input, title)
            xml_el = hm.generate_xml(xml_args, result_staffs, title, inherited_times)
            geometries.append(replace(geom, xml_measure_counts=_collect_page_comments(xml_el, all_comments)))
            page_xml = work_dir / f"homr_page_{idx + 1:03d}.musicxml"
            ET.ElementTree(xml_el).write(page_xml, encoding="utf-8", xml_declaration=True)
            page_xmls.append(page_xml)
            inherited_times = hm.last_time_signatures(xml_el)
        finally:
            if debug_ref is not None:
                debug_ref.clean_debug_files_from_previous_runs()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(page_xmls) == 1:
        output_path.write_bytes(page_xmls[0].read_bytes())
    else:
        merged, _, _ = hm.process_concat([str(p) for p in page_xmls])
        for p_el, p_cmts in zip(merged.findall("part"), all_comments):
            for m_el, m_cmts in zip(p_el.findall("measure"), p_cmts):
                for n_el, c_txt in zip(m_el.findall("note"), m_cmts):
                    if c_txt is not None:
                        n_el.append(ET.Comment(c_txt))
        ET.ElementTree(merged).write(output_path, encoding="utf-8", xml_declaration=True)
    return output_path, geometries
