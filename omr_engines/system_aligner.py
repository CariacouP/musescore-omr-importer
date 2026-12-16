"""Cross-page system alignment for scores with hidden/optional staves (e.g. Solo + SATB)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import itertools
from typing import Any

from omr_engines.text_tokens import TextBox

Point2D = tuple[float, float]

_CANONICAL_LABELS: dict[str, str] = {
    "s": "soprano", "s.": "soprano", "sop": "soprano", "sop.": "soprano", "soprano": "soprano",
    "a": "alto", "a.": "alto", "alt": "alto", "alt.": "alto", "alto": "alto",
    "t": "tenor", "t.": "tenor", "ten": "tenor", "ten.": "tenor", "tenor": "tenor",
    "ténor": "tenor", "tén.": "tenor", "tén": "tenor",
    "b": "bass", "b.": "bass", "bas": "bass", "bas.": "bass", "bass": "bass", "basse": "bass",
    "sol": "solo", "sol.": "solo", "solo": "solo", "soloist": "solo", "soliste": "solo",
    "pno": "piano", "pno.": "piano", "piano": "piano",
    "org": "organ", "org.": "organ", "organ": "organ", "orgue": "organ",
}


def canonical_staff_label(raw: str) -> str:
    """Normalize a left-margin staff label (e.g. 'S', 'Soprano', 'Sol.') to a canonical key."""
    cleaned = " ".join(raw.strip().lower().split())
    if not cleaned:
        return ""
    if cleaned in _CANONICAL_LABELS:
        return _CANONICAL_LABELS[cleaned]
    stripped = cleaned.rstrip(".:")
    return _CANONICAL_LABELS.get(stripped, stripped)


def regroup_page_systems(
    multi_staffs: list[Any], expected_staffs: int, multi_staff_cls: Any
) -> list[Any]:
    """Regroup ungrouped staves into expected_staffs systems when divisible."""
    if expected_staffs <= 1 or not multi_staffs:
        return multi_staffs
    if any(len(getattr(ms, "staffs", [])) >= expected_staffs for ms in multi_staffs):
        return multi_staffs
    flat = sorted(
        (s for ms in multi_staffs for s in getattr(ms, "staffs", [])),
        key=lambda s: float(getattr(s, "min_y", 0.0)),
    )
    if len(flat) >= expected_staffs and len(flat) % expected_staffs == 0:
        return [
            multi_staff_cls(flat[i : i + expected_staffs], [])
            for i in range(0, len(flat), expected_staffs)
        ]
    return multi_staffs


def _extract_system_margin_labels(
    multi: Any,
    to_input: Callable[[Point2D], Point2D],
    boxes: list[TextBox],
) -> tuple[str, ...]:
    """Extract one canonical left-margin label per staff in a system."""
    staffs = list(getattr(multi, "staffs", []))
    if not staffs or not boxes:
        return tuple("" for _ in staffs)

    coords: list[tuple[float, float, float, float]] = []
    for st in staffs:
        x0, y0 = to_input((float(st.min_x), float(st.min_y)))
        _, y1 = to_input((float(st.min_x), float(st.max_y)))
        unit = float(getattr(st, "average_unit_size", 10.0))
        _, y_u = to_input((float(st.min_x), float(st.min_y) + unit))
        coords.append((x0, min(y0, y1), max(y0, y1), max(4.0, abs(y_u - y0))))

    min_x = min(c[0] for c in coords)
    unit_ref = coords[0][3]
    top_y = min(c[1] for c in coords) - max(30.0, unit_ref * 2.5)
    bot_y = max(c[2] for c in coords) + max(30.0, unit_ref * 2.5)
    margin = [
        b for b in boxes
        if b.confidence >= 0.35
        and b.x1 <= min_x + unit_ref * 1.2
        and top_y <= b.cy <= bot_y
        and any(ch.isalpha() for ch in b.text)
        and b.text.strip() not in {"&", "V", "?", "b", "œ", "w", "U"}
    ]
    if not margin:
        return tuple("" for _ in staffs)

    labels: list[str] = [""] * len(staffs)
    for idx, (_, y0, y1, _) in enumerate(coords):
        mid = (y0 + y1) / 2.0
        half_span = max(35.0, (y1 - y0) * 1.1)
        near = sorted(
            (b for b in margin if abs(b.cy - mid) <= half_span),
            key=lambda b: b.x0,
        )
        if near:
            labels[idx] = canonical_staff_label(" ".join(b.text.strip() for b in near))
    return tuple(labels)


def _match_subsequence_slots(
    row_labels: tuple[str, ...],
    row_grand: tuple[bool, ...],
    ref_labels: tuple[str, ...],
    ref_grand: tuple[bool, ...],
) -> tuple[int, ...] | None:
    """Find a unique increasing slot mapping matching both labels and grand-staff flags."""
    k, n = len(row_labels), len(ref_labels)
    if k == 0 or k > n:
        return None
    if all(row_labels) and all(ref_labels):
        matches = [
            slots
            for slots in itertools.combinations(range(n), k)
            if all(
                ref_labels[s] == lbl and ref_grand[s] == g
                for s, lbl, g in zip(slots, row_labels, row_grand)
            )
        ]
        if len(matches) == 1:
            return matches[0]
    grand_matches = [
        slots
        for slots in itertools.combinations(range(n), k)
        if all(ref_grand[s] == g for s, g in zip(slots, row_grand))
    ]
    if len(grand_matches) == 1:
        return grand_matches[0]
    # Fallback: bottom-align hidden upper staves (e.g. Solo above SATB) if grand-staff flags match
    bottom_slots = tuple(range(n - k, n))
    if all(ref_grand[s] == g for s, g in zip(bottom_slots, row_grand)):
        return bottom_slots
    return tuple(range(k))


def assign_document_system_slots(
    page_systems: list[list[Any]],
    page_to_inputs: list[Callable[[Point2D], Point2D]],
    page_boxes: list[list[TextBox]] | None = None,
) -> tuple[list[list[tuple[int, ...]]], tuple[bool, ...]]:
    """Assign consistent global part slots (0..N-1) to every system across all pages."""
    all_lens = [len(getattr(ms, "staffs", [])) for systems in page_systems for ms in systems]
    max_staffs = max(all_lens, default=0)
    if max_staffs == 0:
        return [[] for _ in page_systems], ()

    boxes_per_page = page_boxes or [[] for _ in page_systems]
    if len(set(all_lens)) == 1:
        first_ms = next(ms for systems in page_systems for ms in systems if getattr(ms, "staffs", []))
        ref_grand = tuple(bool(getattr(s, "is_grandstaff", False)) for s in first_ms.staffs)
        return [[tuple(range(max_staffs)) for _ in systems] for systems in page_systems], ref_grand

    ref_label_votes: list[Counter[str]] = [Counter() for _ in range(max_staffs)]
    ref_grand_votes: list[Counter[bool]] = [Counter() for _ in range(max_staffs)]
    cached_labels: list[list[tuple[str, ...]]] = []

    for systems, to_in, boxes in zip(page_systems, page_to_inputs, boxes_per_page):
        page_lbls: list[tuple[str, ...]] = []
        for ms in systems:
            lbls = _extract_system_margin_labels(ms, to_in, boxes)
            page_lbls.append(lbls)
            if len(ms.staffs) == max_staffs:
                for slot, (st, lbl) in enumerate(zip(ms.staffs, lbls)):
                    if lbl:
                        ref_label_votes[slot][lbl] += 1
                    ref_grand_votes[slot][bool(getattr(st, "is_grandstaff", False))] += 1
        cached_labels.append(page_lbls)

    ref_labels = tuple(c.most_common(1)[0][0] if c else "" for c in ref_label_votes)
    ref_grand = tuple(c.most_common(1)[0][0] if c else False for c in ref_grand_votes)

    assigned: list[list[tuple[int, ...]]] = []
    for systems, page_lbls in zip(page_systems, cached_labels):
        page_slots: list[tuple[int, ...]] = []
        for ms, lbls in zip(systems, page_lbls):
            row_grand = tuple(bool(getattr(s, "is_grandstaff", False)) for s in ms.staffs)
            if len(ms.staffs) == max_staffs:
                page_slots.append(tuple(range(max_staffs)))
            else:
                slots = _match_subsequence_slots(lbls, row_grand, ref_labels, ref_grand)
                page_slots.append(slots if slots is not None else tuple(range(len(ms.staffs))))
        assigned.append(page_slots)
    return assigned, ref_grand


def parse_page_with_slots(
    debug: Any,
    multi_staffs: list[Any],
    proc_img: Any,
    slots_per_system: list[tuple[int, ...]],
    ref_grand: tuple[bool, ...],
    t_cfg: Any,
    to_input: Callable[[Point2D], Point2D],
    known_clefs: dict[int, list[Any]] | None = None,
) -> list[list[Any]]:
    """Parse all staves on a page and assemble global_num_voices aligned voices with rests."""
    import homr.staff_parsing as sp  # type: ignore[import-untyped]
    from homr.music_xml_generator import EncodedSymbol  # type: ignore[import-untyped]

    num_voices = len(ref_grand)
    results: dict[tuple[int, int], list[Any]] = {}
    regions = sp.StaffRegions(multi_staffs)
    staff_counter = 0
    for voice in range(num_voices):
        for sys_idx, row in enumerate(multi_staffs):
            slots = slots_per_system[sys_idx]
            if voice not in slots:
                continue
            staff = row.staffs[slots.index(voice)]
            parsed = sp.parse_staff_image(debug, staff_counter, staff, proc_img, regions, t_cfg, to_input)
            staff_counter += 1
            if parsed:
                results[(sys_idx, voice)] = parsed
                if known_clefs is not None and voice not in known_clefs:
                    clefs = sp._leading_signs(parsed, ("clef",))
                    if clefs:
                        known_clefs[voice] = clefs

    voices: list[list[Any]] = []
    for voice in range(num_voices):
        voice_syms: list[Any] = []
        for sys_idx, slots in enumerate(slots_per_system):
            symbols = results.get((sys_idx, voice))
            shown = [results[(sys_idx, v)] for v in slots if (sys_idx, v) in results]
            if voice not in slots and shown:
                clefs = (known_clefs or {}).get(voice)
                if not clefs:
                    clefs = next(
                        (sp._leading_signs(results[k], ("clef",)) for k in sorted(results) if k[1] == voice),
                        None,
                    )
                if not clefs and not ref_grand[voice]:
                    clefs = sp._leading_signs(shown[0], ("clef",))
                symbols = sp._measure_rests_like(shown[0], ref_grand[voice], clefs)
            if not symbols:
                continue
            voice_syms.extend(symbols)
            voice_syms.append(EncodedSymbol("newline"))
        voices.append(sp._clean_up_voice(voice_syms))
    return voices
