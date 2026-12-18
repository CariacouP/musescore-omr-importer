"""General music-theory and cross-voice repair for extracted Not Angka measures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

_MAJOR_SEMI = {1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9, 7: 11}


@dataclass
class MeasureHit:
    """Mutable intermediate hit used during beat-level & octave-outlier repair."""

    x_center: int
    x_left: int
    x_right: int
    kind: str  # "note" | "rest" | "dot"
    digit: int = 0
    alt: int = 0
    oct: int = 0
    beam_level: int = 0


def hit_beats(hit: MeasureHit) -> float:
    """Return beat value of a single Not Angka hit relative to one beat-unit digit."""
    if hit.beam_level >= 2:
        return 0.25
    if hit.beam_level == 1:
        return 0.5
    return 1.0


def measure_beats(hits: Sequence[MeasureHit]) -> float:
    """Return total beat count for a measure's hits."""
    return sum(hit_beats(h) for h in hits)


def _has_faint_beam_above(
    band_gray: Optional[np.ndarray],
    x0: int,
    x1: int,
    y_top_est: int,
) -> bool:
    """Check if faint horizontal ink (missed by Otsu) sits above [x0, x1] in band_gray."""
    if band_gray is None or band_gray.size == 0:
        return False
    bh, bw = band_gray.shape[:2]
    xa = max(0, min(bw - 1, x0))
    xb = max(xa + 1, min(bw, x1))
    if (xb - xa) < 10:
        return False
    ya = max(0, y_top_est - 22)
    yb = max(ya + 1, min(bh, y_top_est + 2))
    strip = band_gray[ya:yb, xa:xb]
    if strip.size == 0:
        return False
    local_bg = float(np.percentile(band_gray[max(0, ya - 4) : min(bh, yb + 4), :], 90))
    row_means = np.mean(strip.astype(np.float32), axis=1)
    # A real faint beam darkens >= 60% of columns along at least one horizontal row
    dark_thresh = max(140.0, local_bg - 22.0)
    col_cov = np.mean(strip < dark_thresh, axis=1)
    return bool(float(np.max(col_cov)) >= 0.52 and float(np.min(row_means)) <= local_bg - 14.0)


def _overlaps_peer_beam(x0: int, x1: int, peer_beams: Sequence[Tuple[int, int]]) -> bool:
    mid = 0.5 * (x0 + x1)
    return any((bx0 - 8) <= mid <= (bx1 + 8) and (bx1 - bx0) >= (x1 - x0) * 0.45 for bx0, bx1 in peer_beams)


def repair_measure_hits(
    hits: List[MeasureHit],
    bar_left: int,
    bar_right: int,
    target_beats: Optional[float],
    peer_beams: Sequence[Tuple[int, int]] = (),
    band_gray: Optional[np.ndarray] = None,
    y_top_est: int = 16,
) -> Tuple[List[MeasureHit], List[str]]:
    """Apply conservative, non-destructive rhythm repairs to bring a measure closer to target_beats."""
    out = list(hits)
    notes_log: List[str] = []
    if not out or target_beats is None or target_beats <= 0.5:
        return out, notes_log

    # 1. Remove spurious '1' sitting right on a barline edge when measure is over-length
    while measure_beats(out) >= target_beats + 0.75 and out:
        removed = False
        for idx in (0, len(out) - 1):
            h = out[idx]
            if h.kind == "note" and h.digit == 1 and h.beam_level == 0:
                if abs(h.x_center - bar_left) <= 16 or abs(h.x_center - bar_right) <= 16:
                    out.pop(idx)
                    notes_log.append("drop_barline_edge_1")
                    removed = True
                    break
        if not removed:
            break

    # 2. Remove stray speckle dots right at barline edge or abnormally close to another dot when over-length
    while measure_beats(out) >= target_beats + 0.45 and out:
        xs = [h.x_center for h in out]
        med_dx = float(np.median(np.diff(xs))) if len(xs) >= 2 else max(40.0, (bar_right - bar_left) / max(2.0, target_beats))
        drop_idx: Optional[int] = None
        for idx, h in enumerate(out):
            if h.kind != "dot":
                continue
            near_bar = abs(h.x_center - bar_left) <= 12 or abs(h.x_center - bar_right) <= 12
            if near_bar:
                drop_idx = idx
                break
            if idx > 0 and out[idx - 1].kind == "dot" and (h.x_center - out[idx - 1].x_center) < med_dx * 0.35:
                drop_idx = idx
                break
        if drop_idx is None:
            break
        out.pop(drop_idx)
        notes_log.append("drop_stray_dot")

    # 3. Promote isolated lone beamed note back to quarter if short by exactly 0.5 beat
    if abs((target_beats - measure_beats(out)) - 0.5) <= 0.05:
        for idx, h in enumerate(out):
            if h.beam_level == 1:
                prev_b = out[idx - 1].beam_level if idx > 0 else 0
                next_b = out[idx + 1].beam_level if idx + 1 < len(out) else 0
                if prev_b == 0 and next_b == 0:
                    h.beam_level = 0
                    notes_log.append("unbeam_lone_eighth")
                    break

    # 4. Recover missed beams on tightly spaced adjacent pairs when measure is over-length
    guard = 0
    while measure_beats(out) >= target_beats + 0.75 and guard < 8:
        guard += 1
        xs = [h.x_center for h in out]
        if len(xs) < 2:
            break
        med_dx = float(np.median(np.diff(xs)))
        best_pair: Optional[Tuple[float, int]] = None
        for i in range(len(out) - 1):
            a, b = out[i], out[i + 1]
            if a.beam_level != 0 or b.beam_level != 0:
                continue
            dx = float(b.x_center - a.x_center)
            has_peer = _overlaps_peer_beam(a.x_center, b.x_center, peer_beams)
            has_faint = _has_faint_beam_above(band_gray, a.x_left, b.x_right, y_top_est)
            if has_peer or (dx <= med_dx * 0.78 and has_faint):
                score = (0.0 if has_peer else 1.0) + (dx / max(1.0, med_dx))
                if best_pair is None or score < best_pair[0]:
                    best_pair = (score, i)
        if best_pair is None:
            break
        idx = best_pair[1]
        out[idx].beam_level = 1
        out[idx + 1].beam_level = 1
        notes_log.append("recover_missed_beam_pair")

    return out, notes_log


def repair_voice_octave_outliers(measures_hits: List[List[MeasureHit]]) -> int:
    """Fix isolated >=15-semitone octave spikes caused by stray beam/slur dots above/below a single note."""
    flat: List[MeasureHit] = [h for m in measures_hits for h in m if h.kind == "note" and 1 <= h.digit <= 7]
    if len(flat) < 3:
        return 0
    fixes = 0
    for i in range(1, len(flat) - 1):
        cur = flat[i]
        if cur.oct == 0:
            continue
        prev_p = 12 * flat[i - 1].oct + _MAJOR_SEMI[flat[i - 1].digit]
        cur_p = 12 * cur.oct + _MAJOR_SEMI[cur.digit]
        next_p = 12 * flat[i + 1].oct + _MAJOR_SEMI[flat[i + 1].digit]
        if abs(cur_p - prev_p) >= 15 and abs(cur_p - next_p) >= 15:
            # Try shifting one octave toward midpoint of neighbors
            mid = 0.5 * (prev_p + next_p)
            cand_oct = cur.oct - 1 if cur_p > mid else cur.oct + 1
            cand_p = 12 * cand_oct + _MAJOR_SEMI[cur.digit]
            if abs(cand_p - mid) + 6 < abs(cur_p - mid):
                cur.oct = cand_oct
                fixes += 1
    return fixes


def format_hits_to_measure_str(hits: Sequence[MeasureHit]) -> str:
    """Serialize repaired MeasureHit sequence into canonical Not Angka DSL measure text."""
    if not hits:
        return ""
    parts: List[str] = []
    cur_lvl = 0
    for ht in hits:
        lvl = min(2, max(0, ht.beam_level))
        if lvl != cur_lvl:
            if cur_lvl == 2:
                parts.append("=")
            elif cur_lvl == 1:
                parts.append("_")
            if lvl == 1:
                parts.append("_")
            elif lvl == 2:
                parts.append("=")
            cur_lvl = lvl
        if ht.kind == "dot":
            parts.append(".")
        elif ht.kind == "rest":
            parts.append("0")
        else:
            sym = str(ht.digit)
            if ht.alt > 0:
                sym += "/"
            elif ht.alt < 0:
                sym += "\\"
            if ht.oct > 0:
                sym += "'" * ht.oct
            elif ht.oct < 0:
                sym += "," * (-ht.oct)
            parts.append(sym)
    if cur_lvl == 2:
        parts.append("=")
    elif cur_lvl == 1:
        parts.append("_")
    s_meas = " ".join(parts)
    for ch in ("_", "="):
        while f"{ch} " in s_meas:
            s_meas = s_meas.replace(f"{ch} ", ch)
        while f" {ch}" in s_meas:
            s_meas = s_meas.replace(f" {ch}", ch)
    return s_meas
