"""Tilt-tolerant barline detection (| and /) and valley-based band splitting."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np


def strip_tall_vertical_strokes(binary_inv: np.ndarray, min_h: int = 52) -> np.ndarray:
    """Return a copy of binary_inv with tall thin vertical/slightly-tilted barlines & brackets removed."""
    h, _w = binary_inv.shape[:2]
    if h < min_h:
        return binary_inv
    # Bridge tiny vertical breaks caused by scan noise before checking tall connected components
    v_bridge = cv2.morphologyEx(binary_inv, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    nl, labels, stats, _ = cv2.connectedComponentsWithStats(v_bridge)
    thin_v = np.zeros_like(binary_inv)
    for k in range(1, nl):
        cw, ch, area = int(stats[k][2]), int(stats[k][3]), int(stats[k][4])
        if ch >= min_h and cw <= max(18, int(ch * 0.14)) and (ch / float(max(1, cw))) >= 3.2:
            # Verify it really is a slender stroke (low horizontal ink per row)
            if (area / float(max(1, ch))) <= 9.0:
                thin_v[labels == k] = 255
    if not np.any(thin_v):
        return binary_inv
    thin_v = cv2.dilate(thin_v, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
    return cv2.subtract(binary_inv, thin_v)


def split_tall_band_by_valleys(
    proj_bin: np.ndarray,
    ys: int,
    ye: int,
    max_band_h: int = 92,
) -> List[Tuple[int, int]]:
    """Recursively split a merged tall horizontal band at deep horizontal projection valleys."""
    bh = ye - ys
    if bh <= max_band_h:
        return [(ys, ye)]
    sub = proj_bin[ys:ye, :]
    row_counts = np.count_nonzero(sub > 0, axis=1).astype(np.float64)
    k = 5
    smooth = np.convolve(row_counts, np.ones(k) / float(k), mode="same")
    peak = float(np.max(smooth))
    if peak <= 0.0:
        return [(ys, ye)]

    # Search interior [margin, bh - margin] for deep local minima
    margin = max(24, int(max_band_h * 0.32))
    if bh <= 2 * margin + 4:
        return [(ys, ye)]

    valley_thresh = max(3.0, peak * 0.28)
    best_y = -1
    best_val = valley_thresh + 1.0
    # Prefer the deepest valley; break ties toward keeping balanced splits
    mid = bh / 2.0
    for r in range(margin, bh - margin):
        val = smooth[r]
        if val <= valley_thresh and val <= smooth[r - 1] and val <= smooth[r + 1]:
            if val < best_val - 0.5 or (abs(val - best_val) <= 0.5 and abs(r - mid) < abs(best_y - mid)):
                best_val = val
                best_y = r

    if best_y < 0:
        # Fallback: relax threshold slightly for very skewed/touching scans (only if clearly a multi-row band)
        if bh >= int(max_band_h * 1.25):
            idx = margin + int(np.argmin(smooth[margin : bh - margin]))
            if smooth[idx] <= peak * 0.56:
                best_y = idx
        if best_y < 0:
            return [(ys, ye)]

    # Trim empty whitespace around the cut
    cut = ys + best_y
    top_end = cut
    while top_end > ys + 10 and row_counts[top_end - 1 - ys] <= max(2.0, peak * 0.08):
        top_end -= 1
    bot_start = cut
    while bot_start < ye - 10 and row_counts[bot_start - ys] <= max(2.0, peak * 0.08):
        bot_start += 1

    out: List[Tuple[int, int]] = []
    if top_end - ys >= 14:
        out.extend(split_tall_band_by_valleys(proj_bin, ys, top_end, max_band_h=max_band_h))
    if ye - bot_start >= 14:
        out.extend(split_tall_band_by_valleys(proj_bin, bot_start, ye, max_band_h=max_band_h))
    return out or [(ys, ye)]


def detect_vertical_barlines_tolerant(band_bin: np.ndarray) -> List[int]:
    """Detect '|' barlines tolerating slight scan tilt (up to ~5 deg), thickness (<=12px), and faint breaks."""
    bh, bw = band_bin.shape[:2]
    if bh < 14 or bw < 20:
        return []

    # Bridge tiny vertical gaps (e.g. faint dot-matrix/scan barlines)
    bridged = cv2.morphologyEx(band_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    nl, labels, stats, centroids = cv2.connectedComponentsWithStats(bridged)

    # Estimate typical glyph height in band so barline height is relative to glyphs, not padded band height
    glyph_hs = [
        int(stats[i][3])
        for i in range(1, nl)
        if 12 <= int(stats[i][3]) <= max(80, bh) and 3 <= int(stats[i][2]) <= 45
    ]
    med_h = float(np.median(glyph_hs)) if glyph_hs else float(bh * 0.65)
    v_min = max(20, int(min(bh * 0.52, max(med_h * 0.85, bh * 0.40))))

    xs: List[int] = []
    for idx in range(1, nl):
        x, y, cw, ch, area = [int(v) for v in stats[idx]]
        if ch < v_min:
            continue
        max_cw = max(10, min(18, int(ch * 0.30)))
        if cw > max_cw:
            continue
        if (ch / float(max(1, cw))) < 2.4:
            continue

        # Average stroke width per row must be thin (rejects '0', bold '1', 'I' with wide serifs)
        avg_w = area / float(max(1, ch))
        if avg_w > 8.5:
            continue

        # Check horizontal isolation at top, mid, bottom (not fused to a digit body)
        sub_mask = (labels[y : y + ch, x : x + cw] == idx)
        row_widths = np.count_nonzero(sub_mask, axis=1)
        # Reject '1' with a wide base serif (> 2.5 * median row width)
        med_rw = float(np.median(row_widths[row_widths > 0])) if np.any(row_widths > 0) else 1.0
        if float(np.max(row_widths)) > max(7.0, med_rw * 2.5):
            continue

        # Also check that the barline spans continuously with >= 75% of rows populated
        if float(np.mean(row_widths > 0)) < 0.75:
            continue

        xs.append(int(round(centroids[idx][0])))

    xs.sort()
    merged: List[int] = []
    min_dist = max(14, int(med_h * 0.45))
    for x in xs:
        if not merged or (x - merged[-1]) > min_dist:
            merged.append(x)
    return merged


def detect_slash_barlines(band_bin: np.ndarray) -> List[int]:
    """Detect isolated forward-slash '/' barlines used in typewriter Not Angka (e.g. '1 . 1 . /')."""
    bh, bw = band_bin.shape[:2]
    if bh < 14 or bw < 20:
        return []

    bridged = cv2.morphologyEx(band_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    nl, labels, stats, centroids = cv2.connectedComponentsWithStats(bridged)

    glyph_hs = [
        int(stats[i][3])
        for i in range(1, nl)
        if 12 <= int(stats[i][3]) <= max(80, bh) and 3 <= int(stats[i][2]) <= 45
    ]
    med_h = float(np.median(glyph_hs)) if glyph_hs else float(bh * 0.65)
    min_h = max(22, int(med_h * 0.80))

    xs: List[int] = []
    for idx in range(1, nl):
        x, y, cw, ch, area = [int(v) for v in stats[idx]]
        if ch < min_h or cw < 6 or cw > int(ch * 0.95):
            continue
        aspect = cw / float(max(1, ch))
        if not (0.20 <= aspect <= 0.88):
            continue
        fill = area / float(max(1, cw * ch))
        if fill > 0.38:
            continue

        sub = (labels[y : y + ch, x : x + cw] == idx).astype(np.uint8) * 255
        # Verify thin continuous positive diagonal '/' (bottom-left to top-right) with minimal extra ink
        diag = np.zeros_like(sub)
        cv2.line(diag, (0, ch - 1), (cw - 1, 0), 255, thickness=max(3, min(7, cw // 3)))
        on_diag = int(np.count_nonzero((sub > 0) & (diag > 0)))
        total_ink = max(1, int(np.count_nonzero(sub > 0)))
        if (on_diag / float(total_ink)) < 0.78:
            continue
        # Ensure it actually reaches near both opposite corners (rejects '7' which has top-left & bottom-left)
        q = max(2, min(ch, cw) // 4)
        has_tr = bool(np.any(sub[:q, cw - q :] > 0))
        has_bl = bool(np.any(sub[ch - q :, :q] > 0))
        has_tl = bool(np.any(sub[:q, :q] > 0))
        has_br = bool(np.any(sub[ch - q :, cw - q :] > 0))
        if has_tr and has_bl and not (has_tl and has_br):
            # Also reject '7' (top horizontal bar)
            top_row_ink = int(np.count_nonzero(sub[: max(3, ch // 6), :] > 0))
            if top_row_ink > total_ink * 0.35:
                continue
            xs.append(int(round(centroids[idx][0])))

    xs.sort()
    merged: List[int] = []
    min_dist = max(14, int(med_h * 0.45))
    for x in xs:
        if not merged or (x - merged[-1]) > min_dist:
            merged.append(x)
    return merged


def detect_band_barlines(band_bin: np.ndarray, allow_slash: bool = True) -> Tuple[List[int], str]:
    """Detect barline X coordinates in a voice band; returns (xs, kind) where kind is 'pipe' or 'slash'."""
    pipes = detect_vertical_barlines_tolerant(band_bin)
    if len(pipes) >= 2 or not allow_slash:
        return pipes, "pipe"
    slashes = detect_slash_barlines(band_bin)
    if len(slashes) >= 2 and len(slashes) > len(pipes):
        return slashes, "slash"
    return pipes, "pipe"
