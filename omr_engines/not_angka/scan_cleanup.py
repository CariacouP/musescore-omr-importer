"""Scan illumination normalization, deskewing, binding removal, and safe binarization."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np


def normalize_page_width(gray: np.ndarray, min_w: int = 1400, max_w: int = 2600, target_up: int = 1600, target_down: int = 2480) -> np.ndarray:
    """Keep page width inside a predictable pixel range without distorting aspect ratio."""
    h, w = gray.shape[:2]
    if w < min_w and w > 0:
        scale = target_up / float(w)
        return cv2.resize(gray, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)
    if w > max_w:
        scale = target_down / float(w)
        return cv2.resize(gray, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return gray


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Flatten uneven camera-scan shadows/vignettes while leaving clean digital PDFs untouched."""
    h, w = gray.shape[:2]
    if h < 120 or w < 120:
        return gray
    # Check if background is already bright and uniform (clean digital PDF)
    p50, p95 = np.percentile(gray, [50, 95])
    ds = min(1.0, 400.0 / float(max(h, w)))
    small = cv2.resize(gray, (max(32, int(w * ds)), max(32, int(h * ds))), interpolation=cv2.INTER_AREA)
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=7.0)
    bg_std = float(np.std(bg_small))
    if p50 >= 248 and p95 >= 253 and bg_std < 8.0:
        return gray

    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    bg = np.maximum(bg, 40.0)
    ratio = np.clip((gray.astype(np.float32) / bg) * 255.0, 0.0, 255.0).astype(np.uint8)
    # Stretch slightly so paper white is 255 without crushing faint ink
    hi = float(np.percentile(ratio, 92))
    lo = float(np.percentile(ratio, 1))
    if hi - lo >= 40.0:
        stretched = np.clip((ratio.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0.0, 255.0)
        return stretched.astype(np.uint8)
    return ratio


def deskew_coarse_to_fine(gray: np.ndarray, max_angle: float = 5.0) -> np.ndarray:
    """Estimate page skew in [-max_angle, +max_angle] via coarse-to-fine projection variance."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = binary.shape
    scale = min(1.0, 900.0 / float(max(1, w)))
    small = cv2.resize(binary, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
    # Mask outer 5% edges so spiral bindings/borders do not bias skew angle
    sh, sw = small.shape
    mx, my = max(2, int(sw * 0.05)), max(2, int(sh * 0.03))
    small[:, :mx] = 0
    small[:, sw - mx :] = 0
    small[:my, :] = 0
    small[sh - my :, :] = 0

    center = (sw / 2.0, sh / 2.0)

    def _score(angle: float) -> float:
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot = cv2.warpAffine(small, mat, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        return float(np.var(rot.sum(axis=1, dtype=np.float64)))

    coarse_angles = np.linspace(-max_angle, max_angle, int(round(max_angle * 4)) + 1)
    best_angle = float(max(coarse_angles, key=lambda a: _score(float(a))))
    fine_angles = np.linspace(best_angle - 0.6, best_angle + 0.6, 13)
    best_angle = float(max(fine_angles, key=lambda a: _score(float(a))))

    if abs(best_angle) < 0.15:
        return gray

    full_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), best_angle, 1.0)
    return cv2.warpAffine(
        gray,
        full_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def strip_edge_binding(binary_inv: np.ndarray, mask: np.ndarray) -> None:
    """Remove dark spiral-binding coils, punch holes, and scanner shadows touching left/right/top/bottom edges."""
    h, w = binary_inv.shape[:2]
    if h < 200 or w < 200:
        return
    edge_w = max(16, int(w * 0.055))
    edge_h = max(16, int(h * 0.03))
    nl, labels, stats, _ = cv2.connectedComponentsWithStats(binary_inv)
    for idx in range(1, nl):
        x, y, cw, ch, area = [int(v) for v in stats[idx]]
        touches_left = x <= 2 and (x + cw) <= edge_w
        touches_right = (x + cw) >= (w - 2) and x >= (w - edge_w)
        touches_top = y <= 2 and (y + ch) <= edge_h
        touches_bot = (y + ch) >= (h - 2) and y >= (h - edge_h)
        if touches_left or touches_right or touches_top or touches_bot:
            if area >= 20:
                mask[labels == idx] = 255
                binary_inv[labels == idx] = 0

    # Also detect repetitive spiral-coil blobs strictly inside outer 4.5% left/right strip (even if slightly detached)
    strip_w = max(14, int(w * 0.045))
    for side_x0, side_x1 in ((0, strip_w), (w - strip_w, w)):
        sub = binary_inv[:, side_x0:side_x1]
        snl, slbl, sstats, _ = cv2.connectedComponentsWithStats(sub)
        coils = [
            k for k in range(1, snl)
            if int(sstats[k][4]) >= 120 and int(sstats[k][3]) >= 12 and int(sstats[k][2]) >= 8
        ]
        if len(coils) >= 8:
            # Verify vertical span covers >= 40% of page height (characteristic of spiral binding)
            ys = [int(sstats[k][1]) for k in coils]
            if (max(ys) - min(ys)) >= int(h * 0.40):
                for k in coils:
                    mask[:, side_x0:side_x1][slbl == k] = 255
                    sub[slbl == k] = 0


def binarize_page_safe(gray_img: np.ndarray) -> np.ndarray:
    """Binarize grayscale page (ink=255) handling both crisp digital PDFs and uneven/faint scans."""
    _, otsu = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_frac = float(np.mean(otsu > 0))
    # If Otsu looks severely under- or over-inked (e.g. faint dot-matrix or heavy shadow), fall back to adaptive
    if ink_frac < 0.008 or ink_frac > 0.30:
        adap = cv2.adaptiveThreshold(
            gray_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 14
        )
        # Keep adaptive only if its ink density is plausible
        a_frac = float(np.mean(adap > 0))
        if 0.005 <= a_frac <= 0.25:
            return adap
    return otsu


def detect_dashed_dividers(binary_inv: np.ndarray, existing_ys: List[int]) -> List[int]:
    """Detect full-width dashed/dotted horizontal divider lines (e.g. '--------') as system breaks."""
    h, w = binary_inv.shape[:2]
    if h < 400 or w < 400:
        return existing_ys
    # Close small horizontal dash gaps (<= 1.4% page width) while staying 3px tall
    gap_w = max(14, int(w * 0.014))
    closed = cv2.morphologyEx(binary_inv, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (gap_w, 3)))
    min_len = max(120, int(w * 0.55))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1)))
    nl, _lbl, stats, cents = cv2.connectedComponentsWithStats(opened)
    out = list(existing_ys)
    for idx in range(1, nl):
        cw, ch = int(stats[idx][2]), int(stats[idx][3])
        hy = int(round(cents[idx][1]))
        if cw >= min_len and ch <= 14 and int(h * 0.08) <= hy <= int(h * 0.94):
            # Confirm the original strip at hy is thin (not a row of dense text)
            y0, y1 = max(0, hy - 12), min(h, hy + 13)
            proj = np.count_nonzero(binary_inv[y0:y1, :] > 0, axis=1)
            active_rows = int(np.count_nonzero(proj >= max(10, int(w * 0.02))))
            if active_rows <= 10 and not any(abs(hy - ey) <= 18 for ey in out):
                out.append(hy)
    out.sort()
    return out


def looks_like_music_or_text_block(block_bin: np.ndarray) -> bool:
    """Return True if a large closed bounding box actually contains text/music rows rather than an illustration."""
    bh, bw = block_bin.shape[:2]
    if bh < 40 or bw < 40:
        return True
    fill = float(np.mean(block_bin > 0))
    if fill >= 0.42:
        return False
    # Check horizontal projection: text/music has alternating ink rows and whitespace valleys
    row_dens = np.mean(block_bin > 0, axis=1)
    if float(np.max(row_dens)) < 0.02:
        return False
    low_rows = float(np.mean(row_dens < 0.03))
    mid_rows = float(np.mean((row_dens >= 0.03) & (row_dens <= 0.35)))
    # Count alternating peaks in smoothed projection
    k = max(3, min(11, bh // 20))
    smooth = np.convolve(row_dens, np.ones(k) / float(k), mode="same")
    thresh = max(0.025, float(np.max(smooth)) * 0.25)
    above = smooth >= thresh
    transitions = int(np.count_nonzero(above[1:] != above[:-1]))
    # Genuine stacked lyrics/music spans multiple distinct horizontal rows with low overall fill
    return (fill <= 0.24 and transitions >= 4) or (low_rows >= 0.35 and mid_rows >= 0.20 and fill <= 0.28)
