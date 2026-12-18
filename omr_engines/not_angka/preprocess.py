"""PDF rendering, image preprocessing, deskewing, and choral system segmentation."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


from .barlines import (
    detect_band_barlines,
    split_tall_band_by_valleys,
    strip_tall_vertical_strokes,
)
from .row_classifier import (
    compute_band_music_features,
    is_text_like_band_robust,
    ocr_band_is_music,
)
from .scan_cleanup import (
    binarize_page_safe,
    deskew_coarse_to_fine,
    detect_dashed_dividers,
    looks_like_music_or_text_block,
    normalize_illumination,
    normalize_page_width,
    strip_edge_binding,
)


@dataclass
class VoiceBand:
    y_start: int
    y_end: int
    label: str = ""
    barline_xs: List[int] = field(default_factory=list)


@dataclass
class SystemCrop:
    system_index: int
    y_start: int
    y_end: int
    image: np.ndarray
    voice_bands: List[VoiceBand] = field(default_factory=list)
    lyric_bands: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class PageLayout:
    page_index: int
    image: np.ndarray
    header_crop: Optional[np.ndarray]
    systems: List[SystemCrop]
    footer_crop: Optional[np.ndarray] = None


def _find_binary(name: str, extra_paths: List[str]) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found
    for candidate in extra_paths:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def pdf_to_images(pdf_path: str, work_dir: str, dpi: int = 300) -> List[str]:
    """Render a PDF into high-resolution PNG page files using pypdfium2, gs, or pdftoppm."""
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fast pure-Python rendering via pypdfium2 (shared with musescore-omr-importer)
    try:
        import pypdfium2 as pdfium  # type: ignore

        doc = pdfium.PdfDocument(pdf_path)
        pages: List[str] = []
        scale = float(dpi) / 72.0
        for idx in range(len(doc)):
            page = doc[idx]
            pil_img = page.render(scale=scale).to_pil()
            out_file = out_dir / f"page_{idx + 1:03d}.png"
            pil_img.save(str(out_file))
            pages.append(str(out_file))
        doc.close()
        if pages:
            return pages
    except Exception:
        pass

    pattern = str(out_dir / "page_%03d.png")

    gs_bin = _find_binary("gs", ["/opt/homebrew/bin/gs", "/usr/local/bin/gs", "/usr/bin/gs"])
    if gs_bin:
        cmd = [
            gs_bin,
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-sDEVICE=png16m",
            f"-r{dpi}",
            f"-sOutputFile={pattern}",
            pdf_path,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if res.returncode == 0:
            pages = sorted(str(p) for p in out_dir.glob("page_*.png"))
            if pages:
                return pages

    pdftoppm_bin = _find_binary("pdftoppm", ["/opt/homebrew/bin/pdftoppm", "/usr/local/bin/pdftoppm", "/usr/bin/pdftoppm"])
    if pdftoppm_bin:
        prefix = str(out_dir / "page")
        cmd = [pdftoppm_bin, "-png", "-r", str(dpi), pdf_path, prefix]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if res.returncode == 0:
            pages = sorted(str(p) for p in out_dir.glob("page-*.png"))
            if pages:
                return pages

    raise RuntimeError("Cannot convert PDF to images: neither Ghostscript (gs) nor pdftoppm was found.")


def load_grayscale_image(image_path: str) -> np.ndarray:
    """Load an image file as clean 8-bit grayscale, handling alpha channels cleanly."""
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        # Composite RGBA onto white background
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        bgr = img[:, :, :3].astype(np.float32)
        white = np.full_like(bgr, 255.0)
        comp = (bgr * alpha + white * (1.0 - alpha)).astype(np.uint8)
        return cv2.cvtColor(comp, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def preprocess_page_image(gray: np.ndarray) -> np.ndarray:
    """Normalize resolution, flatten scan lighting, deskew, and enhance contrast gently."""
    gray = normalize_page_width(gray)
    lit = normalize_illumination(gray)
    deskewed = _deskew_image(lit)
    # Gentle contrast normalization preserving small dots (no aggressive blur)
    norm = cv2.normalize(deskewed, None, 0, 255, cv2.NORM_MINMAX)
    return norm


def _deskew_image(gray: np.ndarray) -> np.ndarray:
    """Estimate small page skew in [-5.0, +5.0] degrees via coarse-to-fine projection variance."""
    return deskew_coarse_to_fine(gray, max_angle=5.0)


def _strip_borders_and_graphics(binary_inv: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Remove page border frame lines and large graphic illustrations; return interior horizontal divider Ys."""
    h, w = binary_inv.shape[:2]
    clean = binary_inv.copy()
    mask = np.zeros_like(binary_inv)

    # 1. Strip spiral binding coils and dark edge-touching scanner shadows
    strip_edge_binding(clean, mask)

    # 2. Long vertical/horizontal border frame lines (>= 45% of page dimension)
    v_len = max(40, int(h * 0.45))
    v_lines = cv2.morphologyEx(clean, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)))
    v_lines = cv2.dilate(v_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1)))

    h_len = max(40, int(w * 0.45))
    h_lines = cv2.morphologyEx(clean, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)))
    # Record interior full-width horizontal divider line Ys (used as hard system-break boundaries)
    h_divider_ys: List[int] = []
    n_hl, _lbl_h, stats_h, cents_h = cv2.connectedComponentsWithStats(h_lines)
    for idx in range(1, n_hl):
        hy = int(round(cents_h[idx][1]))
        hw = int(stats_h[idx][2])
        if hw >= int(w * 0.50) and int(h * 0.08) <= hy <= int(h * 0.92):
            h_divider_ys.append(hy)
    h_divider_ys.sort()

    h_lines = cv2.dilate(h_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11)))

    mask[v_lines > 0] = 255
    mask[h_lines > 0] = 255
    clean[mask > 0] = 0

    # Also detect dashed horizontal divider lines (e.g. '--------') as system breaks
    h_divider_ys = detect_dashed_dividers(clean, h_divider_ys)

    # 3. Large graphic illustrations (logos, portraits, drawings) — never delete periodic music/text blocks
    closed = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    n_lbl, _labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    min_gh = max(100, int(h * 0.05))
    min_gw = max(100, int(w * 0.06))
    for idx in range(1, n_lbl):
        x, y, cw, ch, _area = [int(v) for v in stats[idx]]
        if ch >= min_gh and cw >= min_gw:
            if looks_like_music_or_text_block(clean[y : y + ch, x : x + cw]):
                continue
            mask[y : y + ch, x : x + cw] = 255
            clean[y : y + ch, x : x + cw] = 0

    return clean, mask, h_divider_ys


def _is_text_like_band(band_bin: np.ndarray) -> bool:
    """Return True if a horizontal band looks like prose/lyrics rather than spaced Not Angka digits."""
    return is_text_like_band_robust(band_bin)


def _find_ink_bands(binary_inv: np.ndarray, min_row_density: float = 0.008, merge_gap: int = 4) -> List[Tuple[int, int]]:
    """Find horizontal [y_start, y_end] bands containing dark ink pixels, ignoring tall brackets and barlines."""
    h, w = binary_inv.shape
    proj_bin = binary_inv
    if h >= 180:
        # Remove tall thin vertical/slightly-tilted strokes (ChoirStaff brackets and barlines) so they never
        # bridge voice bands with dynamics, beams, or lyrics during horizontal projection.
        v_min_h = max(48, int(h * 0.015))
        proj_bin = strip_tall_vertical_strokes(binary_inv, min_h=v_min_h)

    row_counts = np.count_nonzero(proj_bin > 0, axis=1)
    thresh = max(12, int(w * min_row_density))
    active = row_counts >= thresh

    bands: List[Tuple[int, int]] = []
    in_band = False
    start = 0
    for y in range(h):
        if active[y] and not in_band:
            in_band = True
            start = y
        elif not active[y] and in_band:
            in_band = False
            bands.append((start, y))
    if in_band:
        bands.append((start, h))

    if not bands:
        return []

    merged: List[Tuple[int, int]] = [bands[0]]
    for ys, ye in bands[1:]:
        prev_s, prev_e = merged[-1]
        if ys - prev_e <= merge_gap:
            merged[-1] = (prev_s, ye)
        else:
            merged.append((ys, ye))
    # Split any tall merged bands (e.g. slightly skewed or tightly stacked rows) at projection valleys
    if h >= 180:
        split_out: List[Tuple[int, int]] = []
        max_bh = max(78, int(round(w * 0.032)))
        for ys, ye in merged:
            split_out.extend(split_tall_band_by_valleys(proj_bin, ys, ye, max_band_h=max_bh))
        return split_out
    return merged


def _detect_barlines_in_band(band_bin: np.ndarray) -> List[int]:
    """Detect X positions of vertical ('|') or typewriter slash ('/') barlines inside a voice band."""
    xs, _kind = detect_band_barlines(band_bin, allow_slash=True)
    return xs


def _consensus_barlines(voice_bands: List[VoiceBand], tol: int = 14) -> List[int]:
    """Compute shared barline X coordinates agreed upon by >= 2 voices in a system."""
    if not voice_bands:
        return []
    if len(voice_bands) == 1:
        return list(voice_bands[0].barline_xs)

    all_hits: List[Tuple[int, int]] = []
    for v_idx, vb in enumerate(voice_bands):
        for x in vb.barline_xs:
            all_hits.append((x, v_idx))
    all_hits.sort(key=lambda item: item[0])

    clusters: List[List[Tuple[int, int]]] = []
    for x, v_idx in all_hits:
        if clusters and abs(x - clusters[-1][-1][0]) <= tol:
            clusters[-1].append((x, v_idx))
        else:
            clusters.append([(x, v_idx)])

    # Prefer >= 3 votes on 4-voice systems so two vertically aligned '1' digits never split a measure.
    # Then selectively promote 2-vote clusters only inside wide gaps (> 1.45 * median bar span).
    min_votes = 3 if len(voice_bands) >= 4 else 2
    consensus: List[int] = []
    two_vote_cands: List[int] = []
    for cl in clusters:
        distinct_voices = {v_idx for _x, v_idx in cl}
        avg_x = int(round(sum(x for x, _v in cl) / float(len(cl))))
        if len(distinct_voices) >= min_votes:
            consensus.append(avg_x)
        elif len(distinct_voices) >= 2:
            two_vote_cands.append(avg_x)

    if len(consensus) < 2 and min_votes > 2:
        consensus = sorted(set(consensus + two_vote_cands))
    elif len(consensus) >= 2 and two_vote_cands and min_votes > 2:
        spans = [consensus[i + 1] - consensus[i] for i in range(len(consensus) - 1) if (consensus[i + 1] - consensus[i]) >= 120]
        if spans:
            med_span = float(min(spans)) if len(spans) == 2 else float(np.median(spans))
            added: List[int] = []
            for i in range(len(consensus) - 1):
                xa, xb = consensus[i], consensus[i + 1]
                if (xb - xa) >= med_span * 1.45:
                    for cx in two_vote_cands:
                        if (xa + int(med_span * 0.45)) <= cx <= (xb - int(med_span * 0.45)):
                            added.append(cx)
            if added:
                consensus = sorted(consensus + added)

    if len(consensus) >= 2:
        # Remove spurious left-margin voice label stroke if followed immediately (< 35px) by opening barline
        if len(consensus) >= 3 and (consensus[1] - consensus[0]) < 35:
            consensus = consensus[1:]
        return consensus
    # Fallback to the voice with the median barline count
    by_len = sorted(voice_bands, key=lambda vb: len(vb.barline_xs))
    return list(by_len[len(by_len) // 2].barline_xs)


def _classify_system_bands(
    sys_bin: np.ndarray,
    sub_bands: List[Tuple[int, int]],
    sys_gray: Optional[np.ndarray] = None,
    rapid_ocr: object = None,
) -> Tuple[List[VoiceBand], List[Tuple[int, int]]]:
    """Separate music voice rows (S/A/T/B) from lyric rows inside a choral system."""
    if not sub_bands:
        return [], []
    ocr_cache: dict[tuple[int, int], Optional[bool]] = {}

    # Score each band by vertical barline density + narrow isolated-glyph ratio + optional OCR check
    candidates: List[Tuple[int, int, int, List[int], bool, float, float, int]] = []
    for ys, ye in sub_bands:
        bh = ye - ys
        if bh < 6:
            continue
        sub = sys_bin[ys:ye, :]
        wr, nr, ng = compute_band_music_features(sub)
        is_text = _is_text_like_band(sub)
        bars = [] if is_text else _detect_barlines_in_band(sub)
        candidates.append((ys, ye, len(bars), bars, is_text, wr, nr, ng))

    def _ocr_check(ys: int, ye: int) -> Optional[bool]:
        if rapid_ocr is None or sys_gray is None:
            return None
        key = (ys // 16, ye // 16)
        if key not in ocr_cache:
            ocr_cache[key] = ocr_band_is_music(sys_gray[ys:ye, :], rapid_ocr)
        return ocr_cache[key]

    def _is_voice_cand(c: Tuple[int, int, int, List[int], bool, float, float, int]) -> bool:
        ys, ye, cnt, _bars, is_text, wr, nr, ng = c
        if is_text or (ye - ys) < 20 or ng < 4:
            return False
        if cnt >= 2 and nr >= 0.72:
            return True
        if cnt >= 1 and nr >= 0.92 and wr <= 0.05 and ng >= 10:
            return True
        if cnt >= 1 and nr >= 0.86 and wr <= 0.06 and ng >= 8:
            verdict = _ocr_check(ys, ye)
            return True if verdict is None else verdict
        if cnt == 0 and nr >= 0.90 and wr <= 0.05 and ng >= 10:
            return bool(_ocr_check(ys, ye))
        return False

    voice_cands = [c for c in candidates if _is_voice_cand(c)]
    if len(voice_cands) < 1:
        voice_cands = [c for c in candidates if not c[4] and (c[1] - c[0]) >= 20 and c[2] >= 2]
    if len(voice_cands) >= 1:
        # Keep top 4 if more than 4 (e.g. beams/dots detached slightly)
        if len(voice_cands) > 4:
            voice_cands = sorted(
                sorted(voice_cands, key=lambda c: (c[2], c[6]), reverse=True)[:4],
                key=lambda c: c[0],
            )
        label_map = {
            4: ["S", "A", "T", "B"],
            3: ["S", "A", "B"],
            2: ["S", "T"],
            1: ["S"],
        }
        labels = label_map.get(len(voice_cands), [f"V{i+1}" for i in range(len(voice_cands))])
        voice_bands = [
            VoiceBand(y_start=ys, y_end=ye, label=lbl, barline_xs=bars)
            for (ys, ye, _cnt, bars, _is_txt, _wr, _nr, _ng), lbl in zip(voice_cands, labels)
        ]
        shared_bars = _consensus_barlines(voice_bands)
        if len(shared_bars) >= 2:
            for vb in voice_bands:
                vb.barline_xs = list(shared_bars)
        voice_set = {(vb.y_start, vb.y_end) for vb in voice_bands}
        lyric_bands = [(ys, ye) for ys, ye, _cnt, _bars, _is_txt, _wr, _nr, _ng in candidates if (ys, ye) not in voice_set]
        return voice_bands, lyric_bands

    # Fallback: treat all reasonably tall bands except last as voice bands if 4+ bands exist
    if len(candidates) >= 5:
        labels = ["S", "A", "T", "B"]
        voice_bands = [
            VoiceBand(y_start=ys, y_end=ye, label=lbl, barline_xs=bars)
            for (ys, ye, _cnt, bars, _is_txt, _wr, _nr, _ng), lbl in zip(candidates[:4], labels)
        ]
        lyric_bands = [(ys, ye) for ys, ye, _cnt, _bars, _is_txt, _wr, _nr, _ng in candidates[4:]]
        return voice_bands, lyric_bands

    return [], [(ys, ye) for ys, ye, _cnt, _bars, _is_txt, _wr, _nr, _ng in candidates]


def _suppress_watermark_and_decorative_border(gray_img: np.ndarray, ink_cutoff: int = 130) -> np.ndarray:
    """Whiten light/medium grey background watermarks and decorative outer page borders."""
    cleaned = np.where(gray_img > ink_cutoff, 255, gray_img).astype(np.uint8)
    h, w = cleaned.shape[:2]
    mx = max(12, int(w * 0.055))
    my = max(12, int(h * 0.045))
    # Preserve thin (<= 12px tall) full-width horizontal system divider lines even if printed in medium grey
    soft_bin = (gray_img < 215).astype(np.uint8) * 255
    div_len = max(60, int(w * 0.55))
    h_divs = cv2.morphologyEx(soft_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (div_len, 1)))
    n_hd, hd_lbl, hd_stats, _ = cv2.connectedComponentsWithStats(h_divs)
    for k in range(1, n_hd):
        if int(hd_stats[k][3]) <= 12 and int(hd_stats[k][2]) >= div_len:
            cleaned[hd_lbl == k] = 0
    # Whiten outer decorative border strips (e.g. repeating musical-note frames) when dense ink sits on margins
    dark = cleaned < 200
    left_density = float(np.mean(dark[:, :mx]))
    right_density = float(np.mean(dark[:, w - mx :]))
    top_density = float(np.mean(dark[:my, :]))
    bot_density = float(np.mean(dark[h - my :, :]))
    if left_density >= 0.02 and right_density >= 0.02:
        cleaned[:, :mx] = 255
        cleaned[:, w - mx :] = 255
    if top_density >= 0.02 and bot_density >= 0.02:
        cleaned[:my, :] = 255
        cleaned[h - my :, :] = 255
    return cleaned


def segment_page(gray_img: np.ndarray, page_index: int = 0, rapid_ocr: object = None) -> PageLayout:
    """Segment a preprocessed grayscale page into header crop and choral Not Angka systems."""
    layout = _segment_page_core(gray_img, page_index=page_index, rapid_ocr=rapid_ocr)
    if layout.systems:
        return layout

    # Fallback for pages with heavy grey watermarks or decorative note-frame borders that defeat Otsu
    cleaned = _suppress_watermark_and_decorative_border(gray_img, ink_cutoff=130)
    fallback = _segment_page_core(cleaned, page_index=page_index, rapid_ocr=rapid_ocr)
    return fallback if fallback.systems else layout


def _segment_page_core(gray_img: np.ndarray, page_index: int = 0, rapid_ocr: object = None) -> PageLayout:
    """Core horizontal-projection and barline-based page segmentation."""
    h, w = gray_img.shape[:2]
    raw_binary_inv = binarize_page_safe(gray_img)
    binary_inv, stripped_mask, h_divider_ys = _strip_borders_and_graphics(raw_binary_inv)

    # Whiten out stripped borders and large illustrations on a working grayscale copy for system crops
    clean_gray = gray_img.copy()
    clean_gray[stripped_mask > 0] = 255

    bands = _find_ink_bands(binary_inv, min_row_density=0.008, merge_gap=3)
    if not bands:
        return PageLayout(page_index=page_index, image=gray_img, header_crop=clean_gray, systems=[])

    # Identify which non-text bands are musical rows (barlines + narrow isolated glyphs + optional OCR check)
    band_bars_all: List[List[int]] = []
    band_feats: List[Tuple[float, float, int]] = []
    band_is_text: List[bool] = []
    for ys, ye in bands:
        if (ye - ys) < 20:
            band_bars_all.append([])
            band_feats.append((1.0, 0.0, 0))
            band_is_text.append(True)
            continue
        sub = binary_inv[ys:ye, :]
        wr, nr, ng = compute_band_music_features(sub)
        is_txt = _is_text_like_band(sub)
        band_feats.append((wr, nr, ng))
        band_is_text.append(is_txt)
        band_bars_all.append([] if is_txt else _detect_barlines_in_band(sub))

    music_band_indices: List[int] = []
    for idx, (ys, ye) in enumerate(bands):
        if band_is_text[idx] or (ye - ys) < 20:
            continue
        cnt = len(band_bars_all[idx])
        wr, nr, ng = band_feats[idx]
        if cnt >= 2 and nr >= 0.72 and ng >= 6:
            music_band_indices.append(idx)
        elif cnt >= 1 and nr >= 0.92 and wr <= 0.05 and ng >= 10:
            music_band_indices.append(idx)
        elif cnt >= 1 and nr >= 0.86 and wr <= 0.06 and ng >= 10:
            if rapid_ocr is not None:
                verdict = ocr_band_is_music(clean_gray[ys:ye, :], rapid_ocr)
                if verdict is False:
                    continue
            music_band_indices.append(idx)
        elif cnt == 0 and nr >= 0.90 and wr <= 0.05 and ng >= 10 and rapid_ocr is not None:
            if ocr_band_is_music(clean_gray[ys:ye, :], rapid_ocr) is True:
                music_band_indices.append(idx)

    if not music_band_indices:
        music_band_indices = [idx for idx, b in enumerate(band_bars_all) if len(b) >= 2]

    if not music_band_indices:
        return PageLayout(page_index=page_index, image=gray_img, header_crop=clean_gray, systems=[])

    pad_top = max(12, int(h * 0.008))
    pad_bot = max(14, int(h * 0.010))

    # Walk above the first music band to include thin beam/octave-dot rows before splitting header vs System 1
    first_sys_start_band = music_band_indices[0]
    while first_sys_start_band > 0:
        prev_s, prev_e = bands[first_sys_start_band - 1]
        gap_above = bands[first_sys_start_band][0] - prev_e
        is_divider = any(prev_s <= dy <= prev_e for dy in h_divider_ys)
        if not is_divider and gap_above <= max(24, int(h * 0.014)) and (prev_e - prev_s) <= 12:
            first_sys_start_band -= 1
        else:
            break

    first_sys_y = bands[first_sys_start_band][0] - pad_top
    if first_sys_start_band > 0:
        first_sys_y = max(bands[first_sys_start_band - 1][1] + 2, first_sys_y)
    header_y_end = max(10, min(h, first_sys_y))
    header_crop = clean_gray[0:header_y_end, :]

    # Group music bands into systems using K-aligned gaps or 4-voice clustering.
    # Notice: inside a system, inter-voice gaps can have a lyric row (e.g. SAT: between T and B),
    # whereas between two systems there is always a lyric row (or clear gap) + beam space.
    # Even better: check if consecutive music bands share matching barline X positions!
    band_bars = {idx: _detect_barlines_in_band(binary_inv[bands[idx][0]:bands[idx][1], :]) for idx in music_band_indices}

    def _bars_match(bars_a: List[int], bars_b: List[int], tol: int = 16) -> bool:
        if not bars_a or not bars_b:
            return False
        # Ignore far-left clef/brace strokes (< 10% width)
        fa = [x for x in bars_a if x > w * 0.12]
        fb = [x for x in bars_b if x > w * 0.12]
        if len(fa) < 2 or len(fb) < 2:
            return False
        matches = sum(1 for xa in fa if any(abs(xa - xb) <= tol for xb in fb))
        return matches >= max(2, min(len(fa), len(fb)) // 2)

    sys_clusters: List[List[int]] = [[music_band_indices[0]]]
    for idx in music_band_indices[1:]:
        prev_cluster = sys_clusters[-1]
        prev_idx = prev_cluster[-1]
        y_prev_end = bands[prev_idx][1]
        y_cur_start = bands[idx][0]
        gap = y_cur_start - y_prev_end
        # Hard system break if a full-width horizontal divider line or >= 2 tightly-stacked lyric verses sit between them
        has_divider = any(y_prev_end <= dy <= y_cur_start for dy in h_divider_ys)
        wide_text_bands: List[Tuple[int, int]] = []
        for b_i in range(prev_idx + 1, idx):
            by0, by1 = bands[b_i]
            if not (16 <= (by1 - by0) <= 60):
                continue
            sub_b = binary_inv[by0:by1, :]
            if not _is_text_like_band(sub_b):
                continue
            # Ignore narrow dynamic/tempo markings (mp, mf, rit..) and sparse hairpins (<, >);
            # only count wide lyric rows (>= 35% page width AND >= 12 letter-sized components).
            col_ink = np.flatnonzero(np.any(sub_b > 0, axis=0))
            if col_ink.size >= 2 and (int(col_ink[-1]) - int(col_ink[0])) >= int(w * 0.35):
                nl_b, _lb, st_b, _cb = cv2.connectedComponentsWithStats(sub_b)
                n_letters = sum(
                    1
                    for k in range(1, nl_b)
                    if 8 <= int(st_b[k][3]) <= 48 and 3 <= int(st_b[k][2]) <= 45
                )
                if n_letters >= 12:
                    wide_text_bands.append((by0, by1))
        has_stacked_verses = (
            len(wide_text_bands) >= 3
            or (
                len(wide_text_bands) == 2
                and not _bars_match(band_bars[prev_idx], band_bars[idx])
                and (wide_text_bands[1][0] - wide_text_bands[0][1]) <= max(28, int(h * 0.010))
            )
        )
        # If a continuous vertical ChoirStaff bracket in the left margin joins prev_idx and idx,
        # they belong to the same choral system regardless of intervening expression/crescendo rows.
        bracket_strip = binary_inv[y_prev_end:y_cur_start, 0 : max(20, int(w * 0.16))]
        if bracket_strip.size > 0 and bracket_strip.shape[0] >= 10:
            col_cov = np.mean(bracket_strip > 0, axis=0)
            has_left_bracket = float(np.max(col_cov)) >= 0.85
        else:
            has_left_bracket = False
        # Belongs to the same system if no divider/multi-verse break, within intra-system gap, barlines align, and cluster < 4
        same_bars = _bars_match(band_bars[prev_idx], band_bars[idx])
        has_inter_lyric_without_bars = bool(wide_text_bands) and not same_bars and not has_left_bracket
        if (
            not has_divider
            and not has_inter_lyric_without_bars
            and (has_left_bracket or not has_stacked_verses)
            and len(prev_cluster) < 4
            and gap <= int(h * 0.068)
            and (same_bars or gap <= h * 0.035)
        ):
            prev_cluster.append(idx)
        else:
            sys_clusters.append([idx])

    systems: List[SystemCrop] = []
    prev_sys_end_band = -1
    prev_y_end = header_y_end

    for s_idx, cluster in enumerate(sys_clusters):
        start_band = cluster[0]
        end_band = cluster[-1]

        # Include thin bands (e.g. beams/octave dots) right above first voice band
        while start_band > 0 and (start_band - 1) > prev_sys_end_band:
            prev_s, prev_e = bands[start_band - 1]
            if prev_e <= header_y_end:
                break
            gap_above = bands[start_band][0] - prev_e
            if gap_above <= max(24, int(h * 0.014)) and (prev_e - prev_s) <= 16:
                start_band -= 1
            else:
                break

        # Include lyric row(s) directly below the last voice band of this system,
        # stopping before thin beam bands belonging to the next system
        next_sys_first_band = sys_clusters[s_idx + 1][0] if (s_idx + 1 < len(sys_clusters)) else len(bands)
        max_lyric_gap = max(24, int(h * 0.018))
        while end_band + 1 < next_sys_first_band:
            cand = end_band + 1
            cand_s, cand_e = bands[cand]
            gap_below = cand_s - bands[end_band][1]
            if (cand_e - cand_s) <= 10 and next_sys_first_band < len(bands):
                gap_to_next_sys = bands[next_sys_first_band][0] - cand_e
                if gap_to_next_sys <= 24:
                    break
            if gap_below <= max_lyric_gap:
                end_band = cand
            else:
                break

        y_start = max(prev_y_end, bands[start_band][0] - pad_top)
        y_end = min(h, bands[end_band][1] + pad_bot)
        if next_sys_first_band < len(bands):
            y_end = min(y_end, max(y_start + 10, bands[next_sys_first_band][0] - 8))
        prev_sys_end_band = end_band
        prev_y_end = y_end
        crop = clean_gray[y_start:y_end, :]

        # Recompute sub-bands inside crop for accurate voice/lyric classification
        crop_bin = binary_inv[y_start:y_end, :]
        sub_bands = _find_ink_bands(crop_bin, min_row_density=0.008, merge_gap=3)
        voice_bands, lyric_bands = _classify_system_bands(
            crop_bin, sub_bands, sys_gray=crop, rapid_ocr=rapid_ocr
        )

        systems.append(
            SystemCrop(
                system_index=s_idx + 1,
                y_start=y_start,
                y_end=y_end,
                image=crop,
                voice_bands=voice_bands,
                lyric_bands=lyric_bands,
            )
        )

    footer_crop: Optional[np.ndarray] = None
    if systems and systems[-1].y_end + 30 < h:
        footer_crop = clean_gray[systems[-1].y_end : h, :]

    return PageLayout(
        page_index=page_index,
        image=gray_img,
        header_crop=header_crop,
        systems=systems,
        footer_crop=footer_crop,
    )


def load_and_segment_input(input_path: str, dpi: int = 300) -> List[PageLayout]:
    """Load an image or PDF file, preprocess all pages, and segment into choral systems."""
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(f"Input scan not found: {input_path}")

    layouts: List[PageLayout] = []
    if p.suffix.lower() == ".pdf":
        with tempfile.TemporaryDirectory(prefix="na_pdf_") as tmp_dir:
            page_files = pdf_to_images(str(p), tmp_dir, dpi=dpi)
            for idx, page_file in enumerate(page_files):
                gray = load_grayscale_image(page_file)
                pre = preprocess_page_image(gray)
                layouts.append(segment_page(pre, page_index=idx))
    else:
        gray = load_grayscale_image(str(p))
        pre = preprocess_page_image(gray)
        layouts.append(segment_page(pre, page_index=0))

    return layouts
