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
    """Normalize resolution, deskew slightly tilted scans, and enhance contrast gently."""
    h, w = gray.shape[:2]
    # Upscale small scans so tiny octave dots and beams remain crisp (>= 1400px wide)
    if w < 1400:
        scale = 1600.0 / float(w)
        gray = cv2.resize(gray, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)

    deskewed = _deskew_image(gray)
    # Gentle contrast normalization preserving small dots (no aggressive blur)
    norm = cv2.normalize(deskewed, None, 0, 255, cv2.NORM_MINMAX)
    return norm


def _deskew_image(gray: np.ndarray) -> np.ndarray:
    """Estimate small page skew in [-4.0, +4.0] degrees via horizontal projection variance."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Downsample for fast angle search
    h, w = binary.shape
    scale = min(1.0, 900.0 / float(w))
    small = cv2.resize(binary, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    best_angle = 0.0
    best_score = -1.0
    sh, sw = small.shape
    center = (sw / 2.0, sh / 2.0)

    for angle in np.linspace(-3.0, 3.0, 25):
        mat = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rot = cv2.warpAffine(small, mat, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        proj = rot.sum(axis=1, dtype=np.float64)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    if abs(best_angle) < 0.2:
        return gray

    full_center = (w / 2.0, h / 2.0)
    full_mat = cv2.getRotationMatrix2D(full_center, best_angle, 1.0)
    return cv2.warpAffine(
        gray,
        full_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def _strip_borders_and_graphics(binary_inv: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Remove page border frame lines and large graphic illustrations; return interior horizontal divider Ys."""
    h, w = binary_inv.shape[:2]
    clean = binary_inv.copy()
    mask = np.zeros_like(binary_inv)

    # 1. Long vertical/horizontal border frame lines (>= 45% of page dimension)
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

    # 2. Large graphic illustrations (logos, portraits, drawings spanning multiple rows)
    closed = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    n_lbl, _labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    min_gh = max(100, int(h * 0.05))
    min_gw = max(100, int(w * 0.06))
    for idx in range(1, n_lbl):
        x, y, cw, ch, _area = [int(v) for v in stats[idx]]
        if ch >= min_gh and cw >= min_gw:
            mask[y : y + ch, x : x + cw] = 255
            clean[y : y + ch, x : x + cw] = 0

    return clean, mask, h_divider_ys


def _is_text_like_band(band_bin: np.ndarray) -> bool:
    """Return True if a horizontal band looks like prose/lyrics rather than spaced Not Angka digits."""
    bh, bw = band_bin.shape[:2]
    if bh < 10 or bw < 20:
        return True
    close_w = max(7, min(11, int(round(bh * 0.22))))
    hclose = cv2.morphologyEx(band_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (close_w, 1)))
    nl, _labels, stats, _ = cv2.connectedComponentsWithStats(hclose)
    widths = [int(stats[k][2]) for k in range(1, nl) if stats[k][3] >= bh * 0.35 and stats[k][2] >= 3]
    if not widths:
        return True
    wide_words = sum(1 for ww in widths if ww >= bh * 1.8)
    return (wide_words / float(len(widths))) >= 0.10


def _find_ink_bands(binary_inv: np.ndarray, min_row_density: float = 0.008, merge_gap: int = 4) -> List[Tuple[int, int]]:
    """Find horizontal [y_start, y_end] bands containing dark ink pixels, ignoring tall brackets and barlines."""
    h, w = binary_inv.shape
    proj_bin = binary_inv
    if h >= 250:
        # Remove tall thin vertical strokes (ChoirStaff brackets and barlines) so they never bridge
        # voice bands with dynamics, beams, or lyrics during horizontal projection.
        v_min_h = max(52, int(h * 0.015))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_min_h))
        v_lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, v_kernel)
        if np.any(v_lines):
            nl, labels, stats, _ = cv2.connectedComponentsWithStats(v_lines)
            thin_v = np.zeros_like(binary_inv)
            for k in range(1, nl):
                if int(stats[k][2]) <= 10 and int(stats[k][3]) >= v_min_h:
                    thin_v[labels == k] = 255
            if np.any(thin_v):
                thin_v = cv2.dilate(thin_v, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
                proj_bin = cv2.subtract(binary_inv, thin_v)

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
    return merged


def _detect_barlines_in_band(band_bin: np.ndarray) -> List[int]:
    """Detect X positions of vertical barlines inside a voice band."""
    bh, bw = band_bin.shape
    if bh < 14 or bw < 20:
        return []

    # A barline is an isolated tall vertical stroke (>= 28px and >= 72% of band height; rejects 22-26px lyric 'i'/'l')
    v_len = max(28, int(bh * 0.72))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    vert = cv2.morphologyEx(band_bin, cv2.MORPH_OPEN, v_kernel)

    # Also compute original connected components so wide digits ('0', serif '1') are never mistaken for '|'
    _orig_n, orig_labels, orig_stats, _ = cv2.connectedComponentsWithStats(band_bin)

    num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(vert)
    xs: List[int] = []
    for idx in range(1, num_labels):
        x, y, cw, ch, _area = [int(v) for v in stats[idx]]
        if ch >= v_len and cw <= 5:
            # Verify the parent connected component in band_bin is thin (not a wide digit like '0')
            ymid = min(bh - 1, y + ch // 2)
            xmid = min(bw - 1, x + cw // 2)
            parent_lbl = int(orig_labels[ymid, xmid])
            if parent_lbl > 0:
                parent_w = int(orig_stats[parent_lbl][2])
                if parent_w > 8:
                    continue
            # Ensure stroke is isolated horizontally near top, middle, and bottom
            x0, x1 = max(0, x - 6), min(bw, x + cw + 6)
            isolated = True
            for frac in (0.12, 0.5, 0.88):
                yc = min(bh - 1, y + int(ch * frac))
                if int(np.count_nonzero(band_bin[yc, x0:x1])) > cw + 2:
                    isolated = False
                    break
            if isolated:
                xs.append(int(round(centroids[idx][0])))

    xs.sort()
    merged: List[int] = []
    min_dist = max(16, int(bh * 0.45))
    for x in xs:
        if not merged or (x - merged[-1]) > min_dist:
            merged.append(x)
    return merged


def _consensus_barlines(voice_bands: List[VoiceBand], tol: int = 10) -> List[int]:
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

    min_votes = 3 if len(voice_bands) >= 4 else 2
    consensus: List[int] = []
    for cl in clusters:
        distinct_voices = {v_idx for _x, v_idx in cl}
        if len(distinct_voices) >= min_votes:
            avg_x = int(round(sum(x for x, _v in cl) / float(len(cl))))
            consensus.append(avg_x)

    if len(consensus) < 2 and min_votes > 2:
        consensus = []
        for cl in clusters:
            distinct_voices = {v_idx for _x, v_idx in cl}
            if len(distinct_voices) >= 2:
                avg_x = int(round(sum(x for x, _v in cl) / float(len(cl))))
                consensus.append(avg_x)

    if len(consensus) >= 2:
        # Remove spurious left-margin voice label stroke if followed immediately (< 35px) by opening barline
        if len(consensus) >= 3 and (consensus[1] - consensus[0]) < 35:
            consensus = consensus[1:]
        return consensus
    # Fallback to the voice with the median barline count
    by_len = sorted(voice_bands, key=lambda vb: len(vb.barline_xs))
    return list(by_len[len(by_len) // 2].barline_xs)


def _classify_system_bands(
    sys_bin: np.ndarray, sub_bands: List[Tuple[int, int]]
) -> Tuple[List[VoiceBand], List[Tuple[int, int]]]:
    """Separate music voice rows (S/A/T/B) from lyric rows inside a choral system."""
    if not sub_bands:
        return [], []

    # Score each band by vertical barline density + height, excluding prose/lyric bands
    candidates: List[Tuple[int, int, int, List[int], bool]] = []
    for ys, ye in sub_bands:
        bh = ye - ys
        if bh < 6:
            continue
        sub = sys_bin[ys:ye, :]
        is_text = _is_text_like_band(sub)
        bars = [] if is_text else _detect_barlines_in_band(sub)
        candidates.append((ys, ye, len(bars), bars, is_text))

    # Music voice bands are >= 22px tall, non-text, and contain multiple barlines (>= 3)
    voice_cands = [c for c in candidates if not c[4] and (c[1] - c[0]) >= 22 and c[2] >= 3]
    if len(voice_cands) < 2:
        voice_cands = [c for c in candidates if not c[4] and (c[1] - c[0]) >= 20 and c[2] >= 2]
    if len(voice_cands) >= 1:
        # Keep top 4 if more than 4 (e.g. beams/dots detached slightly)
        if len(voice_cands) > 4:
            voice_cands = sorted(
                sorted(voice_cands, key=lambda c: c[2], reverse=True)[:4],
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
            for (ys, ye, _cnt, bars, _is_txt), lbl in zip(voice_cands, labels)
        ]
        shared_bars = _consensus_barlines(voice_bands)
        if len(shared_bars) >= 2:
            for vb in voice_bands:
                vb.barline_xs = list(shared_bars)
        voice_set = {(vb.y_start, vb.y_end) for vb in voice_bands}
        lyric_bands = [(ys, ye) for ys, ye, _cnt, _bars, _is_txt in candidates if (ys, ye) not in voice_set]
        return voice_bands, lyric_bands

    # Fallback: treat all reasonably tall bands except last as voice bands if 4+ bands exist
    if len(candidates) >= 5:
        labels = ["S", "A", "T", "B"]
        voice_bands = [
            VoiceBand(y_start=ys, y_end=ye, label=lbl, barline_xs=bars)
            for (ys, ye, _cnt, bars, _is_txt), lbl in zip(candidates[:4], labels)
        ]
        lyric_bands = [(ys, ye) for ys, ye, _cnt, _bars, _is_txt in candidates[4:]]
        return voice_bands, lyric_bands

    return [], [(ys, ye) for ys, ye, _cnt, _bars, _is_txt in candidates]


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


def segment_page(gray_img: np.ndarray, page_index: int = 0) -> PageLayout:
    """Segment a preprocessed grayscale page into header crop and choral Not Angka systems."""
    layout = _segment_page_core(gray_img, page_index=page_index)
    if layout.systems:
        return layout

    # Fallback for pages with heavy grey watermarks or decorative note-frame borders that defeat Otsu
    cleaned = _suppress_watermark_and_decorative_border(gray_img, ink_cutoff=130)
    fallback = _segment_page_core(cleaned, page_index=page_index)
    return fallback if fallback.systems else layout


def _segment_page_core(gray_img: np.ndarray, page_index: int = 0) -> PageLayout:
    """Core horizontal-projection and barline-based page segmentation."""
    h, w = gray_img.shape[:2]
    _, raw_binary_inv = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary_inv, stripped_mask, h_divider_ys = _strip_borders_and_graphics(raw_binary_inv)

    # Whiten out stripped borders and large illustrations on a working grayscale copy for system crops
    clean_gray = gray_img.copy()
    clean_gray[stripped_mask > 0] = 255

    bands = _find_ink_bands(binary_inv, min_row_density=0.008, merge_gap=3)
    if not bands:
        return PageLayout(page_index=page_index, image=gray_img, header_crop=clean_gray, systems=[])

    # Identify which non-text bands contain barlines -> anchors of musical systems
    bar_counts = []
    for ys, ye in bands:
        if (ye - ys) < 22 or _is_text_like_band(binary_inv[ys:ye, :]):
            bar_counts.append(0)
        else:
            bar_counts.append(len(_detect_barlines_in_band(binary_inv[ys:ye, :])))

    music_band_indices = [idx for idx, cnt in enumerate(bar_counts) if cnt >= 3]
    if not music_band_indices:
        music_band_indices = [idx for idx, cnt in enumerate(bar_counts) if cnt >= 2]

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
        has_stacked_verses = any(
            (wide_text_bands[k + 1][0] - wide_text_bands[k][1]) <= max(28, int(h * 0.010))
            for k in range(len(wide_text_bands) - 1)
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
        if (
            not has_divider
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
        voice_bands, lyric_bands = _classify_system_bands(crop_bin, sub_bands)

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
