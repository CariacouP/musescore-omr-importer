"""100% offline OpenCV + RapidOCR (lightweight ONNX, ~15 MB) OMR engine with Tesseract fallback."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .dsl import normalize_ocr_text
from .preprocess import PageLayout, SystemCrop, VoiceBand
from .row_classifier import ocr_band_is_music, parse_voice_label_token
from .scan_cleanup import binarize_page_safe
from .score_repair import (
    MeasureHit,
    format_hits_to_measure_str,
    measure_beats,
    repair_measure_hits,
    repair_voice_octave_outliers,
)

_RAPIDOCR_INSTANCE: Any = None
_RAPIDOCR_CHECKED: bool = False


def _get_rapidocr() -> Any:
    """Return cached RapidOCR instance if installed (lightweight ONNX, ~15 MB), else None."""
    global _RAPIDOCR_INSTANCE, _RAPIDOCR_CHECKED
    if not _RAPIDOCR_CHECKED:
        _RAPIDOCR_CHECKED = True
        try:
            from rapidocr import RapidOCR  # type: ignore

            _RAPIDOCR_INSTANCE = RapidOCR()
        except Exception:
            _RAPIDOCR_INSTANCE = None
    return _RAPIDOCR_INSTANCE


def find_tesseract() -> Optional[str]:
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract", "/usr/bin/tesseract"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _detect_tesseract_langs(tesseract_bin: str) -> str:
    res = subprocess.run([tesseract_bin, "--list-langs"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    out = res.stdout.decode("utf-8", errors="ignore") + "\n" + res.stderr.decode("utf-8", errors="ignore")
    langs = {line.strip() for line in out.splitlines() if line.strip() and not line.startswith("List of")}
    if "ind" in langs and "eng" in langs:
        return "ind+eng"
    if "eng" in langs:
        return "eng"
    return next(iter(langs), "eng")


def _run_tesseract_image(
    tesseract_bin: str,
    img: np.ndarray,
    psm: int = 6,
    lang: str = "eng",
    whitelist: Optional[str] = None,
    tsv: bool = False,
) -> str:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_path = tf.name
    try:
        cv2.imwrite(tmp_path, img)
        cmd = [tesseract_bin, tmp_path, "stdout", "--psm", str(psm), "-l", lang]
        if whitelist:
            cmd.extend(["-c", f"tessedit_char_whitelist={whitelist}"])
        if tsv:
            cmd.append("tsv")
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if res.returncode != 0:
            return ""
        return res.stdout.decode("utf-8", errors="ignore")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _parse_header_from_text(raw_text: str) -> Dict[str, str]:
    meta = {
        "title": "Not Angka Score",
        "subtitle": "",
        "composer": "",
        "lyricist": "",
        "key": "1 = C",
        "mode": "major",
        "time_sig": "",
        "tempo": "",
    }
    text = normalize_ocr_text(raw_text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    # Key signature: "1 = G", "Do = Es", "Dó = F", "6 = E"
    m_key = re.search(
        r"\b((?:1|6|D[oóò]|L[aáà])\s*=\s*[A-Ga-g](?:es|is|b|#)?(?:\s*(?:minor|mineur|mayor|major))?)",
        text,
        flags=re.IGNORECASE,
    )
    if m_key:
        meta["key"] = re.sub(r"\s+", " ", m_key.group(1)).strip()
        if any(w in meta["key"].lower() for w in ("minor", "mineur")) or re.match(r"^(6|l[aáà])\s*=", meta["key"], re.I):
            meta["mode"] = "minor"

    # Time signature: 4/4, 3/4, 2/4, 6/8 (leave empty if not explicitly found so caller can infer)
    m_ts = re.search(r"\b([1-9][0-2]?\s*/\s*(?:2|4|8|16))\b", text)
    if m_ts:
        meta["time_sig"] = m_ts.group(1).replace(" ", "")

    # Tempo: "= 80" or "BPM 80"
    m_tempo = re.search(r"(?:=|BPM|MM)\s*(\d{2,3})\b", text, flags=re.IGNORECASE)
    if m_tempo:
        bpm = int(m_tempo.group(1))
        if 30 <= bpm <= 240:
            meta["tempo"] = str(bpm)

    # Extract explicit composer / lyricist lines (Música, Composer, Lagu, Texto, Syair, Paroles)
    title_cands: List[str] = []
    for ln in lines:
        if re.search(r"^(?:1|6|D[oóò]|L[aáà])\s*=", ln, re.IGNORECASE):
            continue
        if re.match(r"^\d+/\d+$", ln):
            continue
        if re.match(r"^(?:m[uú]sica|music|musique|composer|lagu|arr\.?)\s*[:：]", ln, re.IGNORECASE):
            meta["composer"] = ln
            continue
        if re.match(r"^(?:texto|text|texte|paroles|syair|lyric(?:ist|s)?)\s*[:：]", ln, re.IGNORECASE):
            meta["lyricist"] = ln
            continue
        if len(ln) >= 3:
            title_cands.append(ln)

    if title_cands:
        meta["title"] = title_cands[0]
        if len(title_cands) >= 2 and not re.search(r"\d/\d", title_cands[1]):
            if meta["composer"]:
                meta["subtitle"] = title_cands[1]
            else:
                meta["composer"] = title_cands[1]

    return meta


@dataclass
class _GlyphHit:
    x_center: int
    x_left: int
    x_right: int
    y_top: int
    y_bot: int
    kind: str  # "note" | "rest" | "dot"
    digit: int = 0
    alt: int = 0
    oct: int = 0


def _detect_beam_intervals(
    band_bin: np.ndarray,
    digit_top_y: int,
) -> List[Tuple[int, int, int]]:
    """Detect horizontal beam segments above digits -> [(x1, x2, y_mid), ...]."""
    bh, bw = band_bin.shape
    search_h = max(4, min(bh, digit_top_y + 4))
    top_zone = band_bin[0:search_h, :]
    # Close tiny 4px horizontal breaks in scanned/faint beams before opening
    bridged = cv2.morphologyEx(top_zone, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(14, int(bw * 0.012)), 1))
    horiz = cv2.morphologyEx(bridged, cv2.MORPH_OPEN, h_kernel)
    num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(horiz)
    beams: List[Tuple[int, int, int]] = []
    for idx in range(1, num_labels):
        x, y, cw, ch, _ = stats[idx]
        if 12 <= cw <= int(bw * 0.35) and ch <= max(6, int(bh * 0.16)):
            beams.append((int(x), int(x + cw), int(y + ch // 2)))
    beams.sort(key=lambda b: (b[0], b[2]))
    return beams


def _classify_slash_overlay(glyph_bin: np.ndarray, digit: int = 0) -> int:
    """Detect / (+1 sharp) or \\ (-1 flat) diagonal overlay inside a digit ROI."""
    h, w = glyph_bin.shape
    if h < 14 or w < 12:
        return 0
    # A true protruding accidental slash widens the digit bounding box (rejects narrow serif '1'/'7')
    min_ratio = 0.68 if digit == 1 else 0.60
    if w < int(h * min_ratio):
        return 0

    # Check continuous diagonal stroke spanning >= 80% of the ROI across opposite corners
    # Avoid false positives on digits with natural diagonals (2, 4, 7)
    def _diag_coverage(pos: bool) -> float:
        steps = max(h, w)
        hits = 0
        for t in range(steps):
            frac = t / float(max(1, steps - 1))
            yy = int(round((1.0 - frac) * (h - 1))) if pos else int(round(frac * (h - 1)))
            xx = int(round(frac * (w - 1)))
            y0, y1 = max(0, yy - 1), min(h, yy + 2)
            x0, x1 = max(0, xx - 1), min(w, xx + 2)
            if np.any(glyph_bin[y0:y1, x0:x1] > 0):
                hits += 1
        return hits / float(steps)

    # Corner ink checks: a true slash protrudes into opposite outer corners
    q = max(2, min(h, w) // 4)
    tr = np.any(glyph_bin[0:q, w - q : w] > 0)
    bl = np.any(glyph_bin[h - q : h, 0:q] > 0)
    tl = np.any(glyph_bin[0:q, 0:q] > 0)
    br = np.any(glyph_bin[h - q : h, w - q : w] > 0)

    pos_cov = _diag_coverage(pos=True) if (tr and bl) else 0.0
    neg_cov = _diag_coverage(pos=False) if (tl and br) else 0.0

    # Sharp '/' is musically valid on 1, 2, 4, 5, 6; '2' and '4' naturally have '/' strokes so require >= 0.94
    if digit in (1, 2, 4, 5, 6):
        pos_thresh = 0.95 if digit in (1, 2, 4) else 0.88
        if pos_cov >= pos_thresh and pos_cov > neg_cov + 0.14:
            return 1
    # Flat '\' is musically valid on 2, 3, 5, 6, 7
    if digit in (2, 3, 5, 6, 7):
        neg_thresh = 0.93 if digit == 2 else 0.88
        if neg_cov >= neg_thresh and neg_cov > pos_cov + 0.14:
            return -1
    return 0


def _detect_raw_slash_direction(glyph_bin: np.ndarray) -> int:
    """Detect whether an unrecognized wide glyph has a protruding '/' (+1) or '\\' (-1) diagonal slash."""
    h, w = glyph_bin.shape[:2]
    if h < 14 or w < 14:
        return 0
    q = max(2, min(h, w) // 4)
    tr = np.any(glyph_bin[0:q, w - q : w] > 0)
    bl = np.any(glyph_bin[h - q : h, 0:q] > 0)
    tl = np.any(glyph_bin[0:q, 0:q] > 0)
    br = np.any(glyph_bin[h - q : h, w - q : w] > 0)

    def _cov(pos: bool) -> float:
        steps = max(h, w)
        hits = 0
        for t in range(steps):
            frac = t / float(max(1, steps - 1))
            yy = int(round((1.0 - frac) * (h - 1))) if pos else int(round(frac * (h - 1)))
            xx = int(round(frac * (w - 1)))
            if np.any(glyph_bin[max(0, yy - 1) : min(h, yy + 2), max(0, xx - 1) : min(w, xx + 2)] > 0):
                hits += 1
        return hits / float(steps)

    pos_cov = _cov(True) if (tr and bl) else 0.0
    neg_cov = _cov(False) if (tl and br) else 0.0
    if pos_cov >= 0.80 and pos_cov > neg_cov + 0.10:
        return 1
    if neg_cov >= 0.80 and neg_cov > pos_cov + 0.10:
        return -1
    return 0


def _erase_diagonal_slash(crop_gray: np.ndarray, crop_bin: np.ndarray, direction: int) -> np.ndarray:
    """Erase corner-to-corner '/' (+1) or '\\' (-1) slash while preserving vertical/horizontal digit strokes."""
    h, w = crop_bin.shape[:2]
    ys, xs = np.nonzero(crop_bin)
    if xs.size == 0:
        return crop_gray
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    line_mask = np.zeros_like(crop_bin)
    if direction > 0:
        cv2.line(line_mask, (x0, y1), (x1, y0), 255, thickness=4)
    else:
        cv2.line(line_mask, (x0, y0), (x1, y1), 255, thickness=4)
    v_keep = cv2.morphologyEx(crop_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(5, (y1 - y0) // 4))))
    h_keep = cv2.morphologyEx(crop_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, (x1 - x0) // 4), 1)))
    keep = cv2.bitwise_or(v_keep, h_keep)
    erase = cv2.subtract(line_mask, keep)
    out = crop_gray.copy()
    out[erase > 0] = 255
    rem_y, rem_x = np.nonzero(out < 180)
    if rem_x.size > 10:
        out = out[max(0, int(rem_y.min()) - 2) : min(h, int(rem_y.max()) + 3), max(0, int(rem_x.min()) - 2) : min(w, int(rem_x.max()) + 3)]
    return out


def _ocr_digits_batch(
    tesseract_bin: Optional[str],
    glyph_crops: List[np.ndarray],
    rapid_ocr: Any = None,
) -> List[Optional[int]]:
    """Recognize Not Angka digit crops via lightweight RapidOCR (primary) or Tesseract TSV (fallback)."""
    if not glyph_crops:
        return []

    # 1. RapidOCR recognition-only mode (tiny ONNX model, ~2ms/digit, very high accuracy)
    if rapid_ocr is not None:
        _char_map = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "!": "1", "S": "5", "s": "5", "Z": "2", "z": "2", "G": "6", "b": "6", "?": "7"})

        def _rec_one(c_img: np.ndarray) -> Optional[int]:
            h, w = c_img.shape[:2]
            scale = max(2.0, 40.0 / float(max(1, h)))
            resized = cv2.resize(
                c_img,
                (max(8, int(round(w * scale))), max(8, int(round(h * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
            padded = cv2.copyMakeBorder(resized, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=255)
            res = rapid_ocr(padded, use_det=False, use_cls=False, use_rec=True)
            txt = str(res.txts[0]).strip() if (res is not None and getattr(res, "txts", None)) else ""
            txt = txt.translate(_char_map)
            m = re.search(r"[0-7]", txt)
            return int(m.group(0)) if m else None

        results: List[Optional[int]] = []
        for crop in glyph_crops:
            val = _rec_one(crop)
            if val is None and crop.size > 0:
                # Retry once on contrast-boosted Otsu crop for faint dot-matrix/scanned digits
                _, bin_c = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                val = _rec_one(bin_c)
            results.append(val)
        return results

    if not tesseract_bin:
        return [None] * len(glyph_crops)

    target_h = 48
    row_h = 80
    pad_x = 40
    scaled_list: List[np.ndarray] = []
    for crop in glyph_crops:
        h, w = crop.shape[:2]
        scale = float(target_h) / float(max(1, h))
        nw = max(4, int(round(w * scale)))
        scaled_list.append(cv2.resize(crop, (nw, target_h), interpolation=cv2.INTER_CUBIC))

    max_w = max(im.shape[1] for im in scaled_list) + 2 * pad_x
    canvas = np.full((len(scaled_list) * row_h + 20, max_w), 255, dtype=np.uint8)
    y_slots: List[Tuple[int, int]] = []
    cur_y = 10
    for im in scaled_list:
        ch, cw = im.shape
        canvas[cur_y + 16:cur_y + 16 + ch, pad_x:pad_x + cw] = im
        y_slots.append((cur_y, cur_y + row_h))
        cur_y += row_h

    tsv_out = _run_tesseract_image(
        tesseract_bin, canvas, psm=6, lang="eng", whitelist="01234567", tsv=True
    )
    results = [None] * len(glyph_crops)
    if not tsv_out:
        return results

    for row in tsv_out.splitlines()[1:]:
        cols = row.split("\t")
        if len(cols) < 12:
            continue
        txt = cols[11].strip()
        if not txt:
            continue
        m = re.search(r"[0-7]", txt)
        if not m:
            continue
        try:
            top = int(cols[7])
            height = int(cols[9])
        except ValueError:
            continue
        cy = top + (height // 2)
        for idx, (sy0, sy1) in enumerate(y_slots):
            if sy0 <= cy < sy1 and results[idx] is None:
                results[idx] = int(m.group(0))
                break
    return results


def _extract_voice_row_measures(
    crop_gray: np.ndarray,
    crop_bin: np.ndarray,
    vb: VoiceBand,
    tesseract_bin: Optional[str],
    rapid_ocr: Any = None,
    y_min_bound: int = 0,
    y_max_bound: Optional[int] = None,
) -> Tuple[List[List[MeasureHit]], List[Tuple[int, int]], List[Tuple[int, int]], np.ndarray, int]:
    """Extract measures for a single voice band using barlines, beam lines, dots, and OCR."""
    max_h = crop_gray.shape[0] if y_max_bound is None else min(crop_gray.shape[0], y_max_bound)
    ys = max(y_min_bound, vb.y_start - 18)
    ye = min(max_h, vb.y_end + 12)
    if ye <= ys + 6:
        ys = max(0, vb.y_start - 4)
        ye = min(crop_gray.shape[0], vb.y_end + 4)
    band_gray = crop_gray[ys:ye, :]
    band_bin = crop_bin[ys:ye, :]
    bh, bw = band_bin.shape

    bars = sorted(vb.barline_xs)
    if len(bars) < 2:
        bars = [0, bw - 1]

    # Connected components inside band
    num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(band_bin)
    # Estimate median digit height from components that are not barlines or tiny dots
    cand_heights = [
        int(stats[i][3])
        for i in range(1, num_labels)
        if stats[i][3] >= max(10, int(bh * 0.25)) and stats[i][2] <= max(40, int(bh * 1.1))
        and not (stats[i][2] <= 5 and stats[i][3] >= int(bh * 0.55))
    ]
    med_digit_h = float(np.median(cand_heights)) if cand_heights else max(14.0, bh * 0.45)

    # Identify baseline center Y of digits
    digit_cy_list = [
        float(centroids[i][1])
        for i in range(1, num_labels)
        if abs(stats[i][3] - med_digit_h) <= med_digit_h * 0.45 and stats[i][2] <= med_digit_h * 1.2
    ]
    mid_y = float(np.median(digit_cy_list)) if digit_cy_list else (bh / 2.0)

    digit_top_est = max(0, int(mid_y - med_digit_h * 0.55))
    # Search slightly higher above vb.y_start for thin beams without crossing into the voice band above
    beam_ys = max(y_min_bound, vb.y_start - 26)
    beam_band_bin = crop_bin[beam_ys:ye, :]
    beam_digit_top = digit_top_est + (ys - beam_ys)
    beams = _detect_beam_intervals(beam_band_bin, beam_digit_top)

    hits: List[_GlyphHit] = []
    small_dots: List[Tuple[int, int, int, int]] = []  # (cx, cy, w, h)
    # Candidate digit boxes to recognize in one batched Tesseract call
    digit_cands: List[Tuple[int, int, int, int, int, int, int, int, int]] = []

    for i in range(1, num_labels):
        x, y, cw, ch, area = [int(v) for v in stats[i]]
        cx = int(round(centroids[i][0]))
        cy = int(round(centroids[i][1]))

        # Skip known consensus barlines (both slightly-tilted '|' and typewriter '/' strokes)
        if any(abs(cx - bx) <= 18 for bx in bars) and ch >= int(med_digit_h * 0.80):
            if cw <= max(14, int(med_digit_h * 0.42)):
                continue
            if cw <= int(med_digit_h * 0.90) and _detect_raw_slash_direction(band_bin[y : y + ch, x : x + cw]) == 1:
                continue
        if x < (bars[0] - 4):
            continue
        # Skip horizontal beams
        if cw >= int(med_digit_h * 1.3) and ch <= max(6, int(med_digit_h * 0.35)):
            continue

        # Tiny dot (either octave dot above/below digit OR prolongation dot on baseline)
        # Reject clipped edge fragments (fermatas/slurs), beam specks, and non-compact slivers
        if cw <= max(10, int(med_digit_h * 0.40)) and ch <= max(10, int(med_digit_h * 0.40)) and area >= 6:
            aspect = cw / float(max(1, ch))
            fill_ratio = area / float(max(1, cw * ch))
            beam_cy = cy + (ys - beam_ys)
            on_beam = any((bx1 - 2) <= cx <= (bx2 + 2) and abs(beam_cy - by) <= 4 for bx1, bx2, by in beams)
            if not on_beam and y > 1 and (y + ch) < (bh - 1) and 0.5 <= aspect <= 1.85 and fill_ratio >= 0.42:
                small_dots.append((cx, cy, cw, ch))
            continue

        # Candidate digit 0..7 (collect left-to-right for batched OCR)
        if ch >= int(med_digit_h * 0.55) and ch <= int(med_digit_h * 1.55) and cw <= int(med_digit_h * 1.35):
            pad = 2
            y0 = max(0, y - pad)
            y1 = min(bh, y + ch + pad)
            x0 = max(0, x - pad)
            x1 = min(bw, x + cw + pad)
            digit_cands.append((cx, x, y, cw, ch, x0, y0, x1, y1))

    digit_cands.sort(key=lambda item: item[0])
    crops = [band_gray[y0:y1, x0:x1] for (_cx, _x, _y, _cw, _ch, x0, y0, x1, y1) in digit_cands]
    recognized = _ocr_digits_batch(tesseract_bin, crops, rapid_ocr=rapid_ocr)

    # Recover slashed accidental digits ('1/', '4/', '5/', '7\', '6\') that OCR misreads as 'X'/'A'
    slash_retry_indices: List[int] = []
    slash_retry_dirs: List[int] = []
    slash_retry_crops: List[np.ndarray] = []
    for idx_c, ((_cx, _x, _y, cw, ch, x0, y0, x1, y1), d_val) in enumerate(zip(digit_cands, recognized)):
        if d_val is not None:
            continue
        if cw >= int(ch * 0.85):
            s_dir = _detect_raw_slash_direction(band_bin[y0:y1, x0:x1])
            if s_dir != 0:
                slash_retry_indices.append(idx_c)
                slash_retry_dirs.append(s_dir)
                slash_retry_crops.append(_erase_diagonal_slash(band_gray[y0:y1, x0:x1], band_bin[y0:y1, x0:x1], s_dir))

    recovered_alts: Dict[int, int] = {}
    if slash_retry_crops:
        retry_vals = _ocr_digits_batch(tesseract_bin, slash_retry_crops, rapid_ocr=rapid_ocr)
        for idx_c, s_dir, r_val in zip(slash_retry_indices, slash_retry_dirs, retry_vals):
            if r_val is not None and r_val != 0:
                recognized[idx_c] = r_val
                recovered_alts[idx_c] = s_dir

    for idx_c, ((cx, x, y, cw, ch, x0, y0, x1, y1), d_val) in enumerate(zip(digit_cands, recognized)):
        if d_val is None:
            continue
        if d_val == 0:
            hits.append(_GlyphHit(cx, x, x + cw, y, y + ch, kind="rest"))
        else:
            alt = recovered_alts.get(idx_c)
            if alt is None:
                alt = _classify_slash_overlay(band_bin[y0:y1, x0:x1], digit=d_val)
            hits.append(_GlyphHit(cx, x, x + cw, y, y + ch, kind="note", digit=d_val, alt=alt))

    # Filter out vertically stacked repeat-barline colons (':') sitting within 32px of a barline
    repeat_dot_indices: set[int] = set()
    for idx_a, (ax, ay, _aw, _ah) in enumerate(small_dots):
        if not any(abs(ax - bx) <= 32 for bx in bars):
            continue
        for idx_b in range(idx_a + 1, len(small_dots)):
            bx_d, by_d, _bw, _bh = small_dots[idx_b]
            if abs(ax - bx_d) <= 4 and 4 <= abs(ay - by_d) <= max(20, int(med_digit_h * 0.75)):
                repeat_dot_indices.add(idx_a)
                repeat_dot_indices.add(idx_b)

    # Classify small_dots as octave dots attached to nearest note OR standalone prolongation dots
    max_oct_gap = max(10, min(18, int(med_digit_h * 0.50)))
    for idx_d, (dcx, dcy, _dw, _dh) in enumerate(small_dots):
        if idx_d in repeat_dot_indices:
            continue
        attached = False
        for h_item in hits:
            if h_item.kind == "note" and (h_item.x_left - 5) <= dcx <= (h_item.x_right + 5):
                if 1 < (h_item.y_top - dcy) <= max_oct_gap:
                    h_item.oct = min(2, h_item.oct + 1)
                    attached = True
                    break
                elif 1 < (dcy - h_item.y_bot) <= max_oct_gap:
                    h_item.oct = max(-2, h_item.oct - 1)
                    attached = True
                    break
        if not attached and -med_digit_h * 0.45 <= (dcy - mid_y) <= med_digit_h * 0.62:
            hits.append(_GlyphHit(dcx, dcx - 2, dcx + 2, dcy - 2, dcy + 2, kind="dot"))

    hits.sort(key=lambda item: item.x_center)

    # Group hits into measures defined by barline X pairs
    measure_hits_list: List[List[MeasureHit]] = []
    measure_intervals: List[Tuple[int, int]] = []
    max_span = max((bars[i + 1] - bars[i] for i in range(len(bars) - 1)), default=0)
    min_meas_w = max(140, int(med_digit_h * 0.8)) if max_span >= 450 else max(12, int(med_digit_h * 0.8))
    for b_idx in range(len(bars) - 1):
        bx0, bx1 = bars[b_idx], bars[b_idx + 1]
        if (bx1 - bx0) < min_meas_w:
            continue
        measure_intervals.append((bx0, bx1))
        m_hits = [ht for ht in hits if bx0 < ht.x_center < bx1]
        mh_row: List[MeasureHit] = []
        for ht in m_hits:
            beam_count = sum(1 for (x1, x2, _by) in beams if (x1 - 3) <= ht.x_center <= (x2 + 3))
            mh_row.append(
                MeasureHit(
                    x_center=ht.x_center,
                    x_left=ht.x_left,
                    x_right=ht.x_right,
                    kind=ht.kind,
                    digit=ht.digit,
                    alt=ht.alt,
                    oct=ht.oct,
                    beam_level=min(2, beam_count),
                )
            )
        measure_hits_list.append(mh_row)

    return measure_hits_list, measure_intervals, [(x1, x2) for x1, x2, _by in beams], band_gray, digit_top_est


def _clean_lyric_token(tok: str) -> str:
    """Fix common OCR digit-for-letter confusions inside lyric words (e.g. 'b1s' -> 'bis', 'V1' -> 'vi')."""
    s = tok.strip()
    # Strip non-Latin/CJK hallucinations emitted by multilingual OCR on dashed extender lines
    s = re.sub(r"[^\x20-\x7EÀ-ÿ–—−'\".,;:!?()\[\]0-9&+/_-]", "", s).strip()
    if not s or re.fullmatch(r"[-._~]+", s):
        return ""
    if re.search(r"[A-Za-zÀ-ÿ]", s) and not re.match(r"^\d+[-.)]", s):
        s = re.sub(r"(?<=[A-Za-zÀ-ÿ])1(?=[A-Za-zÀ-ÿ])", "i", s)
        s = re.sub(r"(?<=[A-Za-zÀ-ÿ])0(?=[A-Za-zÀ-ÿ])", "o", s)
        if re.fullmatch(r"[A-Za-zÀ-ÿ]1", s):
            s = s[0].lower() + "i"
    return s


def _syllabify_romance_word(word: str) -> List[str]:
    """Lightweight vowel-nucleus syllabifier for Latin/Portuguese/Indonesian choral words."""
    m = re.match(r"^([^A-Za-zÀ-ÿ]*)([A-Za-zÀ-ÿ]+)([^A-Za-zÀ-ÿ]*)$", word)
    if not m:
        return [word]
    lead, core, trail = m.groups()
    if len(core) < 4:
        return [word]
    vowels = "aeiouyàáâãäéêëíîïóôõöúûüAEIOUYÀÁÂÃÄÉÊËÍÎÏÓÔÕÖÚÛÜ"
    # Find vowel nuclei (treating common diphthongs like ai/ei/oi/au/eu/ou/ia/ie/io/ua/ue/ui as single nucleus)
    diphthongs = {"ai", "ei", "oi", "au", "eu", "ou", "ui", "ae", "oe"}
    nuclei: List[Tuple[int, int]] = []
    i = 0
    n = len(core)
    while i < n:
        if core[i] in vowels:
            start = i
            if i + 1 < n and core[i + 1] in vowels and core[i : i + 2].lower() in diphthongs:
                i += 2
            else:
                i += 1
            nuclei.append((start, i))
        else:
            i += 1
    if len(nuclei) <= 1:
        return [word]

    cuts: List[int] = []
    inseparable = {"br", "cr", "dr", "fr", "gr", "pr", "tr", "bl", "cl", "fl", "gl", "pl", "ch", "lh", "nh", "qu", "gu"}
    for idx in range(len(nuclei) - 1):
        c_start = nuclei[idx][1]
        c_end = nuclei[idx + 1][0]
        c_len = c_end - c_start
        if c_len == 0:
            cuts.append(c_start)
        elif c_len == 1:
            cuts.append(c_start)
        elif c_len == 2:
            pair = core[c_start:c_end].lower()
            cuts.append(c_start if pair in inseparable else c_start + 1)
        else:
            pair = core[c_end - 2 : c_end].lower()
            cuts.append(c_end - 2 if pair in inseparable else c_start + 1)

    parts: List[str] = []
    prev = 0
    for cut in cuts:
        parts.append(core[prev:cut])
        prev = cut
    parts.append(core[prev:])
    parts[0] = lead + parts[0]
    parts[-1] = parts[-1] + trail
    return parts


def _align_measure_lyrics_to_notes(
    meas_words: List[Tuple[float, float, str]],
    note_xs: List[int],
) -> str:
    """Align OCR lyric tokens in one measure to note X-coordinates, expanding unhyphenated words and melismas."""
    # Expand each OCR token into (cx, text) units while normalizing dashes & OCR quirks
    raw_units: List[Tuple[float, float, str, bool]] = []  # (x_left, x_right, text, was_hyphenated)
    for xl, xr, txt in meas_words:
        cleaned = _clean_lyric_token(txt)
        cleaned = cleaned.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
        if not cleaned or cleaned in ("-", "--"):
            continue
        raw_units.append((xl, xr, cleaned, "-" in cleaned))

    if not raw_units:
        return ""

    # Merge leading verse-number prefix ("1", "2", "1.", "2.", "1&2") into the following syllable
    # using a non-breaking space so it does not steal Note 1 and shift all lyrics in the measure.
    if len(raw_units) >= 2 and re.fullmatch(r"[1-9](?:&[1-9])?[.)-]?", raw_units[0][2]):
        xl0, _xr0, v_pref, _h0 = raw_units[0]
        xl1, xr1, next_txt, h1 = raw_units[1]
        v_clean = v_pref.rstrip("-")
        raw_units[1] = (xl0, xr1, f"{v_clean}\u00a0{next_txt}", h1)
        raw_units = raw_units[1:]

    # Split hyphenated words into syllable units distributed across their bounding box
    syl_units: List[Tuple[float, str]] = []  # (cx, formatted_text)
    pending_words: List[Tuple[float, float, str, List[str]]] = []
    for xl, xr, txt, is_hyph in raw_units:
        if is_hyph and txt != "-":
            parts = [p for p in txt.split("-") if p]
            if len(parts) >= 2:
                total_c = max(1, sum(len(p) for p in parts))
                span = max(1.0, xr - xl)
                acc = 0
                for idx, p in enumerate(parts):
                    cx = xl + ((acc + len(p) / 2.0) / float(total_c)) * span
                    acc += len(p)
                    syl_units.append((cx, p + ("-" if idx < len(parts) - 1 else "")))
                continue
            elif len(parts) == 1:
                syl_units.append(((xl + xr) / 2.0, parts[0]))
                continue
        # Candidate for fallback syllabification if measure has more notes than syllables
        pending_words.append((xl, xr, txt, _syllabify_romance_word(txt)))
        syl_units.append(((xl + xr) / 2.0, txt))

    n_notes = len(note_xs)
    # Fallback syllabification: when unhyphenated words appear over more notes (e.g. "Dona nobis" over 4 notes)
    if n_notes > len(syl_units) and any(len(pw[3]) > 1 for pw in pending_words):
        expanded: List[Tuple[float, str]] = []
        spare = n_notes - len(syl_units)
        pw_map = {((xl + xr) / 2.0, txt): (xl, xr, parts) for xl, xr, txt, parts in pending_words}
        for cx, txt in syl_units:
            info = pw_map.get((cx, txt))
            if info is not None and len(info[2]) > 1 and (len(info[2]) - 1) <= spare:
                xl, xr, parts = info
                total_c = max(1, sum(len(p) for p in parts))
                span = max(1.0, xr - xl)
                acc = 0
                for idx, p in enumerate(parts):
                    scx = xl + ((acc + len(p) / 2.0) / float(total_c)) * span
                    acc += len(p)
                    expanded.append((scx, p + ("-" if idx < len(parts) - 1 else "")))
                spare -= (len(parts) - 1)
            else:
                expanded.append((cx, txt))
        syl_units = expanded

    k = len(syl_units)
    if k == 0:
        return ""

    # If fewer syllables than notes in a multi-note measure, align each syllable to its nearest monotonic note X
    # and insert '~' melisma skips on skipped notes before the last assigned syllable.
    if n_notes >= 2 and 0 < k < n_notes:
        inf = 1e12
        dp = [[inf] * n_notes for _ in range(k)]
        parent = [[-1] * n_notes for _ in range(k)]
        for j in range(n_notes):
            dp[0][j] = abs(syl_units[0][0] - float(note_xs[j]))
        for i in range(1, k):
            best_prev = inf
            best_pidx = -1
            for j in range(i, n_notes):
                if dp[i - 1][j - 1] < best_prev:
                    best_prev = dp[i - 1][j - 1]
                    best_pidx = j - 1
                dp[i][j] = best_prev + abs(syl_units[i][0] - float(note_xs[j]))
                parent[i][j] = best_pidx

        last_j = min(range(k - 1, n_notes), key=lambda j: dp[k - 1][j])
        assigned_js = [0] * k
        cur_j = last_j
        for i in range(k - 1, -1, -1):
            assigned_js[i] = cur_j
            cur_j = parent[i][cur_j]

        # Only insert '~' if there is an actual interior/leading gap
        if assigned_js[-1] > k - 1:
            slot_map = {assigned_js[i]: syl_units[i][1] for i in range(k)}
            out_tokens: List[str] = []
            for j in range(assigned_js[-1] + 1):
                if j in slot_map:
                    out_tokens.append(slot_map[j])
                else:
                    out_tokens.append("~")
            return " ".join(out_tokens)

    # Re-join hyphenated pairs cleanly ("Do-", "na" -> "Do-na")
    out_str = " ".join(t for _cx, t in syl_units)
    out_str = re.sub(r"-\s+", "-", out_str)
    return out_str


def _extract_lyric_row_measures(
    crop_gray: np.ndarray,
    lyric_band: Tuple[int, int],
    ref_bars: List[int],
    tesseract_bin: Optional[str],
    lang: str,
    rapid_ocr: Any = None,
    ref_note_xs: Optional[List[List[int]]] = None,
) -> List[str]:
    """Extract a lyric line with RapidOCR (primary) or Tesseract TSV (fallback) aligned to barlines and notes."""
    ys, ye = lyric_band
    if (ye - ys) < 12:
        return []
    pad = 6
    y0 = max(0, ys - pad)
    y1 = min(crop_gray.shape[0], ye + pad)
    row_img = crop_gray[y0:y1, :]
    rh, rw = row_img.shape[:2]
    if rh < 8 or rw < 16:
        return []
    scale = 2.0 if rw <= 1800 else 1.0
    if scale != 1.0:
        upscaled = cv2.resize(row_img, (int(round(rw * scale)), int(round(rh * scale))), interpolation=cv2.INTER_CUBIC)
    else:
        upscaled = row_img
    # Ensure minimum height for RapidOCR detector resize_image_within_bounds
    if upscaled.shape[0] < 48:
        vpad = (48 - upscaled.shape[0]) // 2 + 4
        upscaled = cv2.copyMakeBorder(upscaled, vpad, vpad, 0, 0, cv2.BORDER_CONSTANT, value=255)

    words: List[Tuple[float, float, str]] = []  # (x_left, x_right, token)
    det_spans: List[Tuple[float, float]] = []
    if rapid_ocr is not None:
        try:
            res = rapid_ocr(upscaled, use_det=True, use_cls=False, use_rec=True)
        except Exception:
            res = None
        boxes = getattr(res, "boxes", None)
        txts = getattr(res, "txts", None)
        if boxes is not None and txts is not None:
            for box, txt in zip(boxes, txts):
                s_txt = str(txt).strip()
                if not s_txt:
                    continue
                xs = [float(pt[0]) for pt in box]
                x_left = min(xs) / scale
                x_right = max(xs) / scale
                det_spans.append((x_left, x_right))
                sub_tokens = s_txt.split()
                if len(sub_tokens) <= 1:
                    words.append((x_left, x_right, s_txt))
                else:
                    # Proportionally distribute multi-word spans across the box width
                    total_chars = max(1, sum(len(t) for t in sub_tokens))
                    span_w = max(1.0, x_right - x_left)
                    acc = 0
                    for tok in sub_tokens:
                        t_l = x_left + (acc / float(total_chars)) * span_w
                        acc += len(tok)
                        t_r = x_left + (acc / float(total_chars)) * span_w
                        words.append((t_l, t_r, tok))

        # Recover isolated 1-2 character syllables (e.g. 'A', 'i', 'e', 'o') skipped by RapidOCR detector
        min_x_bound = ref_bars[0] if ref_bars else 0
        max_x_bound = ref_bars[-1] if len(ref_bars) >= 2 else rw
        _, row_bin = cv2.threshold(row_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        nl, _lbl, stats, _cents = cv2.connectedComponentsWithStats(row_bin)
        missed_boxes: List[Tuple[int, int, int, int]] = []
        for idx in range(1, nl):
            bx, by, bw, bh, area = [int(v) for v in stats[idx]]
            if area < 12 or bh < max(10, int(rh * 0.25)) or bh > int(rh * 0.92) or bw > 42:
                continue
            # Skip horizontal dashes/hyphens
            if bw > bh * 1.8 and bh <= 8:
                continue
            cx = bx + bw / 2.0
            if cx < min_x_bound or cx > max_x_bound:
                continue
            if any((sl - 5.0) <= cx <= (sr + 5.0) for sl, sr in det_spans):
                continue
            missed_boxes.append((bx, by, bx + bw, by + bh))

        # Merge horizontally close missed glyphs (e.g. 'i' + dot, or 2-letter syllable)
        missed_boxes.sort(key=lambda b: b[0])
        merged_missed: List[List[int]] = []
        for x0m, y0m, x1m, y1m in missed_boxes:
            if merged_missed and (x0m - merged_missed[-1][2]) <= 10:
                merged_missed[-1][1] = min(merged_missed[-1][1], y0m)
                merged_missed[-1][2] = max(merged_missed[-1][2], x1m)
                merged_missed[-1][3] = max(merged_missed[-1][3], y1m)
            else:
                merged_missed.append([x0m, y0m, x1m, y1m])

        for x0m, y0m, x1m, y1m in merged_missed[:25]:
            if (x1m - x0m) > 55:
                continue
            c_img = row_img[max(0, y0m - 4) : min(rh, y1m + 4), max(0, x0m - 4) : min(rw, x1m + 4)]
            ch, cw = c_img.shape[:2]
            if ch < 8 or cw < 3:
                continue
            sc = max(2.0, 40.0 / float(ch))
            res_im = cv2.resize(c_img, (max(8, int(round(cw * sc))), max(8, int(round(ch * sc)))), interpolation=cv2.INTER_CUBIC)
            pad_im = cv2.copyMakeBorder(res_im, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=255)
            try:
                r_single = rapid_ocr(pad_im, use_det=False, use_cls=False, use_rec=True)
            except Exception:
                r_single = None
            if r_single is not None and getattr(r_single, "txts", None):
                s_val = str(r_single.txts[0]).strip()
                # Normalize isolated '|' or '1' in a lyric band to 'i' only when lowercase height
                if s_val in ("|", "l") and (y1m - y0m) <= rh * 0.55:
                    s_val = "i"
                if re.match(r"^[A-Za-zÀ-ÿ]{1,4}[.,;:!?]?$", s_val):
                    words.append((float(x0m), float(x1m), s_val))

        words.sort(key=lambda item: (item[0] + item[1]) / 2.0)
    elif tesseract_bin:
        tsv_out = _run_tesseract_image(tesseract_bin, upscaled, psm=7, lang=lang, tsv=True)
        for row in tsv_out.splitlines()[1:]:
            cols = row.split("\t")
            if len(cols) < 12:
                continue
            txt = cols[11].strip()
            if not txt:
                continue
            try:
                left = int(cols[6]) / 2.0
                width = int(cols[8]) / 2.0
            except ValueError:
                continue
            words.append((left, left + width, txt))

    if not words:
        return []
    if len(ref_bars) < 2:
        return [" ".join(w for _xl, _xr, w in words)]

    chunks: List[str] = []
    meas_idx = 0
    max_span = max((ref_bars[i + 1] - ref_bars[i] for i in range(len(ref_bars) - 1)), default=0)
    min_meas_w = 140 if max_span >= 450 else 12
    for b_idx in range(len(ref_bars) - 1):
        bx0, bx1 = ref_bars[b_idx], ref_bars[b_idx + 1]
        if (bx1 - bx0) < min_meas_w:
            continue
        in_meas = [(xl, xr, w) for xl, xr, w in words if bx0 <= ((xl + xr) / 2.0) < bx1]
        n_xs = ref_note_xs[meas_idx] if (ref_note_xs and meas_idx < len(ref_note_xs)) else []
        chunks.append(_align_measure_lyrics_to_notes(in_meas, n_xs))
        meas_idx += 1
    return chunks


def _prepare_system_voices_and_bars(
    crop_gray: np.ndarray,
    crop_bin: np.ndarray,
    voice_bands: List[VoiceBand],
    rapid_ocr: Any = None,
) -> List[int]:
    """Infer voice labels (S/A/T/B) from left margin, prepend opening barline if missing, and harmonize bars."""
    if not voice_bands:
        return []
    h, w = crop_gray.shape[:2]
    ref_bars = sorted(max((vb.barline_xs for vb in voice_bands), key=len, default=[]))

    # 1. Read left-margin voice labels (e.g. "S/A :", "T :", "B :") via connected-component crop + rec-only OCR
    margin_limit = min(int(w * 0.115), ref_bars[0] - 8) if ref_bars else int(w * 0.115)
    detected_labels: List[Optional[str]] = [None] * len(voice_bands)
    max_label_x = 0

    if rapid_ocr is not None and margin_limit >= 24:
        for idx, vb in enumerate(voice_bands):
            y0 = max(0, vb.y_start - 6)
            y1 = min(h, vb.y_end + 6)
            sub_bin = crop_bin[y0:y1, 0:margin_limit]
            nl, _l, stats, _c = cv2.connectedComponentsWithStats(sub_bin)
            # Collect letter-sized components (not ':' dots) in the left margin
            glyphs = sorted(
                [
                    (int(stats[k][0]), int(stats[k][1]), int(stats[k][0] + stats[k][2]), int(stats[k][1] + stats[k][3]))
                    for k in range(1, nl)
                    if int(stats[k][3]) >= 12 and int(stats[k][2]) >= 4 and int(stats[k][2]) <= 50
                ],
                key=lambda b: b[0],
            )
            if not glyphs:
                continue
            # Keep only the first contiguous label cluster (e.g. "S/A" or "T" or "B", gap <= 18px)
            cluster = [glyphs[0]]
            for g in glyphs[1:]:
                if g[0] - cluster[-1][2] <= 18:
                    cluster.append(g)
                else:
                    break
            gx0 = max(0, min(g[0] for g in cluster) - 4)
            gy0 = max(0, min(g[1] for g in cluster) - 4)
            gx1 = min(margin_limit, max(g[2] for g in cluster) + 4)
            gy1 = min(y1 - y0, max(g[3] for g in cluster) + 4)
            label_crop = crop_gray[y0 + gy0 : y0 + gy1, gx0:gx1]
            lh, lw = label_crop.shape[:2]
            if lh < 8 or lw < 4:
                continue
            sc = max(2.0, 44.0 / float(lh))
            up = cv2.resize(label_crop, (max(8, int(round(lw * sc))), max(8, int(round(lh * sc)))), interpolation=cv2.INTER_CUBIC)
            pad_im = cv2.copyMakeBorder(up, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=255)
            try:
                res = rapid_ocr(pad_im, use_det=False, use_cls=False, use_rec=True)
            except Exception:
                res = None
            txts = getattr(res, "txts", None)
            if not txts:
                continue
            lbl = parse_voice_label_token(str(txts[0]))
            if lbl is not None:
                detected_labels[idx] = lbl
                if gx1 > max_label_x:
                    max_label_x = gx1

        # Check for trailing ':' right after the label (e.g. "S/A : 3 5", "T : 0 0"), stopping before the first note
        if max_label_x > 0:
            scan_x_end = min(w, max_label_x + 120)
            colon_x_end = min(int(w * 0.13), max_label_x + 70)
            # Find the leftmost full digit-sized component across all voices so sliced digits never mimic ':'
            global_note_limit = colon_x_end - max_label_x
            for vb in voice_bands:
                y0 = max(0, vb.y_start - 4)
                y1 = min(h, vb.y_end + 4)
                full_sub = crop_bin[y0:y1, max_label_x:scan_x_end]
                nl_f, _lf, st_f, _cf = cv2.connectedComponentsWithStats(full_sub)
                for k in range(1, nl_f):
                    if int(st_f[k][3]) >= 14 and int(st_f[k][2]) >= 5:
                        global_note_limit = min(global_note_limit, int(st_f[k][0]))

            colon_right = max_label_x
            for vb in voice_bands:
                y0 = max(0, vb.y_start - 4)
                y1 = min(h, vb.y_end + 4)
                sub = crop_bin[y0:y1, max_label_x : max_label_x + max(0, global_note_limit)]
                if sub.size == 0:
                    continue
                nl, _l, stats, _c = cv2.connectedComponentsWithStats(sub)
                dots = [
                    (int(stats[k][0]), int(stats[k][1]), int(stats[k][2]), int(stats[k][3]))
                    for k in range(1, nl)
                    if int(stats[k][2]) <= 10 and int(stats[k][3]) <= 10 and int(stats[k][4]) >= 4
                ]
                for i_a, (ax, ay, aw, _ah) in enumerate(dots):
                    for bx_d, by_d, _bw, _bh in dots[i_a + 1 :]:
                        if abs(ax - bx_d) <= 4 and 4 <= abs(ay - by_d) <= 22:
                            cand_r = max_label_x + ax + aw
                            if cand_r > colon_right:
                                colon_right = cand_r
            max_label_x = colon_right

        # Apply detected labels if at least 2 distinct valid labels were read in S < A < T < B order
        order = {"S": 0, "A": 1, "T": 2, "B": 3}
        found_pairs = [(i, lbl) for i, lbl in enumerate(detected_labels) if lbl is not None]
        if len(found_pairs) >= 2:
            vals = [order[lbl] for _i, lbl in found_pairs]
            if vals == sorted(vals) and len(set(vals)) == len(vals):
                # Fill any single undetected slot cleanly if possible
                used = {lbl for _i, lbl in found_pairs}
                for i, lbl in enumerate(detected_labels):
                    if lbl is not None:
                        voice_bands[i].label = lbl
                    elif voice_bands[i].label in used:
                        for cand in ("S", "A", "T", "B"):
                            if cand not in used:
                                voice_bands[i].label = cand
                                used.add(cand)
                                break

    # 2. Prepend synthetic opening barline when Measure 1 has no leading '|'
    x_open = (max_label_x + 8) if max_label_x > 0 else 0
    if ref_bars and (ref_bars[0] - x_open) >= max(120, int(w * 0.08)):
        has_pre_notes = False
        for vb in voice_bands:
            y0 = max(0, vb.y_start - 6)
            y1 = min(h, vb.y_end + 6)
            pre_strip = crop_bin[y0:y1, x_open + 6 : max(x_open + 7, ref_bars[0] - 6)]
            if pre_strip.size == 0:
                continue
            nl, _l, stats, _c = cv2.connectedComponentsWithStats(pre_strip)
            if any(12 <= int(stats[k][3]) <= 60 and 4 <= int(stats[k][2]) <= 45 for k in range(1, nl)):
                has_pre_notes = True
                break
        if has_pre_notes:
            ref_bars = [x_open] + ref_bars

    # 2b. Append synthetic closing barline when trailing measure has no closing '|'
    # Skip 24px past ref_bars[-1] so the second stroke of a double barline '||' is never mistaken for a note.
    # For multi-voice systems (>= 3 voices), require >= 2 voices with trailing notes (ignores single-line watermarks).
    if ref_bars and (w - ref_bars[-1]) >= max(100, int(w * 0.06)):
        post_voices = 0
        for vb in voice_bands:
            y0 = max(0, vb.y_start - 6)
            y1 = min(h, vb.y_end + 6)
            post_strip = crop_bin[y0:y1, min(w - 1, ref_bars[-1] + 24) : w]
            if post_strip.size == 0:
                continue
            nl, _l, stats, _c = cv2.connectedComponentsWithStats(post_strip)
            if any(
                12 <= int(stats[k][3]) <= 60
                and 4 <= int(stats[k][2]) <= 45
                and not (int(stats[k][2]) <= 7 and int(stats[k][3]) >= 35)
                for k in range(1, nl)
            ):
                post_voices += 1
        needed = 2 if len(voice_bands) >= 3 else 1
        if post_voices >= needed:
            ref_bars = ref_bars + [w - 1]

    # 3. Harmonize voice barlines so every voice in the system emits the same measure grid
    if ref_bars:
        for vb in voice_bands:
            vb_bars = sorted(vb.barline_xs)
            if not vb_bars or len(vb_bars) < len(ref_bars):
                vb.barline_xs = list(ref_bars)
            elif ref_bars[0] == x_open and vb_bars[0] > x_open + 80:
                vb.barline_xs = [x_open] + vb_bars

    return ref_bars


def _detect_mid_score_key_changes(
    page_img: np.ndarray,
    strip_y0: int,
    strip_y1: int,
    ref_bars: List[int],
    rapid_ocr: Any,
) -> List[Tuple[int, str]]:
    """Detect mid-score key changes (e.g. '1=G', 'Do = Bes') above a system; return [(meas_offset, '1 = G'), ...]."""
    if rapid_ocr is None or page_img is None or strip_y1 - strip_y0 < 24:
        return []
    ph, pw = page_img.shape[:2]
    y0 = max(0, min(ph, strip_y0))
    y1 = max(y0, min(ph, strip_y1))
    if y1 - y0 < 24:
        return []
    strip = page_img[y0:y1, :]
    if int(np.count_nonzero(strip < 160)) < 40:
        return []
    try:
        res = rapid_ocr(strip, use_det=True, use_cls=False, use_rec=True)
    except Exception:
        return []
    boxes = getattr(res, "boxes", None)
    txts = getattr(res, "txts", None)
    if boxes is None or txts is None:
        return []

    key_pat = re.compile(r"(?:^|[\s(\[])(?:1|Do|do)\s*=\s*([A-Ga-g](?:es|is|b|#)?)\b")
    found: List[Tuple[int, str]] = []
    # Valid measure intervals (matching _extract_voice_row_measures skip of narrow cue boxes)
    max_span = max((ref_bars[i + 1] - ref_bars[i] for i in range(len(ref_bars) - 1)), default=0)
    min_meas_w = 140 if max_span >= 450 else 12
    intervals: List[Tuple[int, int]] = []
    for i in range(len(ref_bars) - 1):
        if (ref_bars[i + 1] - ref_bars[i]) >= min_meas_w:
            intervals.append((ref_bars[i], ref_bars[i + 1]))

    for box, txt in zip(boxes, txts):
        s = str(txt).strip()
        m = key_pat.search(s)
        if not m:
            continue
        raw_tonic = m.group(1)
        tonic = raw_tonic[0].upper() + raw_tonic[1:].lower()
        xs = [float(pt[0]) for pt in box]
        cx = 0.5 * (min(xs) + max(xs))
        m_off = 0
        if intervals and cx > intervals[0][0] + 180:
            for idx, (bx0, bx1) in enumerate(intervals):
                if cx <= bx1 + 40:
                    m_off = idx
                    break
            else:
                m_off = len(intervals) - 1
        found.append((m_off, f"1 = {tonic}"))
    # Deduplicate by m_off, keeping the last detected key at each offset
    by_off: Dict[int, str] = {}
    for off, kv in found:
        by_off[off] = kv
    return sorted(by_off.items())


def scan_with_opencv(
    page_layouts: List[PageLayout],
    status_cb: Optional[Callable[[str], None]] = None,
) -> str:
    """Run deterministic offline OpenCV + RapidOCR (or Tesseract fallback) across segmented pages."""
    if not page_layouts:
        raise ValueError("No pages to analyze.")

    rapid_ocr = _get_rapidocr()
    tess_bin = find_tesseract()
    if rapid_ocr is None and not tess_bin:
        raise RuntimeError(
            "Neither RapidOCR (pip install rapidocr onnxruntime) nor Tesseract OCR was found."
        )
    lang = _detect_tesseract_langs(tess_bin) if tess_bin else "eng"
    ocr_label = "RapidOCR" if rapid_ocr is not None else "Tesseract"

    meta = {
        "title": "Not Angka Score",
        "subtitle": "",
        "composer": "",
        "lyricist": "",
        "key": "1 = C",
        "mode": "major",
        "time_sig": "",
        "tempo": "",
    }
    first_page = page_layouts[0]
    if first_page.header_crop is not None and first_page.header_crop.size > 0:
        if status_cb:
            status_cb(f"Reading score header with {ocr_label}...")
        if rapid_ocr is not None:
            res_hdr = rapid_ocr(first_page.header_crop, use_det=True, use_cls=False, use_rec=True)
            txts = getattr(res_hdr, "txts", None) or []
            hdr_txt = "\n".join(str(t) for t in txts)
        else:
            hdr_txt = _run_tesseract_image(tess_bin or "", first_page.header_crop, psm=6, lang=lang)
        meta = _parse_header_from_text(hdr_txt)

    out_lines: List[str] = [
        f"Title: {meta['title']}",
        f"Subtitle: {meta['subtitle']}" if meta.get("subtitle") else "Subtitle:",
        f"Composer: {meta['composer']}" if meta["composer"] else "Composer:",
        f"Lyricist: {meta['lyricist']}" if meta.get("lyricist") else "Lyricist:",
        f"Key: {meta['key']}",
        f"Mode: {meta['mode']}",
        f"Time: {meta['time_sig'] or '4/4'}",
    ]
    time_line_idx = 6
    if meta["tempo"]:
        out_lines.append(f"Tempo: {meta['tempo']}")
    out_lines.append("")

    total_systems = sum(len(p.systems) for p in page_layouts)
    sys_counter = 0
    inferred_beat_counts: List[float] = []
    system_blocks: List[Tuple[List[str], List[float]]] = []
    for page in page_layouts:
        prev_sys_y_end = page.header_crop.shape[0] if (page.page_index == 0 and page.header_crop is not None) else 0
        for crop in page.systems:
            sys_counter += 1
            if status_cb:
                status_cb(f"Analyzing system {sys_counter}/{max(1, total_systems)} with OpenCV + {ocr_label}...")
            crop_bin = binarize_page_safe(crop.image)

            # Drop stray single-band systems that OCR confirms are actually lyric/text lines
            if len(crop.voice_bands) == 1 and rapid_ocr is not None and len(crop.voice_bands[0].barline_xs) <= 3:
                vb0 = crop.voice_bands[0]
                if ocr_band_is_music(crop.image[vb0.y_start : vb0.y_end, :], rapid_ocr) is False:
                    prev_sys_y_end = crop.y_end
                    sys_counter -= 1
                    continue

            sys_lines: List[str] = [f"[System {sys_counter}]"]
            sys_beats: List[float] = []
            ref_bars = _prepare_system_voices_and_bars(crop.image, crop_bin, crop.voice_bands, rapid_ocr=rapid_ocr)
            if sys_counter > 1 and crop.voice_bands:
                key_strip_y1 = crop.y_start + crop.voice_bands[0].y_start
                key_changes = _detect_mid_score_key_changes(
                    page.image, prev_sys_y_end, key_strip_y1, ref_bars, rapid_ocr
                )
                for m_off, kv in key_changes:
                    if m_off == 0:
                        sys_lines.append(f"Key: {kv}")
                    else:
                        sys_lines.append(f"Key@{m_off}: {kv}")
            prev_sys_y_end = crop.y_end
            # Extract structured hits for all voices in this system, clamping each band's vertical bounds
            # to the midpoint between adjacent voices so lower octave dots never bleed into the voice below.
            raw_voice_data: List[Tuple[VoiceBand, List[List[MeasureHit]], List[Tuple[int, int]], List[Tuple[int, int]], np.ndarray, int]] = []
            for v_i, vb in enumerate(crop.voice_bands):
                y_lo = 0 if v_i == 0 else (crop.voice_bands[v_i - 1].y_end + vb.y_start) // 2
                y_hi = crop.image.shape[0] if v_i + 1 >= len(crop.voice_bands) else (vb.y_end + crop.voice_bands[v_i + 1].y_start) // 2
                m_hits_list, m_intervals, v_beams, b_gray, y_top_est = _extract_voice_row_measures(
                    crop.image, crop_bin, vb, tess_bin, rapid_ocr=rapid_ocr, y_min_bound=y_lo, y_max_bound=y_hi
                )
                raw_voice_data.append((vb, m_hits_list, m_intervals, v_beams, b_gray, y_top_est))

            # Determine target beats per measure for conservative repair (explicit header time_sig if present)
            header_target_beats: Optional[float] = None
            if meta.get("time_sig"):
                m_tb = re.match(r"^(\d+)/(\d+)$", meta["time_sig"].strip())
                if m_tb:
                    header_target_beats = float(int(m_tb.group(1)))
            if header_target_beats is None:
                cand_bs = [int(round(measure_beats(mh))) for _vb, mhl, *_ in raw_voice_data for mh in mhl if 2 <= round(measure_beats(mh)) <= 6]
                if len(cand_bs) >= 3:
                    dom = max(set(cand_bs), key=cand_bs.count)
                    if cand_bs.count(dom) / float(len(cand_bs)) >= 0.45:
                        header_target_beats = float(dom)

            note_xs_by_voice: Dict[str, List[List[int]]] = {}
            for v_idx, (vb, m_hits_list, m_intervals, _v_beams, b_gray, y_top_est) in enumerate(raw_voice_data):
                peer_beams = [
                    bs for j_idx, (*_, other_beams, _, _) in enumerate(raw_voice_data) if j_idx != v_idx for bs in other_beams
                ]
                repaired_measures: List[List[MeasureHit]] = []
                for m_idx, mh_row in enumerate(m_hits_list):
                    bx0, bx1 = m_intervals[m_idx] if m_idx < len(m_intervals) else (0, crop.image.shape[1])
                    # Do not force pickup measure (sys 1, m 0) to expand/shrink if clearly shorter
                    is_pickup_cand = sys_counter == 1 and m_idx == 0 and header_target_beats is not None and measure_beats(mh_row) < header_target_beats
                    tb = None if is_pickup_cand else header_target_beats
                    rep_row, _log = repair_measure_hits(
                        mh_row, bx0, bx1, tb, peer_beams=peer_beams, band_gray=b_gray, y_top_est=y_top_est
                    )
                    repaired_measures.append(rep_row)
                repair_voice_octave_outliers(repaired_measures)

                meas_strs = [format_hits_to_measure_str(mr) for mr in repaired_measures]
                meas_note_xs = [[ht.x_center for ht in mr if ht.kind == "note"] for mr in repaired_measures]
                note_xs_by_voice[vb.label] = meas_note_xs
                if meas_strs:
                    sys_lines.append(f"{vb.label}: | " + " | ".join(meas_strs) + " |")
                    for mr in repaired_measures:
                        beats = measure_beats(mr)
                        if beats >= 1.5:
                            inferred_beat_counts.append(beats)
                            sys_beats.append(beats)

            # Map valid lyric bands (text height 16..68px) to the nearest voice band above each lyric row.
            # Supports both single shared lyric rows and staggered multi-voice lyric rows (e.g. S/A vs T/B).
            valid_lbs = [(ys, ye) for (ys, ye) in crop.lyric_bands if 16 <= (ye - ys) <= 68]
            if valid_lbs and crop.voice_bands:
                owner_groups: List[Tuple[VoiceBand, List[Tuple[int, int]]]] = []
                owner_idx_by_label: Dict[str, int] = {}
                for lb in valid_lbs:
                    above = [vb for vb in crop.voice_bands if vb.y_end <= lb[0] + 6]
                    if not above:
                        continue
                    owner = max(above, key=lambda v: v.y_end)
                    if owner.label not in owner_idx_by_label:
                        owner_idx_by_label[owner.label] = len(owner_groups)
                        owner_groups.append((owner, [lb]))
                    else:
                        owner_groups[owner_idx_by_label[owner.label]][1].append(lb)

                vb_labels = {vb.label for vb in crop.voice_bands}
                for g_idx, (owner, lbs) in enumerate(owner_groups):
                    # First/only owner emits shared L: (Staff 1); lower owners emit voice-specific tags (e.g. LT:)
                    if len(owner_groups) == 1 or g_idx == 0:
                        base_tag = "L"
                    elif len(owner_groups) == 2 and owner.label in ("T", "B") and "T" in vb_labels:
                        base_tag = "LT"
                    else:
                        base_tag = f"L{owner.label}"

                    # Pick the reference voice note-X list matching the target staff/voice
                    if base_tag == "L":
                        ref_v_label = "S" if "S" in note_xs_by_voice else owner.label
                    elif base_tag == "LT":
                        ref_v_label = "T" if "T" in note_xs_by_voice else owner.label
                    else:
                        ref_v_label = owner.label
                    ref_nxs = note_xs_by_voice.get(ref_v_label)

                    verse_num = 1
                    for lb in lbs:
                        l_chunks = _extract_lyric_row_measures(
                            crop.image, lb, ref_bars, tess_bin, lang, rapid_ocr=rapid_ocr, ref_note_xs=ref_nxs
                        )
                        non_empty = [c.strip() for c in l_chunks if c.strip()]
                        # Skip volta endings ("I", "II") and musical dynamics/tempo/rest markings (mp, mf, rit., cresc., Music N Bar)
                        if not non_empty:
                            continue
                        flat_toks = [
                            t.strip(".,;:!?-")
                            for c in non_empty
                            for t in c.split()
                            if t.strip() and t.strip() != "~"
                        ]
                        _DYN_WORDS = {
                            "p", "pp", "ppp", "mp", "mf", "f", "ff", "fff", "fp", "sfz", "sf", "m", "mt",
                            "cresc", "decresc", "dim", "rit", "rall", "accel", "tempo", "poco", "al", "piu",
                            "più", "molto", "subito", "fine", "dc", "ds", "coda", "music", "bar", "bars",
                            "solo", "tutti", "unis", "unison", "div", "a",
                        }
                        if not flat_toks or all(
                            re.fullmatch(r"[IVX0-9]+", t)
                            or t.lower() in _DYN_WORDS
                            or (len(t) == 1 and not t.isalpha())
                            for t in flat_toks
                        ):
                            continue
                        tag = base_tag if verse_num == 1 else f"{base_tag}{verse_num}"
                        sys_lines.append(f"{tag}: | " + " | ".join(l_chunks) + " |")
                        verse_num += 1
            elif valid_lbs:
                l_chunks = _extract_lyric_row_measures(
                    crop.image, valid_lbs[-1], ref_bars, tess_bin, lang, rapid_ocr=rapid_ocr
                )
                if any(c.strip() for c in l_chunks):
                    sys_lines.append("L: | " + " | ".join(l_chunks) + " |")
            sys_lines.append("")
            system_blocks.append((sys_lines, sys_beats))

    # Determine initial time signature (prefer explicit header, else system 1 predominant beats)
    initial_ts = meta["time_sig"]
    if not initial_ts and system_blocks:
        first_beats = [int(round(b)) for b in system_blocks[0][1] if 2 <= round(b) <= 6]
        pool = first_beats or [int(round(b)) for b in inferred_beat_counts if 2 <= round(b) <= 6]
        if pool:
            best_b = max(set(pool), key=pool.count)
            if best_b in (2, 3, 4, 6):
                initial_ts = "6/8" if best_b == 6 else f"{best_b}/4"
    initial_ts = initial_ts or "4/4"
    out_lines[time_line_idx] = f"Time: {initial_ts}"

    # Emit systems, inserting inline Time: changes when a system clearly shifts meter (e.g. 3/4 -> 2/4)
    cur_ts = initial_ts
    for s_idx, (sys_lines, sys_beats) in enumerate(system_blocks):
        if s_idx > 0 and len(sys_beats) >= 4:
            rounded_s = [int(round(b)) for b in sys_beats if 2 <= round(b) <= 6]
            if rounded_s:
                dom_b = max(set(rounded_s), key=rounded_s.count)
                dom_ratio = rounded_s.count(dom_b) / float(len(rounded_s))
                cand_ts = "6/8" if dom_b == 6 else f"{dom_b}/4"
                # Do not falsely switch 6/8 -> 3/4 (6 beamed eighth notes equal 3.0 quarter-note beats)
                if cur_ts == "6/8" and dom_b == 3:
                    cand_ts = "6/8"
                if dom_b in (2, 3, 4, 6) and dom_ratio >= 0.65 and cand_ts != cur_ts:
                    sys_lines.insert(1, f"Time: {cand_ts}")
                    cur_ts = cand_ts
        out_lines.extend(sys_lines)

    # Extract bottom printed stanzas (verses 2, 3, 4...) from footer_crop when present
    if rapid_ocr is not None:
        title_norm = re.sub(r"\W+", "", meta["title"].lower())
        for page in page_layouts:
            fc = getattr(page, "footer_crop", None)
            if fc is None or fc.size == 0 or fc.shape[0] < 40:
                continue
            try:
                res_ft = rapid_ocr(fc, use_det=True, use_cls=False, use_rec=True)
            except Exception:
                res_ft = None
            boxes = getattr(res_ft, "boxes", None)
            txts = getattr(res_ft, "txts", None)
            if boxes is None or txts is None:
                continue
            fw = fc.shape[1]
            items: List[Tuple[float, float, str]] = []
            for box, txt in zip(boxes, txts):
                s_txt = str(txt).strip()
                if not s_txt or len(s_txt) < 3:
                    continue
                low = s_txt.lower()
                if "copyright" in low or "©" in s_txt:
                    continue
                low_norm = re.sub(r"\W+", "", low)
                if title_norm and (low_norm == title_norm or low_norm.startswith(title_norm)):
                    continue
                x_min = min(float(pt[0]) for pt in box)
                y_mid = sum(float(pt[1]) for pt in box) / 4.0
                items.append((x_min, y_mid, s_txt))
            if not items:
                continue
            # Split into left/right columns if text spans both halves (common 2-column verse layout)
            left_col = sorted([it for it in items if it[0] < fw * 0.45], key=lambda t: t[1])
            right_col = sorted([it for it in items if it[0] >= fw * 0.45], key=lambda t: t[1])
            ordered = left_col + right_col
            for _x, _y, txt_line in ordered:
                out_lines.append(f"VerseText: {txt_line}")

    return "\n".join(out_lines)
