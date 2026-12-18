"""Content-aware row classification (music vs lyrics) and voice-label normalization."""

from __future__ import annotations

import re
from typing import Any, Optional, Tuple

import cv2
import numpy as np


def parse_voice_label_token(raw_text: str) -> Optional[str]:
    """Map left-margin OCR token (e.g. 'S.', 'S+A', 'TB.', 'TR.', 'S/A:') to canonical S/A/T/B."""
    raw = re.sub(r"[\s:.\-,;]+", "", (raw_text or "").upper())
    if not raw:
        return None
    if raw in ("S", "S/A", "S+A", "SA", "S1", "S2", "5/A", "5+A", "SOLO", "TR", "TREBLE", "SOP"):
        return "S"
    if raw in ("A", "A1", "A2", "C", "ALTO", "CONTRALTO"):
        return "A"
    if raw in ("T", "T/B", "T+B", "TB", "T1", "T2", "TENOR", "TEN"):
        return "T"
    if raw in ("B", "8", "B1", "B2", "BASS", "BAIXO"):
        return "B"
    # Handle leading S/A/T/B followed by stray digit/dot
    if raw in ("S/", "A/", "T/", "B/"):
        return raw[0]
    return None


def is_digit_dominated_text(text: str) -> bool:
    """Return True if OCR text looks predominantly like Not Angka digits/dots/bars rather than words."""
    if not text:
        return False
    # Strip optional leading voice label like "S." / "S+A" / "TB." / "TR."
    cleaned = re.sub(r"^\s*(?:S\s*[+/]\s*A|T\s*[+/]\s*B|TB|SA|TR|Solo|[SATBC])\s*[.:)]*\s*", "", text, flags=re.I)
    # Strip leading verse number like "1." or "2."
    cleaned = re.sub(r"^\s*[1-9]\s*[.)]\s*", "", cleaned)
    if not cleaned.strip():
        return False
    digits = len(re.findall(r"[0-7]", cleaned))
    # Count alphabetic characters, ignoring isolated single 'i'/'l'/'I'/'o'/'O' which OCR confuses with 1/0
    words = re.findall(r"[A-Za-zÀ-ÿ]+", cleaned)
    alpha_chars = sum(len(w) for w in words if len(w) >= 2 or w not in ("i", "l", "I", "o", "O"))
    if digits < 3:
        return False
    # Real lyric lines rarely have >= 3 digits and always have far more alphabetic chars
    return digits >= alpha_chars * 0.85


def ocr_band_is_music(band_gray: np.ndarray, rapid_ocr: Any) -> Optional[bool]:
    """Quickly classify an ambiguous horizontal band via RapidOCR text content; None if inconclusive."""
    if rapid_ocr is None or band_gray is None or band_gray.size == 0:
        return None
    bh, bw = band_gray.shape[:2]
    if bh < 14 or bw < 80:
        return None
    # Downscale wide bands to <= 960px so PP-OCRv6 detector runs in ~30ms instead of ~800ms
    scale = min(1.0, 960.0 / float(bw))
    if bw < 600:
        scale = 600.0 / float(bw)
    nh = max(24, int(round(bh * scale)))
    nw = max(64, int(round(bw * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    img = cv2.resize(band_gray, (nw, nh), interpolation=interp)
    if img.shape[0] < 48:
        vpad = (48 - img.shape[0]) // 2 + 4
        img = cv2.copyMakeBorder(img, vpad, vpad, 0, 0, cv2.BORDER_CONSTANT, value=255)
    try:
        res = rapid_ocr(img, use_det=True, use_cls=False, use_rec=True)
    except Exception:
        return None
    txts = getattr(res, "txts", None)
    if not txts:
        return None
    joined = " ".join(str(t).strip() for t in txts if str(t).strip())
    if not joined:
        return None
    # Check digit-vs-word balance
    cleaned = re.sub(r"^\s*(?:S\s*[+/]\s*A|T\s*[+/]\s*B|TB|SA|TR|Solo|[SATBC])\s*[.:)]*\s*", "", joined, flags=re.I)
    cleaned = re.sub(r"^\s*[1-9]\s*[.)]\s*", "", cleaned)
    digits = len(re.findall(r"[0-7]", cleaned))
    long_words = [w for w in re.findall(r"[A-Za-zÀ-ÿ]+", cleaned) if len(w) >= 2]
    alpha_chars = sum(len(w) for w in long_words)
    if alpha_chars >= 10 and digits <= 2:
        return False
    if digits >= 4 and digits >= alpha_chars * 0.65:
        return True
    if alpha_chars >= 6 and alpha_chars > digits * 2.0:
        return False
    return None


def compute_band_music_features(band_bin: np.ndarray) -> Tuple[float, float, int]:
    """Return (wide_word_ratio, isolated_digit_ratio, n_glyphs) for fast geometric row classification."""
    bh, bw = band_bin.shape[:2]
    if bh < 10 or bw < 20:
        return 1.0, 0.0, 0
    # Strip thin horizontal beams/slurs near top/bottom so they don't glue adjacent digits into 'words'
    h_open = cv2.morphologyEx(band_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(24, int(bw * 0.015)), 1)))
    core = cv2.subtract(band_bin, h_open)

    close_w = max(6, min(10, int(round(bh * 0.18))))
    hclose = cv2.morphologyEx(core, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (close_w, 1)))
    nl, _labels, stats, _ = cv2.connectedComponentsWithStats(hclose)
    widths = [
        int(stats[k][2])
        for k in range(1, nl)
        if int(stats[k][3]) >= bh * 0.30 and int(stats[k][2]) >= 3
    ]
    if not widths:
        return 1.0, 0.0, 0
    wide_words = sum(1 for ww in widths if ww >= bh * 1.9)
    narrow = sum(1 for ww in widths if ww <= bh * 0.95)
    n = float(len(widths))
    return wide_words / n, narrow / n, len(widths)


def is_text_like_band_robust(band_bin: np.ndarray) -> bool:
    """Return True if a horizontal band looks like prose/lyrics rather than spaced Not Angka digits."""
    wide_ratio, narrow_ratio, n_glyphs = compute_band_music_features(band_bin)
    if n_glyphs == 0:
        return True
    # Prose/lyrics have many multi-letter wide clusters; beamed Not Angka rows have mostly narrow digits
    if wide_ratio >= 0.18:
        return True
    if wide_ratio >= 0.11 and narrow_ratio < 0.72:
        return True
    return False
