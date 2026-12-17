"""Unified text extraction layer: digital PDF (pypdfium2) + scan/image (RapidOCR)."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

from omr_engines.homr_geometry import PageGeometry
from omr_engines.text_tokens import TextBox, TextSource, decode_music_dynamic, is_legacy_music_glyph_token, normalize_line_tokens

_normalize_line_tokens = normalize_line_tokens
_OCR_INSTANCE: Any | None = None
_CharBox = tuple[str, float, float, float, float]

MUSIC_FONT_KEYWORDS: tuple[str, ...] = (
    "music", "smufl", "maestro", "petrucci", "engraver", "opus", "sonata",
    "bravura", "leland", "finale", "emmentaler", "gonville",
)
_GLYPH_CHARS: frozenset[str] = frozenset("œŒπΠµ∆∑∏√∞≈≠≤≥†‡§¶◊&?#$%@^~|\\")


_SMUFL_ACC: dict[int, str] = {0xE260: "b", 0xE262: "#", 0xED60: "b", 0xED62: "#"}


def _is_usable_char(ch: str) -> bool:
    return bool(ch) and not (0xE000 <= (c := ord(ch)) <= 0xF8FF) and (c >= 32 or ch in ("\t", "\n", "\r"))


def _is_symbol_glyph(ch: str) -> bool:
    c = ord(ch)
    return 0xE000 <= c <= 0xF8FF or ch in _GLYPH_CHARS or (c > 0x024F and ch not in "’‘“”—–…€")


def _detect_music_fonts(char_fonts: list[tuple[str, str]]) -> set[str]:
    """Identify pure music/symbol fonts via keywords, PUA density, or glyph density without prose."""
    stats: dict[str, list[int]] = {}
    run_len: dict[str, int] = {}
    word_chars: dict[str, int] = {}
    for ch, font in char_fonts:
        if not font or ch.isspace():
            run_len[font] = 0
            continue
        entry = stats.setdefault(font, [0, 0, 0])
        entry[0] += 1
        entry[1] += int(0xE000 <= ord(ch) <= 0xF8FF)
        entry[2] += int(_is_symbol_glyph(ch))
        if "a" <= ch <= "z":
            run_len[font] = run_len.get(font, 0) + 1
            word_chars[font] = word_chars.get(font, 0) + (3 if run_len[font] == 3 else (1 if run_len[font] > 3 else 0))
        else:
            run_len[font] = 0
    return {
        font for font, (total, pua, sym) in stats.items()
        if any(kw in font for kw in MUSIC_FONT_KEYWORDS)
        or (total > 0 and pua / total >= 0.25)
        or (total >= 4 and sym / total >= 0.25 and word_chars.get(font, 0) < 15)
    }


def _get_char_font_lower(tp: Any, char_idx: int, buf: Any, flags: Any) -> str:
    try:
        raw_tp = getattr(tp, "raw", None)
        if raw_tp is None or type(raw_tp).__name__ == "MagicMock":
            return ""
        import pypdfium2.raw as pdfium_c  # type: ignore[import-untyped]

        size = pdfium_c.FPDFText_GetFontInfo(raw_tp, char_idx, buf, 256, ctypes.byref(flags))
        return buf.value.decode("utf-8", "replace").lower() if size > 0 else ""
    except Exception:
        return ""


def _chars_to_box(chars: list[_CharBox], source: TextSource, confidence: float) -> TextBox:
    return TextBox(
        "".join(c[0] for c in chars), min(c[1] for c in chars), min(c[2] for c in chars),
        max(c[3] for c in chars), max(c[4] for c in chars), confidence, source,
    )


def _split_hyphenated_chars(chars: list[_CharBox], source: TextSource, confidence: float) -> list[TextBox]:
    if not chars:
        return []
    boxes: list[TextBox] = []
    seg: list[_CharBox] = []
    for item in chars:
        seg.append(item)
        if item[0] == "-" and len(seg) > 1:
            boxes.append(_chars_to_box(seg, source, confidence))
            seg = []
    if seg:
        boxes.append(_chars_to_box(seg, source, confidence))
    return boxes


def _extract_pdf_text_boxes(source_pdf: Path, page_index: int, dpi: int) -> list[TextBox]:
    """Extract clean non-PUA, non-music-font text boxes from a digital PDF page via pypdfium2."""
    import pypdfium2 as pdfium  # type: ignore[import-untyped]

    scale = dpi / 72.0
    doc = pdfium.PdfDocument(str(source_pdf))
    try:
        if page_index < 0 or page_index >= len(doc):
            return []
        page = doc[page_index]
        try:
            _, page_h = page.get_size()
            tp = page.get_textpage()
            n_chars = tp.count_chars()
            if n_chars <= 0:
                return []
            buf, flags = ctypes.create_string_buffer(256), ctypes.c_int()
            char_fonts = [
                (tp.get_text_range(i, 1), _get_char_font_lower(tp, i, buf, flags))
                for i in range(n_chars)
            ]
            music_fonts = _detect_music_fonts(char_fonts)
            boxes: list[TextBox] = []
            run: list[_CharBox] = []
            for i, (ch, font) in enumerate(char_fonts):
                if ch and (acc := _SMUFL_ACC.get(ord(ch))) is not None:
                    left, bottom, right, top = tp.get_charbox(i)
                    run.append((acc, left * scale, (page_h - top) * scale, max(left * scale + 1.0, right * scale), max((page_h - top) * scale + 1.0, (page_h - bottom) * scale)))
                    continue
                is_smufl_dyn = bool(ch) and 0xE520 <= ord(ch) <= 0xE53D
                if font in music_fonts or is_smufl_dyn:
                    boxes.extend(_split_hyphenated_chars(run, "pdf", 1.0))
                    run = []
                    if (dyn := decode_music_dynamic(ch)) is not None:
                        left, bottom, right, top = tp.get_charbox(i)
                        x0, x1 = left * scale, max(left * scale + 1.0, right * scale)
                        y0, y1 = (page_h - top) * scale, max((page_h - top) * scale + 1.0, (page_h - bottom) * scale)
                        boxes.append(TextBox(dyn, x0, y0, x1, y1, 1.0, "pdf"))
                    continue
                if not _is_usable_char(ch) or ch.isspace():
                    boxes.extend(_split_hyphenated_chars(run, "pdf", 1.0))
                    run = []
                    continue
                left, bottom, right, top = tp.get_charbox(i)
                x0, x1 = left * scale, max(left * scale + 1.0, right * scale)
                y0, y1 = (page_h - top) * scale, max((page_h - top) * scale + 1.0, (page_h - bottom) * scale)
                if run:
                    char_h = max(4.0, y1 - y0)
                    prev_cy = (run[-1][2] + run[-1][4]) / 2.0
                    if abs(((y0 + y1) / 2.0) - prev_cy) > char_h * 0.8 or (x0 - run[-1][3]) > char_h * 0.45:
                        boxes.extend(_split_hyphenated_chars(run, "pdf", 1.0))
                        run = []
                run.append((ch, x0, y0, x1, y1))
            boxes.extend(_split_hyphenated_chars(run, "pdf", 1.0))
            return normalize_line_tokens([b for b in boxes if not is_legacy_music_glyph_token(b.text)])
        finally:
            page.close()
    finally:
        doc.close()


def _get_ocr_engine() -> Any:
    global _OCR_INSTANCE
    if _OCR_INSTANCE is None:
        from rapidocr import RapidOCR  # type: ignore[import-untyped]

        _OCR_INSTANCE = RapidOCR()
    return _OCR_INSTANCE


def _split_line_to_boxes(text: str, x0: float, y0: float, x1: float, y1: float, score: float) -> list[TextBox]:
    cleaned = text.strip()
    if not cleaned:
        return []
    total_len, width, boxes, idx = max(1, len(cleaned)), max(1.0, x1 - x0), [], 0
    while idx < len(cleaned):
        if cleaned[idx].isspace():
            idx += 1
            continue
        start = idx
        while idx < len(cleaned) and not cleaned[idx].isspace():
            if cleaned[idx] == "-" and idx > start:
                idx += 1
                break
            idx += 1
        if (tok := cleaned[start:idx]):
            boxes.append(TextBox(tok, x0 + (start / total_len) * width, y0, x0 + (idx / total_len) * width, y1, score, "ocr"))
    return boxes


def _compute_crop_bands(img_h: int, geometry: PageGeometry | None) -> list[tuple[int, int]]:
    if geometry is None or not geometry.staffs:
        return [(0, img_h)]
    bands: list[tuple[int, int]] = []
    ordered = sorted(geometry.staffs, key=lambda s: s.min_y)
    if (header_end := min(img_h, int(ordered[0].min_y + ordered[0].unit_size))) > 10:
        bands.append((0, header_end))
    for i, st in enumerate(ordered):
        y0 = max(0, int(st.min_y - max(24.0, st.unit_size * 4.5)))
        y1 = min(img_h, int(st.max_y + max(40.0, st.unit_size * 7.5)))
        if i + 1 < len(ordered):
            y1 = max(y1, min(img_h, int(ordered[i + 1].min_y)))
        if bands and y0 <= bands[-1][1]:
            bands[-1] = (bands[-1][0], max(bands[-1][1], y1))
        else:
            bands.append((y0, y1))
    return bands or [(0, img_h)]


def _is_cjk_or_noise_ocr(text: str, score: float) -> bool:
    if score < 0.48 or not text.strip():
        return True
    return any(0x2E80 <= ord(ch) <= 0x9FFF or 0xF900 <= ord(ch) <= 0xFAFF for ch in text)


def _extract_rapidocr_text_boxes(image_path: Path, geometry: PageGeometry | None = None) -> list[TextBox]:
    from PIL import Image

    ocr = _get_ocr_engine()
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        img_w, img_h = rgb.size
        raw_boxes: list[TextBox] = []
        for y0_b, y1_b in _compute_crop_bands(img_h, geometry):
            crop = rgb if (y0_b == 0 and y1_b == img_h) else rgb.crop((0, y0_b, img_w, y1_b))
            out = ocr(crop)
            boxes, txts, scores = getattr(out, "boxes", None), getattr(out, "txts", None), getattr(out, "scores", None)
            if boxes is None or txts is None or scores is None:
                continue
            for poly, txt, score in zip(boxes, txts, scores):
                if _is_cjk_or_noise_ocr(str(txt), float(score)):
                    continue
                xs, ys = [float(pt[0]) for pt in poly], [float(pt[1]) + y0_b for pt in poly]
                raw_boxes.extend(_split_line_to_boxes(str(txt), min(xs), min(ys), max(xs), max(ys), float(score)))
    return normalize_line_tokens(raw_boxes)


def _ocr_overlaps_pdf(ob: TextBox, pb: TextBox) -> bool:
    if (pb.x0 - 6.0) <= ob.cx <= (pb.x1 + 6.0) and (pb.y0 - 6.0) <= ob.cy <= (pb.y1 + 6.0):
        return True
    if abs(ob.cy - pb.cy) <= max(14.0, pb.height * 0.9):
        ox = min(ob.x1, pb.x1) - max(ob.x0, pb.x0)
        if ox > 0 and ox >= 0.25 * min(max(1.0, ob.width), max(1.0, pb.width)):
            return True
        return ob.text.strip().lower() == pb.text.strip().lower() and abs(ob.cx - pb.cx) <= max(60.0, pb.width * 1.5)
    return False


def _merge_pdf_and_ocr(pdf_boxes: list[TextBox], ocr_boxes: list[TextBox]) -> list[TextBox]:
    return [*pdf_boxes, *(ob for ob in ocr_boxes if not any(_ocr_overlaps_pdf(ob, pb) for pb in pdf_boxes))]


def extract_text_boxes(
    image_path: Path, source_pdf: Path | None, page_index: int, dpi: int = 300,
    geometry: PageGeometry | None = None, include_image_ocr: bool = False,
) -> list[TextBox]:
    """Extract text boxes from a PDF text layer when available, else RapidOCR on the image."""
    pdf_boxes: list[TextBox] = []
    if source_pdf is not None and source_pdf.is_file() and source_pdf.suffix.lower() == ".pdf":
        try:
            pdf_boxes = _extract_pdf_text_boxes(source_pdf, page_index=page_index, dpi=dpi)
        except Exception:
            pdf_boxes = []
    if pdf_boxes and not include_image_ocr:
        return pdf_boxes
    ocr_boxes = _extract_rapidocr_text_boxes(image_path, geometry=geometry) if image_path.is_file() else []
    return _merge_pdf_and_ocr(pdf_boxes, ocr_boxes) if pdf_boxes else ocr_boxes
