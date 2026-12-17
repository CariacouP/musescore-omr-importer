"""Post-processing for OMR MusicXML: hybrid OCR reconciliation, lyric refinement, and verification."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

from omr_engines.musicxml_credits import strip_forced_breaks
from omr_engines.musicxml_sanitizer import sanitize_musicxml_for_musescore
from omr_engines.score_verifier import verify_and_repair_score
from omr_engines.spatial_reconciler import reconcile_text_into_musicxml
from omr_engines.text_ocr import extract_text_boxes
from omr_engines.voice_sanitizer import sanitize_measure_voices


@dataclass(frozen=True)
class PostProcessReport:
    """Summary of MusicXML post-processing changes."""

    hyphens_restored: int = 0
    typos_fixed: int = 0
    articulations_removed: int = 0
    lyrics_injected: int = 0
    directions_injected: int = 0
    credits_injected: int = 0
    uncertain_marks: int = 0


def extract_pdf_vocabulary(pdf_path: Path) -> set[str]:
    """Extract clean human-readable words from a digital PDF via pypdfium2."""
    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        return set()
    try:
        import pypdfium2 as pdfium  # type: ignore[import-untyped]
    except ImportError:
        return set()

    words: set[str] = set()
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        for idx in range(len(doc)):
            page = doc[idx]
            try:
                raw = page.get_textpage().get_text_range()
            finally:
                page.close()
            clean = "".join(ch for ch in raw if not (0xE000 <= ord(ch) <= 0xF8FF))
            for token in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ'’\-]+", clean):
                stripped = token.strip("-'’")
                if len(stripped) >= 2 and not stripped.isdigit():
                    words.add(stripped)
                    words.update(sub for sub in stripped.split("-") if len(sub) >= 2)
    finally:
        doc.close()
    return words


def _best_vocab_match(joined: str, vocab_by_lower: dict[str, str]) -> str | None:
    key = joined.lower()
    if key in vocab_by_lower:
        return vocab_by_lower[key]
    if len(key) < 4:
        return None
    best_word: str | None = None
    best_ratio = 0.0
    for cand_lower, cand_orig in vocab_by_lower.items():
        if abs(len(cand_lower) - len(key)) <= 1:
            ratio = SequenceMatcher(None, key, cand_lower).ratio()
            if ratio > best_ratio:
                best_ratio, best_word = ratio, cand_orig
    return best_word if best_ratio >= 0.80 else None


def _split_word_into_syllable_lengths(target: str, parts: list[str]) -> list[str]:
    total_src = sum(len(p) for p in parts)
    if total_src == 0 or len(parts) == 1:
        return [target]
    result: list[str] = []
    pos = 0
    for idx, part in enumerate(parts):
        if idx == len(parts) - 1:
            result.append(target[pos:])
        else:
            share = max(1, round(len(target) * (len(part) / total_src)))
            take = min(share, max(1, len(target) - pos - (len(parts) - idx - 1)))
            result.append(target[pos : pos + take])
            pos += take
    return result


def refine_lyrics_in_tree(
    root: ET.Element, vocabulary: set[str], exact_only: bool = False
) -> tuple[int, int]:
    """Restore begin/middle/end lyric hyphens and optionally fix OCR typos using PDF vocabulary."""
    if not vocabulary:
        return 0, 0
    vocab_by_lower = {w.lower(): w for w in vocabulary}
    hyphens_restored = typos_fixed = 0

    for part in root.findall("part"):
        verses: dict[str, list[ET.Element]] = {}
        for lyr in part.iter("lyric"):
            if (lyr.findtext("text") or "").strip():
                verses.setdefault(lyr.get("number", "1"), []).append(lyr)

        for seq in verses.values():
            idx = 0
            while idx < len(seq):
                matched = False
                for span in (4, 3, 2):
                    if idx + span > len(seq):
                        continue
                    window = seq[idx : idx + span]
                    texts = [(el.findtext("text") or "").strip() for el in window]
                    if any(len(t) == 0 or len(t) > 6 for t in texts) or len("".join(texts)) < 3:
                        continue
                    joined = "".join(texts)
                    word = vocab_by_lower.get(joined.lower()) if exact_only else _best_vocab_match(joined, vocab_by_lower)
                    if word is None:
                        continue
                    new_parts = texts if exact_only else _split_word_into_syllable_lengths(word, texts)
                    for pos_w, (el, old_t, new_t) in enumerate(zip(window, texts, new_parts)):
                        role = "begin" if pos_w == 0 else ("end" if pos_w == span - 1 else "middle")
                        if el.findtext("syllabic", "single") != role:
                            syl_el = el.find("syllabic")
                            if syl_el is None:
                                syl_el = ET.Element("syllabic")
                                el.insert(0, syl_el)
                            syl_el.text = role
                            hyphens_restored += 1
                        if not exact_only and old_t.lower() != new_t.lower() and new_t and (t_el := el.find("text")) is not None:
                            t_el.text = new_t
                            typos_fixed += 1
                    idx += span
                    matched = True
                    break
                if not matched:
                    idx += 1
    return hyphens_restored, typos_fixed


def strip_stray_articulations(root: ET.Element) -> int:
    """Remove stray <articulations> and <ornaments> while keeping slurs, ties, and lyrics."""
    removed = 0
    for note in root.iter("note"):
        for notations in list(note.findall("notations")):
            for tag in ("articulations", "ornaments"):
                for child in list(notations.findall(tag)):
                    notations.remove(child)
                    removed += 1
            if len(notations) == 0 and not (notations.text or "").strip():
                note.remove(notations)
    return removed


def postprocess_musicxml(
    musicxml_path: Path,
    source_input: Path | None = None,
    refine_lyrics: bool = True,
    remove_articulations: bool = False,
) -> PostProcessReport:
    """Apply optional lyric refinement and stray-articulation cleanup in place."""
    if not refine_lyrics and not remove_articulations:
        return PostProcessReport()
    tree = ET.parse(musicxml_path)
    root = tree.getroot()
    hyphens = typos = removed = 0
    if refine_lyrics and source_input is not None:
        hyphens, typos = refine_lyrics_in_tree(root, extract_pdf_vocabulary(source_input))
    if remove_articulations:
        removed = strip_stray_articulations(root)
    if hyphens or typos or removed:
        tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)
    return PostProcessReport(hyphens_restored=hyphens, typos_fixed=typos, articulations_removed=removed)


def run_hybrid_postprocess(
    musicxml_path: Path, image_paths: list[Path], geometries: Sequence[Any],
    source_input: Path | None = None, dpi: int = 300, ocr_text: bool = True,
    refine_lyrics: bool = True, strip_articulations: bool = False,
    mark_uncertain: bool = False, scan_annotations: bool = False,
) -> PostProcessReport:
    """Run spatial OCR reconciliation, lyric refinement, cleanup, and score verification."""
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    tree = ET.parse(musicxml_path, parser=parser)
    root = tree.getroot()
    source_pdf = source_input if (source_input and source_input.suffix.lower() == ".pdf") else None

    lyrics_inj = dirs_inj = credits_inj = harm_inj = inst_inj = 0
    boxes: list[list[Any]] = []
    if ocr_text and geometries and image_paths:
        boxes = [
            extract_text_boxes(
                image_paths[g.page_index] if g.page_index < len(image_paths) else image_paths[0],
                source_pdf=source_pdf, page_index=g.page_index, dpi=dpi, geometry=g,
                include_image_ocr=scan_annotations,
            )
            for g in geometries
        ]
        rec = reconcile_text_into_musicxml(root, list(geometries), boxes, dpi=dpi)
        lyrics_inj, dirs_inj, credits_inj = rec.lyrics_injected, rec.directions_injected, rec.credits_injected
        harm_inj, inst_inj = rec.harmonies_injected, rec.instruments_named

    has_pdf_lyrics = bool(ocr_text and lyrics_inj and any(b.source == "pdf" for pb in boxes for b in pb))
    vocab = extract_pdf_vocabulary(source_input) if source_input is not None else set()
    hyphens, typos = refine_lyrics_in_tree(root, vocab, exact_only=has_pdf_lyrics) if (refine_lyrics and vocab) else (0, 0)
    removed = strip_stray_articulations(root) if strip_articulations else 0
    breaks_stripped = strip_forced_breaks(root)
    sanitized = sanitize_measure_voices(root) + sanitize_musicxml_for_musescore(root)
    ver = verify_and_repair_score(root, vocabulary=vocab, mark_uncertain=mark_uncertain, skip_lexical=has_pdf_lyrics)

    if any([lyrics_inj, dirs_inj, credits_inj, harm_inj, inst_inj, hyphens, typos, removed, breaks_stripped, sanitized, ver.lyric_adjustments, ver.lexical_fixes, ver.uncertain_marks]):
        tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)

    return PostProcessReport(
        hyphens_restored=hyphens, typos_fixed=typos + ver.lexical_fixes, articulations_removed=removed,
        lyrics_injected=lyrics_inj, directions_injected=dirs_inj, credits_injected=credits_inj,
        uncertain_marks=ver.uncertain_marks,
    )
