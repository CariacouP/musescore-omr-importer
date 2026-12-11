"""Post-processing for OMR MusicXML: PDF lyric refinement, hyphenation, and stray-mark cleanup."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
import re
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class PostProcessReport:
    """Summary of MusicXML post-processing changes."""

    hyphens_restored: int = 0
    typos_fixed: int = 0
    articulations_removed: int = 0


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
                tp = page.get_textpage()
                raw = tp.get_text_range()
            finally:
                page.close()
            clean = "".join(ch for ch in raw if not (0xE000 <= ord(ch) <= 0xF8FF))
            for token in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ'’\-]+", clean):
                stripped = token.strip("-'’")
                if len(stripped) >= 2 and not stripped.isdigit():
                    words.add(stripped)
                    for sub in stripped.split("-"):
                        if len(sub) >= 2:
                            words.add(sub)
    finally:
        doc.close()
    return words


def _best_vocab_match(joined: str, vocab_by_lower: dict[str, str]) -> str | None:
    """Find an exact or high-confidence fuzzy word match in PDF vocabulary."""
    key = joined.lower()
    if key in vocab_by_lower:
        return vocab_by_lower[key]
    if len(key) < 4:
        return None

    best_word: str | None = None
    best_ratio = 0.0
    for cand_lower, cand_orig in vocab_by_lower.items():
        if abs(len(cand_lower) - len(key)) > 1:
            continue
        ratio = SequenceMatcher(None, key, cand_lower).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_word = cand_orig
    return best_word if best_ratio >= 0.80 else None


def _split_word_into_syllable_lengths(target: str, parts: list[str]) -> list[str]:
    """Redistribute corrected word characters across the original syllable count."""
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
            remaining_slots = len(parts) - idx - 1
            max_take = max(1, len(target) - pos - remaining_slots)
            take = min(share, max_take)
            result.append(target[pos : pos + take])
            pos += take
    return result


def _set_syllabic(lyric_el: ET.Element, value: str) -> None:
    syl_el = lyric_el.find("syllabic")
    if syl_el is None:
        syl_el = ET.Element("syllabic")
        lyric_el.insert(0, syl_el)
    syl_el.text = value


def refine_lyrics_in_tree(root: ET.Element, vocabulary: set[str]) -> tuple[int, int]:
    """Restore begin/middle/end lyric hyphens and fix OCR typos using PDF vocabulary."""
    if not vocabulary:
        return 0, 0
    vocab_by_lower = {w.lower(): w for w in vocabulary}
    hyphens_restored = 0
    typos_fixed = 0

    for part in root.findall("part"):
        verses: dict[str, list[ET.Element]] = {}
        for lyr in part.iter("lyric"):
            num = lyr.get("number", "1")
            if lyr.find("text") is not None and (lyr.findtext("text") or "").strip():
                verses.setdefault(num, []).append(lyr)

        for seq in verses.values():
            idx = 0
            while idx < len(seq):
                matched = False
                for span in (4, 3, 2):
                    if idx + span > len(seq):
                        continue
                    window = seq[idx : idx + span]
                    texts = [(el.findtext("text") or "").strip() for el in window]
                    if any(len(t) == 0 or len(t) > 6 for t in texts):
                        continue
                    joined = "".join(texts)
                    if len(joined) < 3:
                        continue
                    word = _best_vocab_match(joined, vocab_by_lower)
                    if word is None:
                        continue

                    new_parts = _split_word_into_syllable_lengths(word, texts)
                    for pos_in_win, (el, old_txt, new_txt) in enumerate(
                        zip(window, texts, new_parts)
                    ):
                        if pos_in_win == 0:
                            role = "begin"
                        elif pos_in_win == span - 1:
                            role = "end"
                        else:
                            role = "middle"
                        old_role = el.findtext("syllabic", "single")
                        if old_role != role:
                            _set_syllabic(el, role)
                            hyphens_restored += 1
                        if old_txt.lower() != new_txt.lower() and new_txt:
                            text_el = el.find("text")
                            if text_el is not None:
                                text_el.text = new_txt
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
    hyphens = 0
    typos = 0
    removed = 0

    if refine_lyrics and source_input is not None:
        vocab = extract_pdf_vocabulary(source_input)
        hyphens, typos = refine_lyrics_in_tree(root, vocab)

    if remove_articulations:
        removed = strip_stray_articulations(root)

    if hyphens or typos or removed:
        tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)

    return PostProcessReport(
        hyphens_restored=hyphens,
        typos_fixed=typos,
        articulations_removed=removed,
    )
