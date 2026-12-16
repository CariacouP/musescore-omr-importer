"""Automated concordance verification between original score and rendered PDF/MusicXML."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

from omr_engines.harmony_parser import parse_chord_symbol
from omr_engines.pdf_utils import render_pdf_to_images
from omr_engines.score_layout import is_expression_marking, is_rehearsal_mark
from omr_engines.score_verifier import verify_and_repair_score
from omr_engines.text_ocr import extract_text_boxes
from omr_engines.text_tokens import TextBox


@dataclass(frozen=True)
class DimensionScore:
    """Concordance score and diagnostic counts for one verification axis."""

    score: float
    matched: int
    expected: int
    details: str


@dataclass(frozen=True)
class ConcordanceReport:
    """Full original-vs-rendered score concordance report."""

    overall_score: float
    title: DimensionScore
    author: DimensionScore
    lyrics: DimensionScore
    annotations: DimensionScore
    notes: DimensionScore
    rendered_pdf: str
    page_count_original: int
    page_count_rendered: int
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm_boxes(boxes: list[TextBox], img_path: Path) -> list[tuple[TextBox, float, float]]:
    from PIL import Image

    with Image.open(img_path) as im:
        w, h = im.size
    fw, fh = float(max(1, w)), float(max(1, h))
    return [(b, b.cx / fw, b.cy / fh) for b in boxes if b.text.strip()]


def _seq_sim(a: str, b: str) -> float:
    return 1.0 if (not a and not b) else (0.0 if (not a or not b) else SequenceMatcher(None, a.lower(), b.lower()).ratio())


def _score_title(
    orig0: list[tuple[TextBox, float, float]], rend0: list[tuple[TextBox, float, float]]
) -> DimensionScore:
    def top_line(items: list[tuple[TextBox, float, float]]) -> list[tuple[TextBox, float, float]]:
        cands = [it for it in items if it[2] < 0.14 and not it[0].text.strip().isdigit()]
        if not cands:
            return []
        best = max(cands, key=lambda it: it[0].height)
        return sorted(
            [it for it in cands if abs(it[2] - best[2]) <= 0.015 and it[0].height >= best[0].height * 0.65],
            key=lambda x: x[1],
        )

    o_line, r_line = top_line(orig0), top_line(rend0)
    o_txt, r_txt = " ".join(it[0].text for it in o_line).strip(), " ".join(it[0].text for it in r_line).strip()
    if not o_txt and not r_txt:
        return DimensionScore(1.0, 0, 0, "no title in original")
    text_sim = _seq_sim(o_txt, r_txt)
    o_cx, r_cx = sum(it[1] for it in o_line) / max(1, len(o_line)), sum(it[1] for it in r_line) / max(1, len(r_line))
    pos_sim = max(0.0, 1.0 - abs(o_cx - r_cx) * 2.0) if (o_line and r_line) else 0.0
    return DimensionScore(round(0.75 * text_sim + 0.25 * pos_sim, 3), int(text_sim >= 0.7), 1, f"orig={o_txt!r} vs rend={r_txt!r}")


def _score_author(
    orig0: list[tuple[TextBox, float, float]], rend0: list[tuple[TextBox, float, float]]
) -> DimensionScore:
    def extract_author_tokens(items: list[tuple[TextBox, float, float]]) -> list[str]:
        rows: list[list[tuple[TextBox, float, float]]] = []
        for it in sorted([x for x in items if x[2] < 0.16 and not x[0].text.strip().isdigit()], key=lambda x: (x[2], x[1])):
            if rows and abs(it[2] - rows[-1][0][2]) <= 0.012:
                rows[-1].append(it)
            else:
                rows.append([it])
        toks: list[str] = []
        for row in rows:
            row.sort(key=lambda x: x[1])
            right_segs = [x for x in row if x[1] > 0.55]
            if right_segs and (row[0][1] > 0.50 or any((right_segs[0][1] - row[i][1]) > 0.12 for i in range(len(row)))):
                toks.extend(x[0].text for x in right_segs)
        toks.extend(b.text for b, _, _ in items if "©" in b.text)
        return toks

    o_toks = extract_author_tokens(orig0)
    r_toks = extract_author_tokens(rend0)
    if not o_toks and not r_toks:
        return DimensionScore(1.0, 0, 0, "no author/rights metadata in original")
    o_txt, r_txt = " ".join(o_toks), " ".join(r_toks)
    sim = round(_seq_sim(o_txt, r_txt), 3)
    return DimensionScore(sim, int(sim >= 0.6), 1, f"orig={o_txt!r} vs rend={r_txt!r}")


def _is_annotation_tok(txt: str) -> bool:
    return bool(is_expression_marking(txt) or is_rehearsal_mark(txt) or parse_chord_symbol(txt) is not None)


def _score_lyrics(
    orig_pages: list[list[tuple[TextBox, float, float]]],
    rend_pages: list[list[tuple[TextBox, float, float]]],
) -> DimensionScore:
    def body_lyrics(pages: list[list[tuple[TextBox, float, float]]]) -> list[tuple[str, float, float]]:
        out: list[tuple[str, float, float]] = []
        for p_idx, items in enumerate(pages):
            for b, nx, ny in items:
                txt = b.text.strip().strip("-")
                if not txt or txt.isdigit() or (p_idx == 0 and ny < 0.14) or ny > 0.94 or nx < 0.06:
                    continue
                if _is_annotation_tok(txt) or "©" in txt:
                    continue
                out.append((txt.lower(), nx, ny))
        return out

    o_lyr, r_lyr = body_lyrics(orig_pages), body_lyrics(rend_pages)
    if not o_lyr and not r_lyr:
        return DimensionScore(1.0, 0, 0, "no lyrics in original")
    if not o_lyr or not r_lyr:
        return DimensionScore(0.0, 0, len(o_lyr), f"orig={len(o_lyr)} tokens vs rend={len(r_lyr)}")

    o_words, r_words = [x[0] for x in o_lyr], [x[0] for x in r_lyr]
    matcher = SequenceMatcher(None, o_words, r_words)
    pos_dists: list[float] = []
    matched = 0
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            _, ox, oy = o_lyr[block.a + k]
            _, rx, ry = r_lyr[block.b + k]
            pos_dists.append(abs(ox - rx) + abs(oy - ry))
            matched += 1
    seq_ratio = matcher.ratio()
    pos_score = max(0.0, 1.0 - (sum(pos_dists) / len(pos_dists))) if pos_dists else 0.0
    score = round(0.70 * seq_ratio + 0.30 * pos_score, 3)
    return DimensionScore(score, matched, len(o_lyr), f"matched={matched}/{len(o_lyr)}, seq={seq_ratio:.2f}, pos={pos_score:.2f}")


def _score_annotations(
    orig_pages: list[list[tuple[TextBox, float, float]]],
    rend_pages: list[list[tuple[TextBox, float, float]]],
) -> DimensionScore:
    def collect(pages: list[list[tuple[TextBox, float, float]]]) -> list[str]:
        return [
            b.text.strip().lower()
            for items in pages for b, _, ny in items
            if 0.08 <= ny <= 0.94 and _is_annotation_tok(b.text)
        ]

    o_ann, r_ann = collect(orig_pages), collect(rend_pages)
    if not o_ann and not r_ann:
        return DimensionScore(1.0, 0, 0, "no chords/annotations in original")
    if not o_ann or not r_ann:
        return DimensionScore(0.0, 0, len(o_ann), f"orig={len(o_ann)} vs rend={len(r_ann)}")
    sim = round(SequenceMatcher(None, o_ann, r_ann).ratio(), 3)
    matched = sum(b.size for b in SequenceMatcher(None, o_ann, r_ann).get_matching_blocks())
    return DimensionScore(sim, matched, len(o_ann), f"orig={len(o_ann)}, rend={len(r_ann)}")


def _corr1d(a: Any, b: Any) -> float:
    import numpy as np

    da, db = a - a.mean(), b - b.mean()
    denom = float(np.linalg.norm(da) * np.linalg.norm(db))
    return max(0.0, float(np.dot(da, db)) / denom) if denom > 1e-8 else 0.0


def _score_notes(
    orig_imgs: list[Path], rend_imgs: list[Path], musicxml_path: Path
) -> DimensionScore:
    import numpy as np
    from PIL import Image

    root = ET.parse(musicxml_path).getroot()
    ver = verify_and_repair_score(root, mark_uncertain=False, skip_lexical=True)
    measures = root.findall(".//measure")
    notes_cnt = len(root.findall(".//note"))
    rhythm_ratio = max(0.0, 1.0 - (ver.rhythm_issues / max(1, len(measures))))

    vis_scores: list[float] = []
    for o_p, r_p in zip(orig_imgs, rend_imgs):
        with Image.open(o_p) as oi, Image.open(r_p) as ri:
            oa = 1.0 - np.asarray(oi.convert("L").resize((240, 340)), dtype=float) / 255.0
            ra = 1.0 - np.asarray(ri.convert("L").resize((240, 340)), dtype=float) / 255.0
            vis_scores.append(0.6 * _corr1d(oa.mean(axis=1), ra.mean(axis=1)) + 0.4 * _corr1d(oa.mean(axis=0), ra.mean(axis=0)))
    vis = sum(vis_scores) / len(vis_scores) if vis_scores else 0.0
    page_ratio = min(len(orig_imgs), len(rend_imgs)) / max(1, max(len(orig_imgs), len(rend_imgs)))
    score = round(0.50 * rhythm_ratio + 0.35 * vis + 0.15 * page_ratio, 3)
    return DimensionScore(
        score, notes_cnt, max(1, len(measures)),
        f"notes={notes_cnt}, rhythm_ok={len(measures) - ver.rhythm_issues}/{len(measures)}, vis_corr={vis:.2f}",
    )


def verify_score_concordance(
    original_input: Path,
    original_images: list[Path],
    rendered_pdf: Path,
    musicxml_path: Path,
    orig_dpi: int = 300,
    render_dpi: int = 150,
) -> ConcordanceReport:
    """Compare original score against MusicXML + MuseScore-rendered PDF across 5 axes."""
    orig_pdf = original_input if original_input.suffix.lower() == ".pdf" else None
    orig_pages = [
        _norm_boxes(extract_text_boxes(img, orig_pdf, idx, dpi=orig_dpi), img)
        for idx, img in enumerate(original_images)
    ]
    with tempfile.TemporaryDirectory(prefix="omr_conc_") as tmp:
        rend_imgs = render_pdf_to_images(rendered_pdf, Path(tmp), dpi=render_dpi)
        rend_pages = [
            _norm_boxes(extract_text_boxes(img, rendered_pdf, idx, dpi=render_dpi), img)
            for idx, img in enumerate(rend_imgs)
        ]
        t_sc = _score_title(orig_pages[0], rend_pages[0]) if (orig_pages and rend_pages) else DimensionScore(0.0, 0, 1, "missing page")
        a_sc = _score_author(orig_pages[0], rend_pages[0]) if (orig_pages and rend_pages) else DimensionScore(1.0, 0, 0, "missing page")
        l_sc = _score_lyrics(orig_pages, rend_pages)
        an_sc = _score_annotations(orig_pages, rend_pages)
        n_sc = _score_notes(original_images, rend_imgs, musicxml_path)

    overall = round(0.15 * t_sc.score + 0.10 * a_sc.score + 0.30 * l_sc.score + 0.15 * an_sc.score + 0.30 * n_sc.score, 3)
    issues = [
        f"{name} concordance low ({dim.score:.2f}): {dim.details}"
        for name, dim in (("title", t_sc), ("author", a_sc), ("lyrics", l_sc), ("annotations", an_sc), ("notes", n_sc))
        if dim.score < 0.70
    ]
    if len(orig_pages) != len(rend_pages):
        issues.append(f"page count mismatch: original={len(orig_pages)} vs rendered={len(rend_pages)}")

    return ConcordanceReport(
        overall, t_sc, a_sc, l_sc, an_sc, n_sc,
        str(rendered_pdf), len(orig_pages), len(rend_pages), tuple(issues),
    )
