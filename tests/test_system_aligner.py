"""Unit tests for cross-page variable-staff alignment and mixed-font glyph filtering."""

from __future__ import annotations

from types import SimpleNamespace

from omr_engines.score_layout import is_dynamic_token, is_expression_marking
from omr_engines.system_aligner import assign_document_system_slots, canonical_staff_label
from omr_engines.text_ocr import _detect_music_fonts
from omr_engines.text_tokens import TextBox, is_legacy_music_glyph_token


def _fake_staff(y0: float, y1: float, grand: bool = False) -> SimpleNamespace:
    return SimpleNamespace(min_x=200.0, max_x=2000.0, min_y=y0, max_y=y1, average_unit_size=12.0, is_grandstaff=grand)


def _fake_sys(ys: list[tuple[float, float]]) -> SimpleNamespace:
    return SimpleNamespace(staffs=[_fake_staff(y0, y1) for y0, y1 in ys])


def test_canonical_staff_label_normalizes_choral_names() -> None:
    assert canonical_staff_label("Soprano") == "soprano"
    assert canonical_staff_label("S") == "soprano"
    assert canonical_staff_label("Ténor") == "tenor"
    assert canonical_staff_label("Sol.") == "solo"


def test_assign_document_system_slots_aligns_solo_plus_satb() -> None:
    ident = lambda pt: pt
    p1_sys = [_fake_sys([(400, 460), (550, 610), (700, 760), (850, 910)])]
    p2_sys = [
        _fake_sys([(200, 260), (350, 410), (500, 560), (650, 710)]),
        _fake_sys([(1200, 1260), (1350, 1410), (1500, 1560), (1650, 1710), (1800, 1860)]),
    ]
    p1_boxes = [
        TextBox("Soprano", 40, 415, 160, 445, 1.0, "pdf"),
        TextBox("Alto", 40, 565, 120, 595, 1.0, "pdf"),
        TextBox("Ténor", 40, 715, 130, 745, 1.0, "pdf"),
        TextBox("Basse", 40, 865, 130, 895, 1.0, "pdf"),
    ]
    p2_boxes = [
        TextBox("S", 80, 215, 110, 245, 1.0, "pdf"),
        TextBox("A", 80, 365, 110, 395, 1.0, "pdf"),
        TextBox("T", 80, 515, 110, 545, 1.0, "pdf"),
        TextBox("B", 80, 665, 110, 695, 1.0, "pdf"),
        TextBox("Sol.", 60, 1215, 120, 1245, 1.0, "pdf"),
        TextBox("S", 80, 1365, 110, 1395, 1.0, "pdf"),
        TextBox("A", 80, 1515, 110, 1545, 1.0, "pdf"),
        TextBox("T", 80, 1665, 110, 1695, 1.0, "pdf"),
        TextBox("B", 80, 1815, 110, 1845, 1.0, "pdf"),
    ]
    slots, ref_grand = assign_document_system_slots([p1_sys, p2_sys], [ident, ident], [p1_boxes, p2_boxes])
    assert len(ref_grand) == 5
    assert slots == [[(1, 2, 3, 4)], [(1, 2, 3, 4), (0, 1, 2, 3, 4)]]


def test_mixed_quartz_font_not_flagged_as_music_font() -> None:
    mixed_text = "œœœœœœœœœœ∑∑∑∑∑Le plus fort au service des plus petits"
    char_fonts = [(ch, "font000000002cf65888") for ch in mixed_text]
    assert "font000000002cf65888" not in _detect_music_fonts(char_fonts)


def test_legacy_music_glyph_filter_preserves_french_words() -> None:
    for glyph in ("œ", "œb", "œ(", "w", "U", "∑", "Œ", "Ó", "‰", "˙", "&", "?"):
        assert is_legacy_music_glyph_token(glyph)
    for word in ("cœur", "chœur", "œuvre", "Ô", "Comme", "ciel", "F", "Dm"):
        assert not is_legacy_music_glyph_token(word)


def test_uppercase_f_chord_is_not_dynamic_forte() -> None:
    assert is_dynamic_token("F") is None
    assert is_dynamic_token("P") is None
    assert not is_expression_marking("F")
    assert is_dynamic_token("f") == "f"
    assert is_dynamic_token("mf") == "mf"
    assert is_expression_marking("f")


def test_monotonize_xs_rejects_backwards_imgpos_outlier() -> None:
    from omr_engines.lyric_aligner import monotonize_xs

    raw = [1159.0, 1288.0, 1350.0, 1398.0, 1454.0, 1555.0, 907.0]
    fixed = monotonize_xs(raw)
    assert fixed[:6] == raw[:6]
    assert fixed[6] > fixed[5]
    assert all(a <= b for a, b in zip(fixed, fixed[1:]))
