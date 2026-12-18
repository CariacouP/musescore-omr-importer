"""Hermetic unit tests for scan-robust Not Angka helpers (no OCR inference or network)."""

from __future__ import annotations

import cv2
import numpy as np

from omr_engines.not_angka.barlines import (
    detect_band_barlines,
    detect_slash_barlines,
    detect_vertical_barlines_tolerant,
    split_tall_band_by_valleys,
)
from omr_engines.not_angka.ocr_opencv import _clean_lyric_token
from omr_engines.not_angka.preprocess import VoiceBand, _consensus_barlines
from omr_engines.not_angka.row_classifier import is_digit_dominated_text, parse_voice_label_token
from omr_engines.not_angka.scan_cleanup import (
    detect_dashed_dividers,
    looks_like_music_or_text_block,
    normalize_page_width,
    strip_edge_binding,
)
from omr_engines.not_angka.score_repair import (
    MeasureHit,
    format_hits_to_measure_str,
    repair_measure_hits,
    repair_voice_octave_outliers,
)


def test_normalize_page_width_bounds() -> None:
    huge = np.full((11000, 8000), 255, dtype=np.uint8)
    out_huge = normalize_page_width(huge)
    assert out_huge.shape[1] == 2480

    tiny = np.full((1000, 800), 255, dtype=np.uint8)
    out_tiny = normalize_page_width(tiny)
    assert out_tiny.shape[1] == 1600

    ok = np.full((3000, 2200), 255, dtype=np.uint8)
    assert normalize_page_width(ok).shape[1] == 2200


def test_strip_edge_binding_preserves_music() -> None:
    binary = np.zeros((1000, 1000), dtype=np.uint8)
    mask = np.zeros_like(binary)
    # 12 spiral coils along left edge (x=4..28)
    for y in range(60, 900, 70):
        cv2.rectangle(binary, (4, y), (26, y + 18), 255, -1)
    # Music note digit in interior
    cv2.rectangle(binary, (300, 300), (318, 336), 255, -1)

    strip_edge_binding(binary, mask)
    assert int(np.count_nonzero(binary[:, :30])) == 0
    assert int(np.count_nonzero(binary[300:336, 300:318])) > 0


def test_looks_like_music_or_text_block() -> None:
    # Solid dark logo -> NOT text/music
    logo = np.zeros((180, 180), dtype=np.uint8)
    cv2.circle(logo, (90, 90), 80, 255, -1)
    assert looks_like_music_or_text_block(logo) is False

    # 3 stacked lyric rows with whitespace valleys -> IS text/music
    lyrics = np.zeros((180, 600), dtype=np.uint8)
    for y0 in (15, 75, 135):
        for x0 in range(20, 560, 36):
            cv2.rectangle(lyrics, (x0, y0), (x0 + 18, y0 + 26), 255, -1)
    assert looks_like_music_or_text_block(lyrics) is True


def test_detect_dashed_dividers() -> None:
    binary = np.zeros((800, 1000), dtype=np.uint8)
    for x in range(100, 900, 18):
        cv2.line(binary, (x, 400), (x + 10, 400), 255, 2)
    divs = detect_dashed_dividers(binary, [])
    assert any(abs(y - 400) <= 4 for y in divs)


def test_split_tall_band_by_valleys() -> None:
    proj = np.zeros((200, 600), dtype=np.uint8)
    proj[20:65, 50:550] = 255
    proj[115:160, 50:550] = 255
    # Thin noisy bridge
    proj[65:115, 200:202] = 255
    parts = split_tall_band_by_valleys(proj, 20, 160, max_band_h=85)
    assert len(parts) == 2
    assert parts[0][1] <= 90 and parts[1][0] >= 90


def test_tilted_pipe_and_slash_barlines() -> None:
    # Slightly tilted '|' barline (dx=3 over dy=44)
    pipe_band = np.zeros((56, 800), dtype=np.uint8)
    for x in (150, 400, 650):
        cv2.line(pipe_band, (x, 4), (x + 3, 50), 255, 2)
    xs_pipe = detect_vertical_barlines_tolerant(pipe_band)
    assert len(xs_pipe) == 3

    # Typewriter '/' slash barlines + a '7'-like glyph that must be ignored
    slash_band = np.zeros((56, 800), dtype=np.uint8)
    for x in (150, 400, 650):
        cv2.line(slash_band, (x - 8, 48), (x + 8, 8), 255, 2)
    # Draw '7' at x=280 (horizontal top bar + diagonal)
    cv2.line(slash_band, (270, 12), (292, 12), 255, 3)
    cv2.line(slash_band, (290, 12), (276, 44), 255, 3)
    xs_slash, kind = detect_band_barlines(slash_band, allow_slash=True)
    assert kind == "slash"
    assert len(xs_slash) == 3
    assert all(abs(x - 280) > 30 for x in xs_slash)
    assert len(detect_slash_barlines(slash_band)) == 3


def test_voice_label_and_digit_dominated_text() -> None:
    assert parse_voice_label_token("S+A") == "S"
    assert parse_voice_label_token("S.") == "S"
    assert parse_voice_label_token("TB.") == "T"
    assert parse_voice_label_token("TR.") == "S"
    assert parse_voice_label_token("B:") == "B"
    assert is_digit_dominated_text("S. 3 3 2 3 5 | 5 . 4 3 1 |") is True
    assert is_digit_dominated_text("1. Ah vin-de to-dos a por-fi-a") is False
    assert _clean_lyric_token("Glo学题") == "Glo"
    assert _clean_lyric_token("-----") == ""


def test_consensus_barlines_gap_promotion() -> None:
    # 4 voices agree on 100, 500, 1300; only 2 voices agree on 900 (wide gap -> promote)
    # and 2 voices falsely align at 300 (normal 400px gap -> reject)
    vbs = [
        VoiceBand(0, 40, "S", [100, 300, 500, 900, 1300]),
        VoiceBand(50, 90, "A", [100, 302, 500, 898, 1300]),
        VoiceBand(100, 140, "T", [100, 500, 1300]),
        VoiceBand(150, 190, "B", [100, 500, 1300]),
    ]
    bars = _consensus_barlines(vbs)
    assert len(bars) == 4
    assert all(abs(b - 300) > 30 for b in bars)
    assert any(abs(b - 900) <= 5 for b in bars)


def test_repair_measure_hits_and_octave_outliers() -> None:
    # 4/4 measure with spurious barline-edge '1', stray edge dot, and missed beam pair matching peer beam
    hits = [
        MeasureHit(108, 105, 111, "note", digit=1),  # spurious barline-edge '1'
        MeasureHit(160, 152, 168, "note", digit=3),
        MeasureHit(230, 222, 238, "note", digit=3),
        MeasureHit(252, 244, 260, "note", digit=2),  # missed beam pair with 230
        MeasureHit(340, 332, 348, "note", digit=5),
        MeasureHit(420, 412, 428, "rest"),
        MeasureHit(494, 492, 496, "dot"),  # spurious right-edge dot
    ]
    repaired, log = repair_measure_hits(
        hits, bar_left=100, bar_right=500, target_beats=4.0, peer_beams=[(225, 262)]
    )
    assert "drop_barline_edge_1" in log
    assert "drop_stray_dot" in log
    assert "recover_missed_beam_pair" in log
    assert format_hits_to_measure_str(repaired) == "3_3 2_5 0"

    # Octave outlier: isolated 5' surrounded by 1, and 2,
    seq = [[
        MeasureHit(10, 5, 15, "note", digit=1, oct=-1),
        MeasureHit(40, 35, 45, "note", digit=5, oct=1),
        MeasureHit(70, 65, 75, "note", digit=2, oct=-1),
    ]]
    assert repair_voice_octave_outliers(seq) == 1
    assert seq[0][1].oct == 0
