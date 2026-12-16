"""Tests for the NotAngkaEngine OMR backend."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from omr_engines.not_angka.compiler import compile_dsl_to_musicxml
from omr_engines.not_angka.dsl import parse_dsl
from omr_engines.not_angka.music_theory import not_angka_to_pitch, parse_key_signature
from omr_engines.registry import get_engine, list_engines

SAMPLE_SCAN = Path("/Users/lucabankofski/Documents_local/plugin-numerical-notes/docs/images/example_after_not_angka.png")


def test_not_angka_registered() -> None:
    assert "not_angka" in list_engines()
    engine = get_engine("not_angka")
    assert engine.name == "not_angka"
    assert engine.is_available() is True


def test_not_angka_pitch_and_short_satb_compiler() -> None:
    key = parse_key_signature("1 = G")
    assert key.fifths == 1
    assert not_angka_to_pitch(1, 0, 0, key, "S").midi == 67
    assert not_angka_to_pitch(1, 0, -1, key, "B").midi == 43

    dsl = (
        "Title: Ave Maria\nKey: 1 = G\nTime: 4/4\nTempo: 80\n"
        "S: | 1 . _2 3_ 4 |\n"
        "A: | 5, . _5, 5,_ 6, |\n"
        "T: | 3 . _3 3_ 1 |\n"
        "B: | 1, . . 1, |\n"
        "L: | A - ve Ma |\n"
    )
    xml_str, report = compile_dsl_to_musicxml(parse_dsl(dsl), layout="short_satb")
    assert report["fifths"] == 1
    assert report["warnings"] == []
    root = ET.fromstring(xml_str)
    assert [p.get("id") for p in root.findall("part")] == ["P1", "P2"]


def test_not_angka_engine_end_to_end_on_sample(tmp_path: Path) -> None:
    if not SAMPLE_SCAN.exists():
        return
    engine = get_engine("not_angka")
    out_xml = tmp_path / "ave_maria.musicxml"
    res = engine.run([SAMPLE_SCAN], tmp_path, out_xml, source_input=SAMPLE_SCAN)
    assert res.engine == "not_angka"
    assert res.pages_processed == 1
    assert out_xml.exists()
    root = ET.fromstring(out_xml.read_text(encoding="utf-8"))
    assert [p.get("id") for p in root.findall("part")] == ["P1", "P2"]
    assert root.findtext("./part[1]/measure[1]/attributes/key/fifths") == "1"


def test_not_angka_accented_key_and_generic_voice_labels() -> None:
    key = parse_key_signature("Dó = F")
    assert key.fifths == -1
    assert key.canonical_key == "1 = F"

    dsl = "Key: Dó = F\nTime: 2/4\nV1: | 1 2 |\nV2: | 5, 5, |\n"
    score = parse_dsl(dsl)
    assert len(score.measures_by_voice["S"]) == 1
    assert len(score.measures_by_voice["A"]) == 1
    xml_str, report = compile_dsl_to_musicxml(score, layout="short_satb")
    assert report["fifths"] == -1
    assert "<score-partwise" in xml_str


def test_not_angka_strips_page_border_frame() -> None:
    import cv2
    import numpy as np
    from omr_engines.not_angka.preprocess import _strip_borders_and_graphics

    img = np.zeros((1000, 800), dtype=np.uint8)
    # Outer border frame
    cv2.rectangle(img, (20, 20), (780, 980), 255, thickness=4)
    # Small digit stroke inside page
    cv2.rectangle(img, (200, 300), (215, 330), 255, thickness=-1)

    clean, _mask, _dividers = _strip_borders_and_graphics(img)
    assert int(np.count_nonzero(clean[200:800, 15:28])) == 0
    assert int(np.count_nonzero(clean[300:330, 200:215])) > 0


def test_not_angka_staggered_multi_voice_lyrics() -> None:
    from omr_engines.not_angka.compiler import compile_dsl_to_musicxml
    from omr_engines.not_angka.dsl import parse_dsl

    dsl = """
Title: Staggered Test
Key: 1 = C
Time: 2/4

[System 1]
S: | 1 2 | 3 4 |
T: | 1 2 | 3 4 |
L: | To − | mai, Se – |

[System 2]
S: | 5 5 | 6 6 |
T: | 0 0 | 5 5 |
L: | Al-le | lu-ia |
LT: |  | Al-le |
"""
    score = parse_dsl(dsl)
    assert len(score.lyrics_shared[1]) == 4
    assert len(score.lyrics_by_voice["T"][1]) == 4
    # System 1 (m.1-2) must have empty LT chunks; System 2 m.4 (idx 3) has "Al", "le"
    assert score.lyrics_by_voice["T"][1][0] == []
    assert score.lyrics_by_voice["T"][1][1] == []
    assert score.lyrics_by_voice["T"][1][2] == []
    assert [s.text for s in score.lyrics_by_voice["T"][1][3]] == ["Al", "le"]
    # Trailing minus/dash must not become a standalone "-" syllable
    assert [s.text for s in score.lyrics_shared[1][0]] == ["To"]
    assert [s.text for s in score.lyrics_shared[1][1]] == ["mai,", "Se"]

    xml_str, _report = compile_dsl_to_musicxml(score, layout="short_satb")
    p1_xml, p2_xml = xml_str.split('<part id="P2">')
    assert p1_xml.count("<lyric") >= 6
    assert p2_xml.count("<lyric") == 2
    assert "<text>Al</text>" in p2_xml
    assert "<text>le</text>" in p2_xml


def test_not_angka_lyric_x_alignment_and_syllabifier() -> None:
    from omr_engines.not_angka.ocr_opencv import (
        _align_measure_lyrics_to_notes,
        _clean_lyric_token,
        _syllabify_romance_word,
    )

    assert _clean_lyric_token("b1s") == "bis"
    assert _syllabify_romance_word("Dona") == ["Do", "na"]
    assert _syllabify_romance_word("nobis") == ["no", "bis"]
    assert _syllabify_romance_word("pacem") == ["pa", "cem"]

    # Unhyphenated "Dona nobis" across 4 notes expands to 4 syllables
    res_unhyph = _align_measure_lyrics_to_notes(
        [(100.0, 180.0, "Dona"), (190.0, 270.0, "nobis")],
        [120, 160, 210, 250],
    )
    assert res_unhyph == "Do-na no-bis"

    # Melisma: "do" at x=100 and "na" at x=250 over 4 notes -> skips notes 2 and 3
    res_melisma = _align_measure_lyrics_to_notes(
        [(90.0, 115.0, "do"), (240.0, 265.0, "na")],
        [100, 150, 200, 250],
    )
    assert res_melisma == "do ~ ~ na"


def test_not_angka_watermark_suppression() -> None:
    import numpy as np
    from omr_engines.not_angka.preprocess import _suppress_watermark_and_decorative_border

    img = np.full((600, 500), 255, dtype=np.uint8)
    # Grey watermark across center (intensity 180)
    img[150:450, 100:400] = 180
    # Dark ink note digit (intensity 20)
    img[200:230, 200:220] = 20

    cleaned = _suppress_watermark_and_decorative_border(img, ink_cutoff=130)
    assert int(cleaned[160, 160]) == 255
    assert int(cleaned[210, 210]) == 20
