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


def test_not_angka_solo_then_satb_and_verse_prefix() -> None:
    from omr_engines.not_angka.dsl import parse_dsl, parse_lyric_tokens
    from omr_engines.not_angka.ocr_opencv import _align_measure_lyrics_to_notes

    # Verse prefix "1." must merge into "Den" with NBSP and remain a single syllable
    aligned = _align_measure_lyrics_to_notes(
        [(10.0, 25.0, "1."), (30.0, 60.0, "Den"), (70.0, 95.0, "tro")],
        [45, 82],
    )
    syls = parse_lyric_tokens(aligned)
    assert [s.text for s in syls] == ["1.\u00a0Den", "tro"]

    # Solo system (m.1-2) followed by SATB system (m.3-4): A/T/B must start at m.3, not m.1
    dsl = """
Key: 1 = G
Time: 2/4

[System 1]
S: | 1 2 | 3 4 |

[System 2]
S: | 5 5 | 6 6 |
A: | 3 3 | 4 4 |
T: | 1 1 | 2 2 |
B: | 1, 1, | 5, 5, |
"""
    score = parse_dsl(dsl)
    assert len(score.measures_by_voice["S"]) == 4
    assert len(score.measures_by_voice["A"]) == 4
    assert score.measures_by_voice["A"][0] == []
    assert score.measures_by_voice["A"][1] == []
    assert len(score.measures_by_voice["A"][2]) == 2
    assert len(score.measures_by_voice["T"][2]) == 2
    assert len(score.measures_by_voice["B"][2]) == 2


def test_not_angka_beams_double_barline_and_lyric_cleanup() -> None:
    import numpy as np
    from omr_engines.not_angka.ocr_opencv import _clean_lyric_token, _prepare_system_voices_and_bars
    from omr_engines.not_angka.preprocess import VoiceBand, segment_page

    assert _clean_lyric_token("V1") == "vi"
    assert _clean_lyric_token("b1s") == "bis"
    assert _clean_lyric_token("1.") == "1."

    # 1. System 1 thin beam right above first music band must stay inside System 1 crop
    page = np.full((600, 1200), 255, dtype=np.uint8)
    # Header text at y=40..70
    page[40:70, 300:700] = 20
    # Thin horizontal beam at y=160..163 (above digits at y=175..205)
    page[160:163, 220:340] = 20
    # Music band with 3 barlines and digits at y=175..205
    for bx in (180, 460, 740, 1020):
        page[170:210, bx : bx + 3] = 20
    for dx in (230, 310, 520, 620, 800, 900):
        page[175:203, dx : dx + 14] = 20
    layout = segment_page(page, page_index=0)
    assert len(layout.systems) == 1
    assert layout.systems[0].y_start <= 158

    # 2. Double barline '||' at right end must NOT append a trailing empty measure
    crop = np.full((120, 1200), 255, dtype=np.uint8)
    crop_bin = np.zeros_like(crop)
    # First stroke at x=800, second stroke of '||' at x=812
    crop_bin[30:75, 800:804] = 255
    crop_bin[30:75, 812:816] = 255
    vb = VoiceBand(label="S", y_start=35, y_end=70, barline_xs=[100, 450, 800])
    ref = _prepare_system_voices_and_bars(crop, crop_bin, [vb], rapid_ocr=None)
    assert ref[-1] == 800


def test_not_angka_mid_score_key_modulation() -> None:
    import xml.etree.ElementTree as ET
    from omr_engines.not_angka.compiler import compile_dsl_to_musicxml
    from omr_engines.not_angka.dsl import parse_dsl

    dsl = """
Key: Do = Bes
Time: 4/4

[System 1]
S: | 1 2 3 4 |

[System 2]
Key@1: 1 = G
S: | 1 2 3 4 | 1 2 3 4 |

[System 3]
Key: 1 = Bes
S: | 1 2 3 4 |
"""
    score = parse_dsl(dsl)
    assert score.keys_by_measure == {2: "1 = G", 3: "1 = Bes"}
    xml_str, info = compile_dsl_to_musicxml(score)
    assert info["measures"] == 4
    root = ET.fromstring(xml_str)
    measures = root.findall("./part[@id='P1']/measure")
    # m.1: Bb (fifths=-2), m.2: still Bb, m.3: G (fifths=1), m.4: Bb (fifths=-2)
    assert measures[0].findtext("attributes/key/fifths") == "-2"
    assert measures[1].find("attributes/key") is None
    assert measures[2].findtext("attributes/key/fifths") == "1"
    assert measures[2].find("note/pitch/step").text == "G"
    assert measures[2].find("note/pitch/octave").text == "3"  # Bb3 (58) -> nearest G is G3 (55), not G4 (67)
    assert measures[3].findtext("attributes/key/fifths") == "-2"
    assert measures[3].find("note/pitch/step").text == "B"


def test_not_angka_slashed_accidental_detection_and_erasure() -> None:
    import cv2
    import numpy as np
    from omr_engines.not_angka.ocr_opencv import _detect_raw_slash_direction, _erase_diagonal_slash

    # Synthetic sharp '/' over a vertical '1'
    sharp_bin = np.zeros((34, 38), dtype=np.uint8)
    sharp_bin[4:30, 17:21] = 255  # vertical stem of '1'
    cv2.line(sharp_bin, (2, 31), (35, 2), 255, thickness=2)
    assert _detect_raw_slash_direction(sharp_bin) == 1
    sharp_gray = np.where(sharp_bin > 0, 20, 255).astype(np.uint8)
    cleaned_sharp = _erase_diagonal_slash(sharp_gray, sharp_bin, +1)
    assert cleaned_sharp.shape[1] < 20  # protruding slash removed, vertical stem preserved

    # Synthetic flat '\' over a digit
    flat_bin = np.zeros((34, 38), dtype=np.uint8)
    flat_bin[4:8, 10:28] = 255  # top bar of '7'
    cv2.line(flat_bin, (2, 2), (35, 31), 255, thickness=2)
    assert _detect_raw_slash_direction(flat_bin) == -1
