"""Hermetic tests for multi-part layouts (SATB+Piano/Organ, Orchestra), chords, and handwritten annotations."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET

from PIL import Image

from omr_engines.harmony_parser import build_harmony_element, parse_chord_symbol
from omr_engines.homr_geometry import MeasureBox, PageGeometry, StaffBox, extract_page_geometry
from omr_engines.spatial_reconciler import reconcile_text_into_musicxml
from omr_engines.text_ocr import TextBox, extract_text_boxes
import omr_worker


def test_parse_chord_symbol_international_solfege_and_rejects_words() -> None:
    c1 = parse_chord_symbol("Am7")
    assert c1 is not None and c1.root_step == "A" and c1.kind == "minor-seventh"

    c2 = parse_chord_symbol("F#m7b5")
    assert c2 is not None and c2.root_step == "F" and c2.root_alter == 1 and c2.kind == "half-diminished"

    c3 = parse_chord_symbol("G7/B")
    assert c3 is not None and c3.root_step == "G" and c3.kind == "dominant" and c3.bass_step == "B"

    c4 = parse_chord_symbol("BbMaj7")
    assert c4 is None  # case-sensitive Maj7 vs maj7/M7
    c4_valid = parse_chord_symbol("Bbmaj7")
    assert c4_valid is not None and c4_valid.root_alter == -1 and c4_valid.kind == "major-seventh"

    c5 = parse_chord_symbol("Sol7")
    assert c5 is not None and c5.root_step == "G" and c5.kind == "dominant"

    assert parse_chord_symbol("A") is None
    assert parse_chord_symbol("A", allow_bare_a=True) is not None
    assert parse_chord_symbol("Maria") is None
    assert parse_chord_symbol("La") is None

    el = build_harmony_element(c3)
    assert el.findtext("./root/root-step") == "G"
    assert el.findtext("kind") == "dominant"
    assert el.findtext("./bass/bass-step") == "B"


def test_satb_eclate_and_satb_piano_organ_layouts() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Voice</part-name></score-part>
    <score-part id="P2"><part-name>Voice</part-name></score-part>
    <score-part id="P3"><part-name>Voice</part-name></score-part>
  </part-list>
  <part id="P1"><measure number="1"><note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><!-- imgpos: 300, 120 --></note></measure></part>
  <part id="P2"><measure number="1"><note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><!-- imgpos: 300, 270 --></note></measure></part>
  <part id="P3">
    <measure number="1">
      <attributes><staves>2</staves></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff><!-- imgpos: 300, 420 --></note>
    </measure>
  </part>
</score-partwise>"""
    geom = PageGeometry(
        page_index=0, image_width=2400, image_height=3200,
        staffs=(
            StaffBox(0, 0, 0, 240.0, 2200.0, 100.0, 150.0, 12.0, False),
            StaffBox(1, 0, 1, 240.0, 2200.0, 250.0, 300.0, 12.0, False),
            StaffBox(2, 0, 2, 240.0, 2200.0, 400.0, 520.0, 12.0, True),
        ),
        measures=(
            MeasureBox(0, 0, 0, 240.0, 1000.0, 100.0, 150.0),
            MeasureBox(0, 1, 0, 240.0, 1000.0, 250.0, 300.0),
            MeasureBox(0, 2, 0, 240.0, 1000.0, 400.0, 520.0),
        ),
        notes=(), xml_measure_counts=(1, 1, 1),
    )
    boxes = [
        TextBox("Soprano", 60.0, 115.0, 200.0, 138.0, 1.0, "pdf"),
        TextBox("Alto", 60.0, 265.0, 160.0, 288.0, 1.0, "pdf"),
        TextBox("Orgue", 60.0, 450.0, 180.0, 475.0, 1.0, "pdf"),
        TextBox("Sanctus", 285.0, 175.0, 360.0, 195.0, 1.0, "pdf"),
        TextBox("Sanctus", 285.0, 325.0, 360.0, 345.0, 1.0, "pdf"),
        TextBox("Ped.", 285.0, 550.0, 340.0, 570.0, 1.0, "pdf"),
        TextBox("Récit", 285.0, 365.0, 340.0, 385.0, 1.0, "pdf"),
    ]
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.fromstring(xml, parser=parser)
    rep = reconcile_text_into_musicxml(root, [geom], [boxes])

    pnames = [sp.findtext("part-name") for sp in root.findall("./part-list/score-part")]
    assert pnames == ["Soprano", "Alto", "Orgue"]
    assert rep.instruments_named == 3
    assert root.findtext("./part[@id='P1']/measure[1]/note[1]/lyric/text") == "Sanctus"
    assert root.findtext("./part[@id='P2']/measure[1]/note[1]/lyric/text") == "Sanctus"
    assert root.findall("./part[@id='P3']//lyric") == []  # organ gets directions, never lyrics
    p3_words = [w.text for w in root.findall("./part[@id='P3']/measure[1]/direction/direction-type/words")]
    assert "Ped." in p3_words and "Récit" in p3_words


def test_orchestra_hidden_staves_chords_rehearsal_and_handwritten_annotations() -> None:
    st0 = SimpleNamespace(min_x=200.0, max_x=2000.0, min_y=100.0, max_y=140.0, average_unit_size=10.0, is_grandstaff=False)
    st1 = SimpleNamespace(min_x=200.0, max_x=2000.0, min_y=250.0, max_y=290.0, average_unit_size=10.0, is_grandstaff=False)
    st2 = SimpleNamespace(min_x=200.0, max_x=2000.0, min_y=500.0, max_y=540.0, average_unit_size=10.0, is_grandstaff=False)
    sys0 = SimpleNamespace(staffs=[st0, st1])
    sys1 = SimpleNamespace(staffs=[st2])
    with patch("homr.staff_parsing._assign_parts", return_value=[(0, 1), (1,)]):
        geom_hidden = extract_page_geometry(0, (800, 2200, 3), [sys0, sys1], [[], []], lambda p: p)
    assert [s.part_index for s in geom_hidden.staffs] == [0, 1, 1]

    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Violon I</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><!-- imgpos: 300, 220 --></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>2</duration><!-- imgpos: 600, 220 --></note>
    </measure>
  </part>
</score-partwise>"""
    geom = PageGeometry(
        page_index=0, image_width=2400, image_height=3200,
        staffs=(StaffBox(0, 0, 0, 240.0, 2000.0, 250.0, 290.0, 12.0, False),),
        measures=(MeasureBox(0, 0, 0, 240.0, 1000.0, 250.0, 290.0),),
        notes=(), xml_measure_counts=(1,),
    )
    boxes = [
        TextBox("[B]", 250.0, 200.0, 280.0, 220.0, 1.0, "pdf"),
        TextBox("C", 290.0, 215.0, 310.0, 235.0, 1.0, "pdf"),
        TextBox("Am7", 585.0, 215.0, 625.0, 235.0, 1.0, "pdf"),
        TextBox("pizz.", 285.0, 310.0, 330.0, 330.0, 1.0, "pdf"),
        TextBox("plus doux", 560.0, 195.0, 680.0, 215.0, 0.65, "ocr"),
    ]
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.fromstring(xml, parser=parser)
    rep = reconcile_text_into_musicxml(root, [geom], [boxes])

    assert rep.harmonies_injected == 2
    assert root.findtext("./part/measure[1]/direction/direction-type/rehearsal") == "B"
    harmonies = root.findall("./part/measure[1]/harmony")
    assert [(h.findtext("./root/root-step"), h.findtext("kind")) for h in harmonies] == [
        ("C", "major"), ("A", "minor-seventh"),
    ]
    italic_notes = [w.text for w in root.findall("./part/measure[1]/direction/direction-type/words[@font-style='italic']")]
    assert "plus doux" in italic_notes
    below_words = [w.text for w in root.findall("./part/measure[1]/direction[@placement='below']/direction-type/words")]
    assert "pizz." in below_words


def test_pdf_plus_handwritten_ocr_overlay_and_cli_flag(tmp_path: Path) -> None:
    pdf_file = tmp_path / "score.pdf"
    pdf_file.write_bytes(b"%PDF")
    img_file = tmp_path / "page.png"
    Image.new("RGB", (400, 400), "white").save(img_file)

    pdf_boxes = [TextBox("Ave", 50.0, 100.0, 90.0, 120.0, 1.0, "pdf")]
    ocr_boxes = [
        TextBox("Ave", 52.0, 102.0, 88.0, 118.0, 0.99, "ocr"),       # overlaps PDF -> deduplicated
        TextBox("Resp.", 200.0, 40.0, 260.0, 60.0, 0.62, "ocr"),     # handwritten ink -> kept
    ]
    with (
        patch("omr_engines.text_ocr._extract_pdf_text_boxes", return_value=pdf_boxes),
        patch("omr_engines.text_ocr._extract_rapidocr_text_boxes", return_value=ocr_boxes),
    ):
        merged = extract_text_boxes(img_file, pdf_file, page_index=0, include_image_ocr=True)

    assert [(b.text, b.source) for b in merged] == [("Ave", "pdf"), ("Resp.", "ocr")]
    args = omr_worker.parse_args(["in.pdf", "out", "--scan-annotations"])
    assert args.scan_annotations is True


def test_music_font_filter_and_visual_line_normalization(tmp_path: Path) -> None:
    from unittest.mock import MagicMock
    from omr_engines.text_ocr import _normalize_line_tokens

    pdf_file = tmp_path / "finale.pdf"
    pdf_file.write_bytes(b"%PDF")
    img_file = tmp_path / "p.png"
    Image.new("RGB", (200, 200), "white").save(img_file)

    # Simulate Finale stream with an unknown custom font emitting symbol glyphs
    chars = [
        ("S", (10.0, 700.0, 18.0, 712.0), "Gesta-Regular"),
        ("i", (18.5, 700.0, 22.0, 712.0), "Gesta-Regular"),
        ("œ", (30.0, 700.0, 40.0, 712.0), "ABCDEF+UnknownGlyphs"),
        ("œ", (40.0, 700.0, 50.0, 712.0), "ABCDEF+UnknownGlyphs"),
        ("#", (50.0, 700.0, 60.0, 712.0), "ABCDEF+UnknownGlyphs"),
        ("&", (60.0, 700.0, 70.0, 712.0), "ABCDEF+UnknownGlyphs"),
        ("q", (75.0, 700.0, 82.0, 712.0), "EngraverTextT"),
    ]
    mock_tp = MagicMock()
    mock_tp.raw = object()
    mock_tp.count_chars.return_value = len(chars)
    mock_tp.get_text_range.side_effect = lambda i, _: chars[i][0]
    mock_tp.get_charbox.side_effect = lambda i: chars[i][1]
    mock_page = MagicMock()
    mock_page.get_size.return_value = (595.0, 842.0)
    mock_page.get_textpage.return_value = mock_tp
    mock_doc = MagicMock()
    mock_doc.__len__.return_value = 1
    mock_doc.__getitem__.return_value = mock_page

    with (
        patch("pypdfium2.PdfDocument", return_value=mock_doc),
        patch("omr_engines.text_ocr._get_char_font_lower", side_effect=lambda _tp, i, _b, _f: chars[i][2].lower()),
    ):
        boxes = extract_text_boxes(img_file, pdf_file, page_index=0, dpi=72)
    assert [b.text for b in boxes] == ["Si"]

    # Out-of-order stream: '-' and ''il' appear after 'bé'/'tom' in stream order
    norm = _normalize_line_tokens([
        TextBox("tom", 100.0, 200.0, 140.0, 220.0, 1.0, "pdf"),
        TextBox("bé", 160.0, 200.0, 190.0, 220.0, 1.0, "pdf"),
        TextBox("-", 145.0, 205.0, 152.0, 212.0, 1.0, "pdf"),
        TextBox("s", 220.0, 200.0, 230.0, 220.0, 1.0, "pdf"),
        TextBox("'il", 232.0, 200.0, 250.0, 220.0, 1.0, "pdf"),
    ])
    assert [b.text for b in norm] == ["tom-", "bé", "s'il"]


def test_hyphenated_syllable_not_chord_excess_syllables_aligned_and_footer_grouped() -> None:
    from omr_engines.spatial_reconciler import _align_monotonic

    assert parse_chord_symbol("A-") is None
    assert parse_chord_symbol("A-7") is not None
    assert parse_chord_symbol("Am") is not None

    # Excess syllables (> note count) still align all available notes monotonically
    notes = [ET.Element("note"), ET.Element("note")]
    syls = [
        TextBox("Si", 100.0, 200.0, 130.0, 220.0, 1.0, "pdf"),
        TextBox("le", 200.0, 200.0, 230.0, 220.0, 1.0, "pdf"),
        TextBox("grain", 300.0, 200.0, 350.0, 220.0, 1.0, "pdf"),
    ]
    pairs = _align_monotonic(syls, notes, [105.0, 320.0])
    assert [b.text for _, b in pairs] == ["Si", "grain"]

    # Multi-word copyright line stays together in <credit-type>rights</credit-type>
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
  <part id="P1"><measure number="1"><note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><!-- imgpos: 300, 120 --></note></measure></part>
</score-partwise>"""
    geom = PageGeometry(
        page_index=0, image_width=2400, image_height=3200,
        staffs=(StaffBox(0, 0, 0, 240.0, 2200.0, 100.0, 150.0, 12.0, False),),
        measures=(MeasureBox(0, 0, 0, 240.0, 1000.0, 100.0, 150.0),),
        notes=(), xml_measure_counts=(1,),
    )
    boxes = [
        TextBox("©Tous", 800.0, 220.0, 880.0, 240.0, 1.0, "pdf"),
        TextBox("droits", 890.0, 220.0, 960.0, 240.0, 1.0, "pdf"),
        TextBox("réservés", 970.0, 220.0, 1080.0, 240.0, 1.0, "pdf"),
    ]
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.fromstring(xml, parser=parser)
    reconcile_text_into_musicxml(root, [geom], [boxes])
    assert root.findall(".//lyric") == []
    rights = [c.findtext("credit-words") for c in root.findall("credit") if c.findtext("credit-type") == "rights"]
    assert rights == ["©Tous droits réservés"]


def test_smufl_and_legacy_dynamics_decoded_and_placed_at_closest_note(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    pdf_file = tmp_path / "dyn.pdf"
    pdf_file.write_bytes(b"%PDF")
    img_file = tmp_path / "dyn.png"
    Image.new("RGB", (400, 400), "white").save(img_file)

    chars = [
        ("\ue520", (20.0, 600.0, 30.0, 612.0), "Leland"),
        ("π", (50.0, 600.0, 62.0, 612.0), "Maestro"),
        ("F", (90.0, 600.0, 102.0, 612.0), "Maestro"),
        ("f", (140.0, 600.0, 150.0, 612.0), "Maestro"),
    ]
    mock_tp = MagicMock()
    mock_tp.raw = object()
    mock_tp.count_chars.return_value = len(chars)
    mock_tp.get_text_range.side_effect = lambda i, _: chars[i][0]
    mock_tp.get_charbox.side_effect = lambda i: chars[i][1]
    mock_page = MagicMock()
    mock_page.get_size.return_value = (595.0, 842.0)
    mock_page.get_textpage.return_value = mock_tp
    mock_doc = MagicMock()
    mock_doc.__len__.return_value = 1
    mock_doc.__getitem__.return_value = mock_page

    with (
        patch("pypdfium2.PdfDocument", return_value=mock_doc),
        patch("omr_engines.text_ocr._get_char_font_lower", side_effect=lambda _tp, i, _b, _f: chars[i][2].lower()),
    ):
        decoded = extract_text_boxes(img_file, pdf_file, page_index=0, dpi=72)
    assert [b.text for b in decoded] == ["p", "pp", "mf", "f"]

    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
  <part id="P1"><measure number="1">
    <note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><!-- imgpos: 300, 120 --></note>
    <note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><!-- imgpos: 700, 120 --></note>
  </measure></part>
</score-partwise>"""
    geom = PageGeometry(
        page_index=0, image_width=1000, image_height=1000,
        staffs=(StaffBox(0, 0, 0, 200.0, 900.0, 100.0, 140.0, 10.0),),
        measures=(MeasureBox(0, 0, 0, 200.0, 900.0, 100.0, 140.0),),
        notes=(), xml_measure_counts=(1,),
    )
    dyn_boxes = [
        TextBox("pp", 295.0, 165.0, 315.0, 185.0, 1.0, "pdf"),
        TextBox("mf", 695.0, 165.0, 725.0, 185.0, 1.0, "pdf"),
    ]
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.fromstring(xml, parser=parser)
    reconcile_text_into_musicxml(root, [geom], [dyn_boxes])

    children = list(root.find("./part/measure[1]"))
    tags = [c.tag for c in children]
    assert tags == ["direction", "note", "direction", "note"]
    assert children[0].find("./direction-type/dynamics/pp") is not None
    assert children[0].get("placement") == "below"
    assert children[2].find("./direction-type/dynamics/mf") is not None
