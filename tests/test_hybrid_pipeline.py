"""Hermetic unit tests for hybrid geometry, OCR, spatial reconciliation, and verification."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import xml.etree.ElementTree as ET

from PIL import Image

from omr_engines.homr_engine import HomrEngine
from omr_engines.homr_geometry import (
    MeasureBox,
    NoteAnchor,
    PageGeometry,
    StaffBox,
    extract_page_geometry,
)
from omr_engines.musicxml_postprocess import run_hybrid_postprocess
from omr_engines.score_verifier import verify_and_repair_score
from omr_engines.spatial_reconciler import reconcile_text_into_musicxml
from omr_engines.text_ocr import TextBox, extract_text_boxes
import omr_worker

SAMPLE_SCORE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Soprano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration><notations><slur type="start"/></notations></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><notations><slur type="stop"/></notations></note>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>2</duration><tie type="start"/></note>
    </measure>
    <measure number="2">
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><tie type="stop"/></note>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration></note>
    </measure>
  </part>
</score-partwise>
"""


def test_extract_page_geometry_maps_staffs_measures_and_notes() -> None:
    staff = SimpleNamespace(min_x=50.0, max_x=450.0, min_y=100.0, max_y=140.0, average_unit_size=10.0)
    multi = SimpleNamespace(staffs=[staff])
    syms = [
        SimpleNamespace(rhythm="note_4", slur="", articulation="", image_coordinates=(160.0, 240.0)),
        SimpleNamespace(rhythm="note_4", slur="slur_start", articulation="", image_coordinates=(280.0, 230.0)),
        SimpleNamespace(rhythm="barline_single", slur="", articulation="", image_coordinates=(440.0, 240.0)),
        SimpleNamespace(rhythm="note_2", slur="", articulation="", image_coordinates=(560.0, 220.0)),
    ]
    geom = extract_page_geometry(
        page_index=0,
        image_shape=(600, 500, 3),
        multi_staffs=[multi],
        result_staffs=[syms],
        to_input_image=lambda pt: (pt[0] * 2.0, pt[1] * 2.0),
        title="Ave Maria",
    )
    assert geom.title == "Ave Maria"
    assert len(geom.staffs) == 1
    assert geom.staffs[0].min_x == 100.0 and geom.staffs[0].max_y == 280.0
    assert len(geom.measures) == 2
    assert geom.measures[0].x1 == 440.0
    assert len(geom.notes) == 3
    assert geom.notes[0].x == 160.0 and geom.notes[2].measure_index == 1


def test_extract_text_boxes_from_digital_pdf_filters_pua(tmp_path: Path) -> None:
    pdf_file = tmp_path / "score.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")
    img_file = tmp_path / "page.png"
    Image.new("RGB", (400, 400), "white").save(img_file)

    chars = [
        ("A", (10.0, 700.0, 18.0, 712.0)),
        ("v", (18.5, 700.0, 25.0, 712.0)),
        ("e", (25.5, 700.0, 32.0, 712.0)),
        ("-", (32.5, 700.0, 36.0, 712.0)),
        ("\ue0a4", (40.0, 700.0, 48.0, 712.0)),  # SMuFL PUA glyph must be skipped
        (" ", (49.0, 700.0, 52.0, 712.0)),
        ("Ma", (60.0, 700.0, 75.0, 712.0)),
    ]
    flat = [(ch, box) for token, box in chars for ch in ([token] if len(token) == 1 else list(token))]

    mock_tp = MagicMock()
    mock_tp.count_chars.return_value = len(flat)
    mock_tp.get_text_range.side_effect = lambda i, _: flat[i][0]
    mock_tp.get_charbox.side_effect = lambda i: flat[i][1]
    mock_page = MagicMock()
    mock_page.get_size.return_value = (595.0, 842.0)
    mock_page.get_textpage.return_value = mock_tp
    mock_doc = MagicMock()
    mock_doc.__len__.return_value = 1
    mock_doc.__getitem__.return_value = mock_page

    with patch("pypdfium2.PdfDocument", return_value=mock_doc):
        boxes = extract_text_boxes(img_file, pdf_file, page_index=0, dpi=72)

    assert [b.text for b in boxes] == ["Ave-", "Ma"]
    assert all(b.source == "pdf" for b in boxes)
    assert boxes[0].y0 < boxes[0].y1


def test_extract_text_boxes_rapidocr_scan_with_staff_bands(tmp_path: Path) -> None:
    img_file = tmp_path / "scan.png"
    Image.new("RGB", (600, 800), "white").save(img_file)
    geom = PageGeometry(
        page_index=0, image_width=600, image_height=800,
        staffs=(StaffBox(0, 0, 0, 40.0, 560.0, 200.0, 260.0, 12.0),),
        measures=(), notes=(),
    )
    fake_out = SimpleNamespace(
        boxes=[[[50, 20], [180, 20], [180, 45], [50, 45]]],
        txts=("Ma-ri-a",),
        scores=(0.94,),
    )
    fake_ocr = MagicMock(return_value=fake_out)
    with patch("omr_engines.text_ocr._get_ocr_engine", return_value=fake_ocr):
        boxes = extract_text_boxes(img_file, source_pdf=None, page_index=0, geometry=geom)

    texts = [b.text for b in boxes]
    assert "Ma-" in texts and "ri-" in texts and "a" in texts
    assert all(b.source == "ocr" for b in boxes)


def test_reconcile_text_into_musicxml_injects_header_directions_and_multi_verse_lyrics() -> None:
    root = ET.fromstring(SAMPLE_SCORE_XML)
    geom = PageGeometry(
        page_index=0, image_width=1000, image_height=1000,
        staffs=(StaffBox(0, 0, 0, 50.0, 900.0, 200.0, 260.0, 12.0),),
        measures=(
            MeasureBox(0, 0, 0, 50.0, 500.0, 200.0, 260.0),
            MeasureBox(1, 0, 0, 500.0, 900.0, 200.0, 260.0),
        ),
        notes=(
            NoteAnchor(120.0, 230.0, 0, 0, 0, False, False),
            NoteAnchor(240.0, 230.0, 0, 0, 1, False, False),
            NoteAnchor(340.0, 230.0, 0, 0, 2, False, True),   # slurred continuation
            NoteAnchor(440.0, 230.0, 0, 0, 3, False, False),
            NoteAnchor(580.0, 230.0, 1, 0, 0, True, False),   # tied stop
            NoteAnchor(750.0, 230.0, 1, 0, 1, False, False),
        ),
    )
    boxes = [
        TextBox("Ave", 300.0, 40.0, 360.0, 70.0, 1.0, "pdf"),
        TextBox("Maria", 370.0, 40.0, 460.0, 70.0, 1.0, "pdf"),
        TextBox("Composer", 700.0, 90.0, 820.0, 115.0, 1.0, "pdf"),
        TextBox("Andante", 90.0, 165.0, 170.0, 185.0, 1.0, "pdf"),
        # Verse 1 under measure 1 (3 attacked notes) + measure 2 (1 attacked note)
        TextBox("Ma-", 100.0, 290.0, 140.0, 310.0, 1.0, "pdf"),
        TextBox("ri-", 220.0, 290.0, 260.0, 310.0, 1.0, "pdf"),
        TextBox("a", 425.0, 290.0, 455.0, 310.0, 1.0, "pdf"),
        TextBox("gra-", 735.0, 290.0, 775.0, 310.0, 1.0, "pdf"),
        # Verse 2 stacked lower
        TextBox("Ky-", 100.0, 330.0, 140.0, 350.0, 1.0, "pdf"),
        TextBox("ri-", 220.0, 330.0, 260.0, 350.0, 1.0, "pdf"),
        TextBox("e", 425.0, 330.0, 455.0, 350.0, 1.0, "pdf"),
    ]
    report = reconcile_text_into_musicxml(root, [geom], [boxes])
    assert report.credits_injected >= 2
    assert report.directions_injected >= 1
    assert report.lyrics_injected == 7
    assert root.findtext("./work/work-title") == "Ave Maria"
    words = [w.text for w in root.findall(".//direction/direction-type/words")]
    assert "Andante" in words
    m1_notes = root.findall("./part/measure[1]/note")
    assert m1_notes[2].findall("lyric") == []  # slurred note skipped
    assert [(l.get("number"), l.findtext("syllabic"), l.findtext("text")) for l in m1_notes[0].findall("lyric")] == [
        ("1", "begin", "Ma"), ("2", "begin", "Ky"),
    ]
    m2_notes = root.findall("./part/measure[2]/note")
    assert m2_notes[0].findall("lyric") == []  # tied stop skipped
    assert m2_notes[1].findtext("./lyric/text") == "gra"


def test_verify_and_repair_score_fixes_rhythm_lyrics_lexicon_and_marks_uncertain() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <score-partwise version="4.0">
      <part-list><score-part id="P1"><part-name>S</part-name></score-part></part-list>
      <part id="P1">
        <measure number="1">
          <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
          <note><duration>2</duration><lyric number="1"><syllabic>begin</syllabic><text>Ma</text></lyric></note>
          <note><duration>1</duration><lyric number="1"><syllabic>end</syllabic><text>ri-a</text></lyric></note>
          <note><duration>1</duration></note>
        </measure>
        <measure number="2">
          <note><duration>2</duration><lyric number="1"><syllabic>begin</syllabic><text>Al</text></lyric></note>
          <note><duration>1</duration><lyric number="1"><syllabic>middle</syllabic><text>le</text></lyric></note>
          <note><duration>1</duration><lyric number="1"><syllabic>middle</syllabic><text>lu</text></lyric></note>
          <note><duration>1</duration><lyric number="1"><syllabic>end</syllabic><text>ya</text></lyric></note>
        </measure>
      </part>
    </score-partwise>"""
    root = ET.fromstring(xml)
    report = verify_and_repair_score(root, vocabulary={"Alleluia"}, mark_uncertain=True)
    assert report.lyric_adjustments == 1  # "ri-a" split across note 2 & 3
    assert report.rhythm_issues == 1      # measure 2 has 5 beats in 4/4
    assert report.lexical_fixes >= 1      # "Alleluya" -> "Alleluia"
    assert report.uncertain_marks == 1
    m2_words = [w.text for w in root.findall("./part/measure[2]/direction/direction-type/words")]
    assert any(w and w.startswith("@check:") and "rhythm" in w for w in m2_words)


def test_worker_cli_flags_and_homr_direct_passthrough(tmp_path: Path) -> None:
    args = omr_worker.parse_args(["in.pdf", "out", "--no-ocr-text", "--mark-uncertain"])
    assert args.no_ocr_text is True and args.mark_uncertain is True

    img = tmp_path / "p1.png"
    Image.new("RGB", (100, 100), "white").save(img)
    out_xml = tmp_path / "out.musicxml"
    fake_geom = PageGeometry(0, 100, 100, (), (), ())

    def fake_direct(images: list[Path], work_dir: Path, out: Path) -> tuple[Path, list[PageGeometry]]:
        out.write_text(SAMPLE_SCORE_XML, encoding="utf-8")
        return out, [fake_geom]

    with patch("omr_engines.homr_engine.run_homr_direct", side_effect=fake_direct):
        res = HomrEngine().run([img], tmp_path, out_xml)
    assert res.geometries == (fake_geom,)

    job = tmp_path / "job.json"
    job.write_text(json.dumps({"input_file": str(img), "output_dir": str(tmp_path / "o"), "ocr_text": False, "mark_uncertain": True}), encoding="utf-8")
    with patch("omr_worker.run_omr_pipeline", return_value=out_xml) as mock_run:
        rc = omr_worker.main(["--job-file", str(job)])
    assert rc == 0
    assert mock_run.call_args.kwargs["ocr_text"] is False
    assert mock_run.call_args.kwargs["mark_uncertain"] is True

    # Ensure run_hybrid_postprocess writes valid XML when called directly
    run_hybrid_postprocess(out_xml, [img], [fake_geom], ocr_text=False, refine_lyrics=False, mark_uncertain=False)
    assert ET.parse(out_xml).getroot().tag == "score-partwise"


def test_reconcile_satb_multivoice_imgpos_and_credits(tmp_path: Path) -> None:
    xml_path = tmp_path / "satb.musicxml"
    xml_path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>SA</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><!-- imgpos: 300, 500 --></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><!-- imgpos: 500, 500 --></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice><!-- imgpos: 300, 520 --></note>
    </measure>
  </part>
</score-partwise>""",
        encoding="utf-8",
    )
    geom = PageGeometry(
        page_index=0, image_width=2400, image_height=3200,
        staffs=(StaffBox(0, 0, 0, 250.0, 2200.0, 460.0, 540.0, 15.0),),
        measures=(MeasureBox(0, 0, 0, 250.0, 900.0, 460.0, 540.0),),
        notes=(), xml_measure_counts=(1,),
    )
    boxes = [
        TextBox("Ave", 900.0, 180.0, 1020.0, 240.0, 1.0, "pdf"),
        TextBox("Maria", 1040.0, 180.0, 1220.0, 240.0, 1.0, "pdf"),
        TextBox(",", 1225.0, 225.0, 1238.0, 250.0, 1.0, "pdf"),
        TextBox("gratia", 1255.0, 195.0, 1420.0, 252.0, 1.0, "pdf"),
        TextBox("Luca", 1900.0, 320.0, 2000.0, 350.0, 1.0, "pdf"),
        TextBox("=", 400.0, 410.0, 420.0, 430.0, 1.0, "pdf"),
        TextBox("80", 430.0, 410.0, 470.0, 430.0, 1.0, "pdf"),
        TextBox("5", 160.0, 410.0, 180.0, 430.0, 1.0, "pdf"),
        TextBox("S", 210.0, 470.0, 230.0, 495.0, 1.0, "pdf"),
        TextBox("A-", 290.0, 620.0, 320.0, 645.0, 1.0, "pdf"),
        TextBox("ve", 485.0, 620.0, 520.0, 645.0, 1.0, "pdf"),
    ]
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.parse(xml_path, parser=parser).getroot()
    rep = reconcile_text_into_musicxml(root, [geom], [boxes])
    ver = verify_and_repair_score(root, mark_uncertain=True)

    assert root.findtext("./work/work-title") == "Ave Maria, gratia"
    credits = {c.findtext("credit-type"): c.findtext("credit-words") for c in root.findall("credit")}
    assert credits.get("title") == "Ave Maria, gratia"
    assert credits.get("composer") == "Luca"
    assert rep.lyrics_injected == 2
    assert ver.lyric_issues == 0 and ver.uncertain_marks == 0
    notes = root.findall("./part/measure[1]/note")
    assert notes[0].findtext("./lyric/text") == "A"
    assert notes[1].findtext("./lyric/text") == "ve"
    assert notes[2].findall("lyric") == []  # voice 2 untouched


def test_refine_lyrics_exact_only_preserves_pdf_syllables() -> None:
    from omr_engines.musicxml_postprocess import refine_lyrics_in_tree

    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <score-partwise version="4.0">
      <part id="P1"><measure number="1">
        <note><lyric number="1"><syllabic>single</syllabic><text>A</text></lyric></note>
        <note><lyric number="1"><syllabic>single</syllabic><text>ve</text></lyric></note>
        <note><lyric number="1"><syllabic>single</syllabic><text>O</text></lyric></note>
        <note><lyric number="1"><syllabic>single</syllabic><text>rasnee</text></lyric></note>
        <note><lyric number="1"><syllabic>single</syllabic><text>li</text></lyric></note>
        <note><lyric number="1"><syllabic>single</syllabic><text>u</text></lyric></note>
        <note><lyric number="1"><syllabic>single</syllabic><text>i</text></lyric></note>
      </measure></part>
    </score-partwise>"""
    root = ET.fromstring(xml)
    hyphens, typos = refine_lyrics_in_tree(root, {"Ave", "rasnee", "liu"}, exact_only=True)
    lyrs = [(l.findtext("syllabic"), l.findtext("text")) for l in root.iter("lyric")]
    assert hyphens == 4 and typos == 0
    assert lyrs[:2] == [("begin", "A"), ("end", "ve")]
    assert lyrs[4:6] == [("begin", "li"), ("end", "u")]
    assert [t for _, t in lyrs[2:]] == ["O", "rasnee", "li", "u", "i"]


def test_lyric_aligner_monotonize_dp_and_verse_clustering() -> None:
    from omr_engines.lyric_aligner import align_lyrics_dp, cluster_verse_rows, monotonize_xs

    # 1. PAVA produces non-decreasing coordinates preserving length
    mono = monotonize_xs([823.0, 905.0, 865.0, 1071.0])
    assert len(mono) == 4
    assert all(mono[i] <= mono[i + 1] for i in range(len(mono) - 1))

    # 2. Inverted imgpos_x keeps strict XML note order ("l'om-" before "bre")
    notes = [ET.Element("note", id=f"n{i}") for i in range(3)]
    syls = [
        TextBox("à", 813.0, 1500.0, 833.0, 1520.0, 1.0, "pdf"),
        TextBox("l'om-", 845.0, 1500.0, 885.0, 1520.0, 1.0, "pdf"),
        TextBox("bre", 895.0, 1500.0, 925.0, 1520.0, 1.0, "pdf"),
    ]
    pairs = align_lyrics_dp(syls, notes, [823.0, 905.0, 865.0], max_dist=180.0)
    assert [(n.get("id"), b.text) for n, b in pairs] == [("n0", "à"), ("n1", "l'om-"), ("n2", "bre")]

    # End-to-end XML order check (sys_notes must not be re-sorted by noisy imgpos_x)
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <score-partwise version="4.0">
      <part-list><score-part id="P1"><part-name>S</part-name></score-part></part-list>
      <part id="P1"><measure number="1">
        <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><!-- imgpos: 823, 1466 --></note>
        <note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><!-- imgpos: 905, 1462 --></note>
        <note><pitch><step>E</step><octave>5</octave></pitch><duration>1</duration><!-- imgpos: 865, 1475 --></note>
      </measure></part>
    </score-partwise>"""
    geom = PageGeometry(
        0, 2400, 3200,
        (StaffBox(0, 0, 0, 750.0, 1200.0, 1440.0, 1500.0, 12.0),),
        (MeasureBox(0, 0, 0, 750.0, 1200.0, 1440.0, 1500.0),),
        (), (1,),
    )
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.parse(__import__("io").StringIO(xml), parser=parser).getroot()
    reconcile_text_into_musicxml(root, [geom], [syls])
    xml_notes = root.findall("./part/measure/note")
    assert [n.findtext("./lyric/text") for n in xml_notes] == ["à", "l'om", "bre"]

    # 3. Missing note / large horizontal gap (> max_dist) prevents cross-measure spillover
    m_notes = [ET.Element("note", id="m19_n0"), ET.Element("note", id="m20_n0")]
    m_syls = [
        TextBox("s'il", 647.0, 2199.0, 679.0, 2222.0, 1.0, "pdf"),
        TextBox("meurt,", 720.0, 2201.0, 806.0, 2226.0, 1.0, "pdf"),
        TextBox("il", 1214.0, 2199.0, 1225.0, 2222.0, 1.0, "pdf"),
    ]
    capped = align_lyrics_dp(m_syls, m_notes, [750.0, 1236.0], max_dist=180.0)
    assert [(n.get("id"), b.text) for n, b in capped] == [("m19_n0", "meurt,"), ("m20_n0", "il")]

    # 4. Running mean cy keeps ascenders/descenders on the same verse row
    boxes = [
        TextBox("s'il", 647.0, 2199.0, 679.0, 2222.0, 1.0, "pdf"),     # cy=2210.5
        TextBox("re-", 1320.0, 2205.5, 1391.0, 2222.3, 1.0, "pdf"),    # cy=2213.9
        TextBox("gneau,", 420.0, 2205.5, 510.0, 2228.7, 1.0, "pdf"),   # cy=2217.1
        TextBox("meurt,", 718.0, 2236.6, 805.0, 2261.7, 1.0, "pdf"),   # cy=2249.15 (verse 2)
    ]
    vmap = cluster_verse_rows(boxes, unit_size=12.0)
    assert vmap[0] == vmap[1] == vmap[2] == "1"
    assert vmap[3] == "2"


def test_unclosed_slur_keeps_subsequent_notes_and_closed_slur_skips() -> None:
    from omr_engines.score_layout import attacked_notes_in_measure

    xml = """<score-partwise version="4.0"><part id="P1">
      <measure number="1">
        <note id="u0"><voice>1</voice><notations><slur type="start"/></notations></note>
        <note id="u1"><voice>1</voice></note>
        <note id="u2"><voice>1</voice></note>
      </measure>
      <measure number="2">
        <note id="c0"><voice>1</voice><notations><slur type="start"/></notations></note>
        <note id="c1"><voice>1</voice></note>
        <note id="c2"><voice>1</voice><notations><slur type="stop"/></notations></note>
        <note id="c3"><voice>1</voice></note>
      </measure>
    </part></score-partwise>"""
    root = ET.fromstring(xml)
    m1, m2 = root.findall("./part/measure")
    assert [n.get("id") for n in attacked_notes_in_measure(m1)] == ["u0", "u1", "u2"]
    assert [n.get("id") for n in attacked_notes_in_measure(m2)] == ["c0", "c3"]


def test_volta_detection_and_cross_part_barline_sync() -> None:
    from omr_engines.barline_sync import apply_volta_endings, detect_volta_markers, sync_part_barlines

    xml = """<score-partwise version="4.0">
      <part id="P1">
        <measure number="1"><note><voice>1</voice><duration>4</duration><!-- imgpos: 1270, 943 --></note></measure>
        <measure number="2">
          <barline location="left"><ending number="1" type="start"/></barline>
          <note><voice>1</voice><duration>4</duration><!-- imgpos: 1556, 937 --></note>
          <barline location="right"><ending number="1" type="discontinue"/></barline>
        </measure>
        <measure number="3"><note><voice>1</voice><duration>4</duration><!-- imgpos: 1877, 919 --></note></measure>
      </part>
      <part id="P2">
        <measure number="1">
          <note><voice>1</voice><duration>4</duration></note>
          <barline location="right"><repeat direction="backward"/></barline>
        </measure>
        <measure number="2"><note><voice>1</voice><duration>4</duration></note></measure>
        <measure number="3">
          <barline location="left"><repeat direction="forward"/></barline>
          <note><voice>1</voice><duration>4</duration></note>
        </measure>
      </part>
    </score-partwise>"""
    geom = PageGeometry(
        0, 2400, 3200,
        (StaffBox(0, 0, 1, 350.0, 2300.0, 900.0, 960.0, 12.0), StaffBox(1, 1, 1, 350.0, 2300.0, 1180.0, 1240.0, 12.0)),
        (MeasureBox(0, 0, 1, 1150.0, 1400.0, 900.0, 960.0), MeasureBox(0, 1, 1, 1400.0, 1720.0, 900.0, 960.0), MeasureBox(0, 2, 1, 1720.0, 2100.0, 900.0, 960.0)),
        (), (3, 3),
    )
    boxes = [
        TextBox("6", 305.0, 854.0, 317.0, 872.0, 1.0, "pdf"),
        TextBox("1.", 1255.0, 852.0, 1270.0, 870.0, 1.0, "pdf"),
        TextBox("2.", 1500.0, 852.0, 1516.0, 870.0, 1.0, "pdf"),
    ]
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.parse(__import__("io").StringIO(xml), parser=parser).getroot()
    parts = root.findall("part")
    markers = detect_volta_markers(geom, boxes, parts[0].findall("measure"), page_offset=0)
    assert [(m, num) for _, m, num in markers] == [(0, "1"), (1, "2")]
    assert apply_volta_endings(parts, markers) == 4
    assert sync_part_barlines(parts) >= 2

    for part in parts:
        ms = part.findall("measure")
        assert ms[0].find("./barline[@location='left']/ending").attrib == {"number": "1", "type": "start"}
        assert ms[0].find("./barline[@location='right']/ending").attrib == {"number": "1", "type": "stop"}
        assert ms[0].find("./barline[@location='right']/repeat").attrib == {"direction": "backward"}
        assert ms[1].find("./barline[@location='left']/ending").attrib == {"number": "2", "type": "start"}
        assert ms[1].find("./barline[@location='right']/ending").attrib == {"number": "2", "type": "discontinue"}
        assert ms[2].find("./barline[@location='left']/repeat").attrib == {"direction": "forward"}


def test_propagate_shared_dynamics_between_vocal_parts_only() -> None:
    from omr_engines.barline_sync import propagate_shared_dynamics

    xml = """<score-partwise version="4.0">
      <part id="P1">
        <measure number="1"><attributes><divisions>2</divisions></attributes>
          <note><voice>1</voice><duration>4</duration></note></measure>
        <measure number="2">
          <direction><direction-type><dynamics><f/></dynamics></direction-type></direction>
          <note><voice>1</voice><duration>4</duration></note></measure>
      </part>
      <part id="P2">
        <measure number="1"><attributes><divisions>2</divisions></attributes>
          <direction><direction-type><dynamics><pp/></dynamics></direction-type></direction>
          <note><voice>1</voice><duration>4</duration></note></measure>
        <measure number="2">
          <direction><direction-type><dynamics><p/></dynamics></direction-type></direction>
          <note><voice>1</voice><duration>4</duration></note></measure>
      </part>
      <part id="P3">
        <measure number="1"><attributes><divisions>2</divisions></attributes>
          <direction><direction-type><dynamics><mf/></dynamics></direction-type></direction>
          <note><voice>1</voice><duration>4</duration></note></measure>
        <measure number="2"><note><voice>1</voice><duration>4</duration></note></measure>
      </part>
    </score-partwise>"""
    root = ET.fromstring(xml)
    parts = root.findall("part")
    assert propagate_shared_dynamics(parts, instrumental_parts={2}) == 1
    p1_m1_dyn = parts[0].find("./measure[1]/direction/direction-type/dynamics")
    assert p1_m1_dyn is not None and p1_m1_dyn.get("print-object") == "no"
    assert p1_m1_dyn.find("pp") is not None
    assert [el.tag for el in parts[0].findall("./measure[2]/direction/direction-type/dynamics/*")] == ["f"]
    assert [el.tag for el in parts[1].findall("./measure[2]/direction/direction-type/dynamics/*")] == ["p"]
    assert parts[2].findall("./measure[2]/direction") == []


def test_voice_sanitizer_removes_spurious_rests_forwards_and_clips_overflow() -> None:
    from omr_engines.voice_sanitizer import sanitize_measure_voices

    xml = """<score-partwise version="4.0"><part id="P1">
      <measure number="1">
        <attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
        <note><pitch><step>C</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice></note>
        <backup><duration>8</duration></backup>
        <note><rest/><duration>4</duration><voice>2</voice></note>
        <forward><duration>4</duration></forward>
      </measure>
      <measure number="2">
        <note><pitch><step>D</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice></note>
        <note><rest/><duration>2</duration><voice>1</voice></note>
        <forward><duration>2</duration></forward>
      </measure>
      <measure number="3">
        <note><pitch><step>E</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><type>whole</type></note>
        <backup><duration>10</duration></backup>
        <note><pitch><step>C</step><octave>4</octave></pitch><duration>6</duration><voice>2</voice><type>half</type><dot/></note>
        <note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><type>half</type></note>
      </measure>
      <measure number="4">
        <note><pitch><step>F</step><octave>5</octave></pitch><duration>6</duration><voice>1</voice><type>half</type><dot/></note>
        <forward><duration>2</duration></forward>
        <note><pitch><step>E</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>
        <note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>
      </measure>
    </part></score-partwise>"""
    root = ET.fromstring(xml)
    assert sanitize_measure_voices(root) >= 4
    m1, m2, m3, m4 = root.findall("./part/measure")
    assert [n.findtext("voice") for n in m1.findall("note")] == ["1"]
    assert m1.findall("backup") == []
    assert m2.findall("forward") == []
    assert [n for n in m2.findall("note") if n.find("rest") is not None] == []
    v2_notes = [n for n in m3.findall("note") if n.findtext("voice") == "2"]
    assert sum(int(n.findtext("duration") or 0) for n in v2_notes) == 8
    assert v2_notes[-1].findtext("type") == "quarter"
    assert m3.findtext("./backup/duration") == "8"
    assert m4.findall("forward") == []
    assert sum(int(n.findtext("duration") or 0) for n in m4.findall("note")) == 8


def test_header_credits_title_height_priority_and_no_forced_breaks() -> None:
    from omr_engines.musicxml_credits import inject_header_credits

    xml = """<score-partwise version="4.0">
      <part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
      <part id="P1">
        <measure number="1"><note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><!-- imgpos: 400, 500 --></note></measure>
        <measure number="2"><print new-system="yes"/><note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><!-- imgpos: 400, 900 --></note></measure>
      </part>
    </score-partwise>"""
    root = ET.fromstring(xml)
    para_boxes = [
        TextBox("Sub-collection", 1050.0, 40.0, 1430.0, 60.0, 1.0, "pdf"),
        TextBox("Grand Title", 950.0, 100.0, 1550.0, 165.0, 1.0, "pdf"),
        TextBox("Wide description line 1", 300.0, 185.0, 1500.0, 210.0, 1.0, "pdf"),
        TextBox("Narrow wrapped line 2", 300.0, 220.0, 700.0, 245.0, 1.0, "pdf"),
        TextBox("Musique: Paul", 1850.0, 230.0, 2250.0, 255.0, 1.0, "pdf"),
    ]
    inject_header_credits(root, para_boxes, 2480, 3509, (1400.0, 1980.0))
    assert root.findtext("./work/work-title") == "Grand Title"
    credits = {c.findtext("credit-type"): c.findtext("credit-words") for c in root.findall("credit")}
    assert credits["title"] == "Grand Title"
    assert credits["subtitle"] == "Sub-collection\nWide description line 1\nNarrow wrapped line 2"
    assert "lyricist" not in credits
    assert credits["composer"] == "Musique: Paul"

    root_lr = ET.fromstring(xml)
    lr_boxes = [
        TextBox("Grand Title", 950.0, 100.0, 1550.0, 165.0, 1.0, "pdf"),
        TextBox("Texte: Jean", 250.0, 230.0, 550.0, 255.0, 1.0, "pdf"),
        TextBox("Musique: Paul", 1850.0, 230.0, 2250.0, 255.0, 1.0, "pdf"),
    ]
    inject_header_credits(root_lr, lr_boxes, 2480, 3509, (1400.0, 1980.0))
    lr_credits = {c.findtext("credit-type"): c.findtext("credit-words") for c in root_lr.findall("credit")}
    assert lr_credits["lyricist"] == "Texte: Jean"
    assert lr_credits["composer"] == "Musique: Paul"
    creators = {c.get("type"): c.text for c in root_lr.findall("./identification/creator")}
    assert creators == {"lyricist": "Texte: Jean", "composer": "Musique: Paul"}

    geom = PageGeometry(
        0, 2480, 3509,
        (StaffBox(0, 0, 0, 250.0, 2200.0, 460.0, 540.0, 14.0), StaffBox(0, 0, 1, 250.0, 2200.0, 860.0, 940.0, 14.0)),
        (MeasureBox(0, 0, 0, 250.0, 1000.0, 460.0, 540.0), MeasureBox(0, 1, 1, 250.0, 1000.0, 860.0, 940.0)),
        (), (2,),
    )
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root2 = ET.parse(__import__("io").StringIO(xml), parser=parser).getroot()
    reconcile_text_into_musicxml(root2, [geom], [para_boxes])
    assert root2.findall(".//print") == []


def test_footer_rights_dedup_page_nums_and_voice_alignment() -> None:
    from omr_engines.musicxml_credits import inject_footer_rights
    from omr_engines.voice_sanitizer import sanitize_measure_voices

    root = ET.fromstring('<score-partwise version="4.0"><work><work-title>T</work-title></work><part id="P1"/></score-partwise>')
    p1_footer = [
        TextBox("© 2026 Publisher", 800.0, 3250.0, 1200.0, 3270.0, 1.0, "pdf"),
        TextBox("Page", 1200.0, 3300.0, 1260.0, 3320.0, 1.0, "pdf"),
        TextBox("1", 1270.0, 3300.0, 1290.0, 3320.0, 1.0, "pdf"),
        TextBox("- 2 -", 1200.0, 3340.0, 1290.0, 3360.0, 1.0, "pdf"),
    ]
    assert inject_footer_rights(root, p1_footer, (1200.0, 1700.0), page_num=1) == 1
    assert inject_footer_rights(root, p1_footer, (1200.0, 1700.0), page_num=2) == 0
    rights_credits = [c for c in root.findall("credit") if c.findtext("credit-type") == "rights"]
    assert len(rights_credits) == 1
    cw = rights_credits[0].find("credit-words")
    assert cw is not None and cw.text == "© 2026 Publisher" and float(cw.get("default-y") or 0) > 0
    assert root.findtext("./identification/rights") == "© 2026 Publisher"

    xml = """<score-partwise version="4.0"><part id="P1">
      <measure number="1">
        <attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
        <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>half</type><!-- imgpos: 400, 400 --></note>
        <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>half</type><!-- imgpos: 700, 400 --></note>
        <backup><duration>8</duration></backup>
        <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice><type>half</type><!-- imgpos: 705, 450 --></note>
      </measure>
      <measure number="2">
        <note><pitch><step>E</step><octave>5</octave></pitch><duration>6</duration><voice>1</voice><type>half</type><dot/></note>
        <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>half</type></note>
      </measure>
    </part></score-partwise>"""
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    v_root = ET.parse(__import__("io").StringIO(xml), parser=parser).getroot()
    assert sanitize_measure_voices(v_root) >= 2
    m1, m2 = v_root.findall("./part/measure")
    assert m1.findtext("./forward/duration") == "4"
    m2_v1 = m2.findall("note")
    assert sum(int(n.findtext("duration") or 0) for n in m2_v1) == 8
    assert m2_v1[-1].findtext("type") == "quarter"


def test_regroup_page_systems_equalize_parts_and_non_fatal_pdf_export(tmp_path: Path) -> None:
    from omr_engines.base import OmrEngineError, OmrResult
    from omr_engines.homr_geometry import regroup_page_systems
    from omr_engines.voice_sanitizer import equalize_part_measures

    class FakeMS:
        def __init__(self, staffs: list[SimpleNamespace], conns: list[Any]) -> None:
            self.staffs = staffs
            self.connections = conns

    ungrouped = [FakeMS([SimpleNamespace(min_y=float(i * 100))], []) for i in range(8)]
    grouped = regroup_page_systems(ungrouped, 4, FakeMS)
    assert [len(m.staffs) for m in grouped] == [4, 4]
    assert regroup_page_systems(grouped, 4, FakeMS) is grouped
    assert len(regroup_page_systems([FakeMS([SimpleNamespace(min_y=float(i * 100))], []) for i in range(9)], 4, FakeMS)) == 9

    xml = """<score-partwise version="4.0">
      <part id="P1">
        <measure number="1"><attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
          <note><pitch><step>C</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice></note></measure>
        <measure number="2"><note><pitch><step>D</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice></note></measure>
        <measure number="3"><attributes><time><beats>3</beats><beat-type>4</beat-type></time></attributes>
          <note><pitch><step>E</step><octave>5</octave></pitch><duration>6</duration><voice>1</voice></note></measure>
        <measure number="4"><note><pitch><step>F</step><octave>5</octave></pitch><duration>6</duration><voice>1</voice></note></measure>
      </part>
      <part id="P2">
        <measure number="1"><attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
          <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice></note></measure>
        <measure number="2"><note><pitch><step>D</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice></note></measure>
      </part>
    </score-partwise>"""
    eq_root = ET.fromstring(xml)
    assert equalize_part_measures(eq_root) == 2
    p2_ms = eq_root.findall("./part[@id='P2']/measure")
    assert len(p2_ms) == 4
    assert p2_ms[2].findtext("./attributes/time/beats") == "3"
    assert p2_ms[2].findtext("./note/duration") == "6" and p2_ms[2].find("./note/rest[@measure='yes']") is not None
    assert p2_ms[3].findtext("./note/duration") == "6"

    img = tmp_path / "p1.png"
    Image.new("RGB", (100, 100), "white").save(img)
    out_dir = tmp_path / "out"
    status_file = tmp_path / "status.json"

    class StubEngine:
        name = "homr"
        def run(self, image_paths: list[Path], work_dir: Path, output_path: Path, source_input: Path | None = None) -> OmrResult:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(SAMPLE_SCORE_XML, encoding="utf-8")
            return OmrResult(input_path=source_input or image_paths[0], output_musicxml=output_path, engine="homr", pages_processed=1)

    with patch("omr_worker.get_engine", return_value=StubEngine()), \
         patch("omr_worker.export_musicxml_to_pdf", side_effect=OmrEngineError("mscore failed (exit=40)")):
        out_xml = omr_worker.run_omr_pipeline(
            str(img), str(out_dir), status_file=status_file, export_pdf=True, verify_concordance=True
        )
    assert out_xml.is_file()
    status = json.loads(status_file.read_text(encoding="utf-8"))
    assert status["status"] == "done" and "exit=40" in status["export_warning"]







