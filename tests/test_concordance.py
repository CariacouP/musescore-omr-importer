"""Hermetic unit tests for MuseScore PDF export and original-vs-rendered concordance."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image, ImageDraw
import pytest

from omr_engines.base import OmrEngineError
from omr_engines.concordance_verifier import verify_score_concordance
from omr_engines.pdf_exporter import export_musicxml_to_pdf
from omr_engines.text_tokens import TextBox
import omr_worker

SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Soprano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration></note>
    </measure>
  </part>
</score-partwise>
"""


def _draw_score_img(path: Path) -> None:
    img = Image.new("RGB", (600, 800), "white")
    draw = ImageDraw.Draw(img)
    for y in (200, 212, 224, 236, 248):
        draw.line([(50, y), (550, y)], fill="black", width=2)
    img.save(path)


def test_export_musicxml_to_pdf_handles_mscore_exit_134_with_valid_pdf(tmp_path: Path) -> None:
    xml_path = tmp_path / "score.musicxml"
    xml_path.write_text(SAMPLE_XML, encoding="utf-8")
    pdf_path = tmp_path / "out.pdf"
    fake_bin = tmp_path / "mscore"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
        pdf_path.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n")
        proc = MagicMock()
        proc.returncode = 134
        proc.stderr = "mutex lock failed"
        proc.stdout = ""
        return proc

    with (
        patch("omr_engines.pdf_exporter.subprocess.run", side_effect=fake_run),
        patch("omr_engines.pdf_exporter._validate_pdf_file") as mock_val,
    ):
        res = export_musicxml_to_pdf(xml_path, pdf_path, mscore_bin=fake_bin)
    assert res == pdf_path
    mock_val.assert_called_once_with(pdf_path)

    with patch("omr_engines.pdf_exporter.find_musescore_binary", return_value=None):
        with pytest.raises(OmrEngineError, match="MuseScore binary not found"):
            export_musicxml_to_pdf(xml_path, pdf_path)


def test_verify_score_concordance_high_vs_mismatched(tmp_path: Path) -> None:
    orig_img = tmp_path / "orig_0.png"
    rend_img = tmp_path / "rend_0.png"
    _draw_score_img(orig_img)
    _draw_score_img(rend_img)
    xml_path = tmp_path / "score.musicxml"
    xml_path.write_text(SAMPLE_XML, encoding="utf-8")
    rend_pdf = tmp_path / "rendered.pdf"
    rend_pdf.write_bytes(b"%PDF-1.4")

    boxes_good = [
        TextBox("Ave", 240.0, 40.0, 290.0, 60.0, 1.0, "pdf"),
        TextBox("Maria", 300.0, 40.0, 360.0, 60.0, 1.0, "pdf"),
        TextBox("Luca", 480.0, 80.0, 540.0, 100.0, 1.0, "pdf"),
        TextBox("Andante", 80.0, 160.0, 150.0, 180.0, 1.0, "pdf"),
        TextBox("Sanctus", 120.0, 290.0, 190.0, 310.0, 1.0, "pdf"),
    ]
    with (
        patch("omr_engines.concordance_verifier.render_pdf_to_images", return_value=[rend_img]),
        patch("omr_engines.concordance_verifier.extract_text_boxes", side_effect=[boxes_good, boxes_good]),
    ):
        good = verify_score_concordance(orig_img, [orig_img], rend_pdf, xml_path)
    assert good.overall_score >= 0.90
    assert good.issues == ()

    boxes_bad = [
        TextBox("Wrong", 50.0, 40.0, 110.0, 60.0, 1.0, "pdf"),
        TextBox("Kyrie", 400.0, 450.0, 460.0, 470.0, 1.0, "pdf"),
    ]
    with (
        patch("omr_engines.concordance_verifier.render_pdf_to_images", return_value=[rend_img]),
        patch("omr_engines.concordance_verifier.extract_text_boxes", side_effect=[boxes_good, boxes_bad]),
    ):
        bad = verify_score_concordance(orig_img, [orig_img], rend_pdf, xml_path)
    assert bad.overall_score < 0.70
    assert any("title" in i for i in bad.issues)
    assert any("lyrics" in i for i in bad.issues)


def test_worker_cli_flags_for_pdf_export_and_concordance() -> None:
    args = omr_worker.parse_args(["in.pdf", "out", "--export-pdf", "--verify-concordance"])
    assert args.export_pdf is True
    assert args.verify_concordance is True


def test_apply_page_defaults_non_overlapping_credits_and_volta_ordinal_filter() -> None:
    import xml.etree.ElementTree as ET
    from omr_engines.homr_geometry import MeasureBox, PageGeometry, StaffBox
    from omr_engines.musicxml_credits import apply_page_defaults, inject_header_credits
    from omr_engines.spatial_reconciler import reconcile_text_into_musicxml

    root = ET.fromstring(SAMPLE_XML)
    geom = PageGeometry(
        page_index=0, image_width=2480, image_height=3509,
        staffs=(StaffBox(0, 0, 0, 300.0, 2300.0, 360.0, 420.0, 15.0),),
        measures=(MeasureBox(0, 0, 0, 300.0, 2300.0, 360.0, 420.0),),
        notes=(), xml_measure_counts=(1,),
    )
    pw, ph = apply_page_defaults(root, geom, dpi=300)
    assert float(root.findtext("./defaults/scaling/millimeters") or 0) == pytest.approx(5.08, abs=0.05)
    assert pw > 1500 and ph > 2200

    header_boxes = [
        TextBox("Le grain de blé", 1000.0, 80.0, 1500.0, 130.0, 1.0, "pdf"),
        TextBox("Wide centered subtitle", 500.0, 150.0, 1900.0, 175.0, 1.0, "pdf"),
        TextBox("Paroles line 1", 300.0, 190.0, 800.0, 215.0, 1.0, "pdf"),
        TextBox("Paroles line 2", 300.0, 220.0, 800.0, 245.0, 1.0, "pdf"),
        TextBox("Composer", 2000.0, 220.0, 2350.0, 245.0, 1.0, "pdf"),
    ]
    inject_header_credits(root, header_boxes, 2480, 3509, (pw, ph))
    credits = {c.findtext("credit-type"): c.findtext("credit-words") for c in root.findall("credit")}
    assert credits.get("subtitle") == "Wide centered subtitle\nParoles line 1\nParoles line 2"
    assert "lyricist" not in credits
    assert credits.get("composer") == "Composer"

    # Standalone "1." / "2." must not become stray <direction><words>
    root2 = ET.fromstring(SAMPLE_XML)
    reconcile_text_into_musicxml(root2, [geom], [[
        TextBox("1.", 900.0, 320.0, 920.0, 340.0, 1.0, "pdf"),
        TextBox("2.", 1400.0, 320.0, 1420.0, 340.0, 1.0, "pdf"),
    ]])
    assert root2.findall(".//direction/direction-type/words") == []
