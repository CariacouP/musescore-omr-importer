"""Hermetic unit tests for polyphonic choral grand-staff alignment and inter-system text ownership."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from omr_engines.concordance_verifier import _score_title
from omr_engines.homr_geometry import MeasureBox, PageGeometry, StaffBox
from omr_engines.score_layout import attacked_notes_in_measure
from omr_engines.spatial_reconciler import reconcile_text_into_musicxml
from omr_engines.text_tokens import TextBox


def test_polyphonic_staff_picks_moving_voice_and_inter_system_above_lyrics() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><staves>2</staves></attributes>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff><!-- imgpos: 300, 120 --></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff><!-- imgpos: 500, 120 --></note>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>8</duration><voice>5</voice><staff>2</staff><!-- imgpos: 300, 320 --></note>
    </measure>
    <measure number="2">
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><staff>1</staff><!-- imgpos: 300, 620 --></note>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>2</voice><staff>1</staff><!-- imgpos: 300, 640 --></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><voice>2</voice><staff>1</staff><!-- imgpos: 400, 640 --></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>2</voice><staff>1</staff><!-- imgpos: 500, 640 --></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><voice>2</voice><staff>1</staff><!-- imgpos: 600, 640 --></note>
      <note><pitch><step>A</step><octave>2</octave></pitch><duration>8</duration><voice>5</voice><staff>2</staff><!-- imgpos: 300, 820 --></note>
    </measure>
  </part>
</score-partwise>"""
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.fromstring(xml, parser=parser)
    m2 = root.findall(".//measure")[1]
    assert len(attacked_notes_in_measure(m2, staff_number=1)) == 4
    assert len(attacked_notes_in_measure(m2, staff_number=1, upper_voice_only=True)) == 1

    geom = PageGeometry(
        page_index=0, image_width=1000, image_height=1200,
        staffs=(
            StaffBox(0, 0, 0, 100, 900, 100, 150, 12.0, True, 1),
            StaffBox(1, 0, 0, 100, 900, 300, 350, 12.0, True, 2),
            StaffBox(2, 1, 0, 100, 900, 600, 650, 12.0, True, 1),
            StaffBox(3, 1, 0, 100, 900, 800, 850, 12.0, True, 2),
        ),
        measures=(
            MeasureBox(0, 0, 0, 100, 900, 100, 150),
            MeasureBox(1, 0, 1, 100, 900, 600, 650),
        ),
        notes=(), xml_measure_counts=(2,),
    )
    boxes = [
        TextBox("Je", 290, 200, 315, 225, 1.0, "pdf"),
        TextBox("vous", 485, 200, 525, 225, 1.0, "pdf"),
        TextBox("Gloire!", 280, 540, 340, 565, 1.0, "pdf"),
        TextBox("de", 290, 700, 315, 725, 1.0, "pdf"),
        TextBox("no-", 390, 700, 420, 725, 1.0, "pdf"),
        TextBox("tre", 490, 700, 520, 725, 1.0, "pdf"),
        TextBox("Dieu", 585, 700, 630, 725, 1.0, "pdf"),
    ]
    reconcile_text_into_musicxml(root, [geom], [boxes])

    assert root.findtext("./part-list/score-part/part-name") == "Chœur"
    m1_s2_lyrs = [l.findtext("text") for n in root.findall(".//measure[1]/note") if n.findtext("staff") == "2" for l in n.findall("lyric")]
    assert m1_s2_lyrs == []
    m2_v1_above = [l.findtext("text") for n in m2.findall("note") if n.findtext("voice") == "1" for l in n.findall("lyric") if l.get("placement") == "above"]
    m2_v2_below = [l.findtext("text") for n in m2.findall("note") if n.findtext("voice") == "2" for l in n.findall("lyric")]
    assert m2_v1_above == ["Gloire!"]
    assert m2_v2_below == ["de", "no", "tre", "Dieu"]


def test_score_title_ignores_smaller_top_left_lyricist() -> None:
    orig = [(TextBox("Consécration", 400, 40, 600, 90, 1.0, "pdf"), 0.50, 0.06)]
    rend = [
        (TextBox("Saint", 50, 50, 110, 72, 1.0, "pdf"), 0.08, 0.06),
        (TextBox("Consécration", 400, 40, 600, 90, 1.0, "pdf"), 0.50, 0.06),
    ]
    sc = _score_title(orig, rend)
    assert sc.score == 1.0


def test_sanitize_orphan_tuplets_removes_unclosed_start() -> None:
    from omr_engines.musicxml_sanitizer import sanitize_musicxml_for_musescore

    xml = """<score-partwise version="4.0"><part id="P1"><measure number="1">
      <attributes><divisions>6</divisions></attributes>
      <note><rest/><duration>2</duration><voice>6</voice><type>eighth</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <notations><tuplet type="start"/></notations>
      </note>
      <backup><duration>2</duration></backup>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>6</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>6</duration></backup>
      <forward><duration>3</duration></forward>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>3</duration><voice>1</voice><staff>1</staff></note>
    </measure></part></score-partwise>"""
    root = ET.fromstring(xml)
    fixed = sanitize_musicxml_for_musescore(root)
    assert fixed >= 3
    assert root.find(".//tuplet") is None
    assert root.find(".//time-modification") is None
    v1_notes = [n for n in root.findall(".//note") if n.findtext("voice") == "1"]
    assert len(v1_notes) == 1  # second overlapping voice-1 note reassigned to free voice
