"""Unit tests for MusicXML lyric refinement and stray-articulation cleanup."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

from omr_engines.musicxml_postprocess import (
    postprocess_musicxml,
    refine_lyrics_in_tree,
    strip_stray_articulations,
)

SAMPLE_VOCAL_XML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>S</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <note>
        <pitch><step>C</step><octave>5</octave></pitch><duration>1</duration>
        <notations><articulations><staccato/></articulations><slur type="start"/></notations>
        <lyric number="1"><syllabic>single</syllabic><text>Ma</text></lyric>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch><duration>1</duration>
        <notations><ornaments><trill-mark/></ornaments></notations>
        <lyric number="1"><syllabic>single</syllabic><text>ri</text></lyric>
      </note>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch><duration>1</duration>
        <lyric number="1"><syllabic>single</syllabic><text>a</text></lyric>
      </note>
      <note>
        <pitch><step>F</step><octave>5</octave></pitch><duration>1</duration>
        <lyric number="1"><syllabic>single</syllabic><text>gra</text></lyric>
      </note>
      <note>
        <pitch><step>G</step><octave>5</octave></pitch><duration>1</duration>
        <lyric number="1"><syllabic>single</syllabic><text>ga</text></lyric>
      </note>
    </measure>
  </part>
</score-partwise>
"""


def test_refine_lyrics_restores_hyphens_and_fixes_ocr_typos() -> None:
    root = ET.fromstring(SAMPLE_VOCAL_XML)
    vocab = {"Maria", "graca", "barak"}
    hyphens, typos = refine_lyrics_in_tree(root, vocab)

    lyrics = [
        (el.findtext("syllabic"), el.findtext("text"))
        for el in root.iter("lyric")
    ]
    assert hyphens >= 4
    assert typos >= 1
    assert lyrics[0][0] == "begin"
    assert lyrics[1][0] == "middle"
    assert lyrics[2][0] == "end"
    assert "".join(t for _, t in lyrics[:3]).lower() == "maria"
    assert lyrics[3][0] == "begin"
    assert lyrics[4][0] == "end"
    assert "".join(t for _, t in lyrics[3:5]).lower() == "graca"


def test_strip_stray_articulations_preserves_slurs_and_removes_empty_notations() -> None:
    root = ET.fromstring(SAMPLE_VOCAL_XML)
    removed = strip_stray_articulations(root)

    assert removed == 2
    assert list(root.iter("articulations")) == []
    assert list(root.iter("ornaments")) == []
    assert len(list(root.iter("slur"))) == 1
    assert len(list(root.iter("notations"))) == 1  # second empty <notations/> removed


def test_postprocess_musicxml_in_place_noop_when_disabled(tmp_path: Path) -> None:
    xml_file = tmp_path / "score.musicxml"
    xml_file.write_text(SAMPLE_VOCAL_XML, encoding="utf-8")
    report = postprocess_musicxml(xml_file, refine_lyrics=False, remove_articulations=False)
    assert report.hyphens_restored == 0
    assert report.articulations_removed == 0
