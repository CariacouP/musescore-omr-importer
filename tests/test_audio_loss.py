"""Hermetic unit tests for dev_tools audio-score evaluation pipeline."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from dev_tools.audio_aligner import align_audio_files, align_chroma_matrices
from dev_tools.audio_fetcher import extract_search_query, fetch_reference_audio
from dev_tools.measure_loss import evaluate_score_alignment, extract_measure_timeline
import wave


def _make_chroma_sequence(pitches: list[int], frames_per_note: int = 10) -> np.ndarray:
    cols: list[np.ndarray] = []
    for pitch in pitches:
        vec = np.full(12, 0.02, dtype=np.float64)
        vec[pitch % 12] = 1.0
        for _ in range(frames_per_note):
            cols.append(vec)
    return np.column_stack(cols)


def _write_sample_musicxml(path: Path) -> Path:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>Ibu Pertiwi</work-title></work>
  <identification>
    <creator type="composer">Ismail Marzuki</creator>
  </identification>
  <part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <direction><sound tempo="120"/></direction>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice>
        <lyric number="1"><text>Ku</text></lyric>
      </note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice>
        <lyric number="1"><text>li</text></lyric>
      </note>
    </measure>
    <measure number="2">
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice>
        <lyric number="1"><text>hat</text></lyric>
      </note>
    </measure>
    <measure number="3">
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice>
        <lyric number="1"><text>i</text></lyric>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    path.write_text(xml, encoding="utf-8")
    return path


def test_align_chroma_finds_subsequence_and_transposition() -> None:
    score_chroma = _make_chroma_sequence([0, 4, 7, 11, 0, 5, 7, 0], frames_per_note=8)
    # Shift recording up by +3 semitones and wrap with unrelated intro/outro.
    intro = _make_chroma_sequence([1, 6, 1, 6], frames_per_note=10)
    transposed = np.roll(score_chroma, 3, axis=0)
    outro = _make_chroma_sequence([10, 2, 10], frames_per_note=10)
    ref_chroma = np.hstack([intro, transposed, outro])

    res = align_chroma_matrices(score_chroma, ref_chroma, hop_length=512, sample_rate=22050)
    frame_sec = 512 / 22050.0

    assert res.subsequence_mode is True
    assert res.transposition_semitones == 3
    assert res.global_loss < 0.01
    assert abs(res.ref_match_start_s - intro.shape[1] * frame_sec) < 0.15
    assert abs(res.ref_match_end_s - (intro.shape[1] + transposed.shape[1] - 1) * frame_sec) < 0.15


def test_measure_loss_pinpoints_wrong_measure(tmp_path: Path) -> None:
    xml_path = _write_sample_musicxml(tmp_path / "sample.musicxml")
    spans = extract_measure_timeline(xml_path)
    assert len(spans) == 3
    assert spans[0].lyrics == "Ku li"
    assert spans[1].start_s == pytest.approx(2.0)
    assert spans[2].end_s == pytest.approx(6.0)

    # 3 measures of 2s each => 20 frames/measure at 10 Hz (hop_length=2205, sr=22050).
    score_chroma = _make_chroma_sequence([0, 7, 0], frames_per_note=20)
    # Corrupt measure 2 (middle segment) in reference: pitch 7 -> pitch 1 (tritone/semitone clash).
    ref_chroma = _make_chroma_sequence([0, 1, 0], frames_per_note=20)
    alignment = align_chroma_matrices(
        score_chroma,
        ref_chroma,
        hop_length=2205,
        sample_rate=22050,
    )
    report = evaluate_score_alignment(xml_path, alignment, {"kind": "local", "title": "test"}, top_n=3)

    assert report.structural_issues == 0
    assert report.worst_measures[0].measure == "2"
    assert report.worst_measures[0].loss > report.measures[0].loss
    assert report.worst_measures[0].lyrics == "hat"


def _write_sine_wav(path: Path, midi_notes: list[tuple[int, float]], sr: int = 22050) -> Path:
    chunks: list[np.ndarray] = []
    for midi, dur_s in midi_notes:
        t = np.arange(int(dur_s * sr), dtype=np.float64) / float(sr)
        if midi <= 0:
            chunks.append(np.zeros_like(t))
        else:
            freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
            chunks.append(0.4 * np.sin(2.0 * np.pi * freq * t))
    y = np.concatenate(chunks)
    pcm = np.clip(y * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_align_audio_files_end_to_end_with_intro_and_transposition(tmp_path: Path) -> None:
    melody = [(60, 0.8), (64, 0.8), (67, 0.8), (72, 0.8), (67, 0.8), (60, 0.8)]
    score_wav = _write_sine_wav(tmp_path / "score.wav", [(0, 0.5), *melody, (0, 0.5)])
    # Reference has 2s unrelated intro, melody transposed +2 semitones, and 1.5s outro.
    ref_notes = [(55, 1.0), (54, 1.0), *[(m + 2, d) for m, d in melody], (50, 1.5)]
    ref_wav = _write_sine_wav(tmp_path / "ref.wav", ref_notes)

    res = align_audio_files(score_wav, ref_wav)
    assert res.subsequence_mode is True
    assert res.transposition_semitones == 2
    assert res.global_loss < 0.08
    assert 1.5 <= res.ref_match_start_s <= 2.5
    assert 6.2 <= res.ref_match_end_s <= 7.3


def test_extract_search_query_reads_title_and_composer(tmp_path: Path) -> None:
    xml_path = _write_sample_musicxml(tmp_path / "ibu.musicxml")
    assert extract_search_query(xml_path) == "Ibu Pertiwi Ismail Marzuki"


def test_fetch_reference_audio_caches_local_file(tmp_path: Path) -> None:
    src = tmp_path / "recording.mp3"
    src.write_bytes(b"fake-audio-bytes")
    cache_dir = tmp_path / "cache"

    def fake_convert(inp: Path, out: Path, sample_rate: int = 22050) -> Path:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"RIFF-fake-wav")
        return out

    with patch("dev_tools.audio_fetcher.convert_to_mono_wav", side_effect=fake_convert) as mock_conv:
        wav1, meta1 = fetch_reference_audio(source=str(src), cache_dir=cache_dir)
        wav2, _ = fetch_reference_audio(source=str(src), cache_dir=cache_dir)

    assert wav1 == wav2
    assert meta1["kind"] == "local"
    assert mock_conv.call_count == 1
