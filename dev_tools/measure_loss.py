"""Project DTW audio alignment errors onto MusicXML measures and structural checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from dev_tools.audio_aligner import AlignmentResult
from omr_engines.score_verifier import _check_measure_rhythm

DEFAULT_TEMPO_BPM = 120.0


@dataclass(frozen=True)
class MeasureSpan:
    """Computed time span and lyric summary for a single MusicXML measure."""

    measure: str
    start_s: float
    end_s: float
    rhythm_ok: bool
    lyrics: str


@dataclass(frozen=True)
class MeasureLoss:
    """Per-measure audio loss and aligned reference timestamp window."""

    measure: str
    loss: float
    rhythm_ok: bool
    score_start_s: float
    score_end_s: float
    ref_start_s: float
    ref_end_s: float
    lyrics: str


@dataclass(frozen=True)
class AudioEvalResult:
    """Combined audio + structural evaluation report for a score."""

    musicxml: str
    reference: dict[str, str]
    global_loss: float
    structural_issues: int
    combined_loss: float
    transposition_semitones: int
    tuning_offset_bins: float
    ref_match_start_s: float
    ref_match_end_s: float
    ref_duration_s: float
    score_duration_s: float
    subsequence_mode: bool
    measure_count: int
    worst_measures: tuple[MeasureLoss, ...]
    measures: tuple[MeasureLoss, ...]

    def to_dict(self, include_all_measures: bool = False) -> dict[str, Any]:
        payload = asdict(self)
        if not include_all_measures:
            payload.pop("measures", None)
        return payload


def _extract_tempo(measure_el: ET.Element, current_bpm: float) -> float:
    for sound in measure_el.findall(".//sound"):
        raw = sound.get("tempo")
        if raw:
            try:
                val = float(raw)
                if val > 0:
                    return val
            except ValueError:
                pass
    per_min = measure_el.findtext(".//metronome/per-minute")
    if per_min:
        try:
            val = float(per_min.strip())
            if val > 0:
                return val
        except ValueError:
            pass
    return current_bpm


def _measure_duration_quarters(
    measure_el: ET.Element,
    divisions: int,
    beats: int,
    beat_type: int,
) -> float:
    voice_totals: dict[str, float] = {}
    for note in measure_el.findall("note"):
        if note.find("chord") is not None or note.find("grace") is not None:
            continue
        dur_txt = note.findtext("duration")
        if dur_txt is None:
            continue
        try:
            dur = float(dur_txt)
        except ValueError:
            continue
        voice = (note.findtext("voice") or "1").strip()
        voice_totals[voice] = voice_totals.get(voice, 0.0) + dur
    if voice_totals:
        max_divs = max(voice_totals.values())
        if max_divs > 0:
            return max_divs / float(max(1, divisions))
    return float(beats) * (4.0 / float(max(1, beat_type)))


def _measure_lyrics_text(measure_el: ET.Element) -> str:
    tokens: list[str] = []
    for note in measure_el.findall("note"):
        for lyr in note.findall("lyric"):
            if lyr.get("number", "1") != "1" or lyr.get("placement") == "above":
                continue
            txt = (lyr.findtext("text") or "").strip()
            if txt:
                tokens.append(txt)
    return " ".join(tokens)


def extract_measure_timeline(musicxml_path: Path) -> list[MeasureSpan]:
    """Compute theoretical measure start/end times (seconds) and rhythm validity."""
    root = ET.parse(musicxml_path).getroot()
    part = root.find("part")
    if part is None:
        return []

    divisions = 1
    beats = 4
    beat_type = 4
    tempo_bpm = DEFAULT_TEMPO_BPM
    cursor_s = 0.0
    spans: list[MeasureSpan] = []

    for idx, measure_el in enumerate(part.findall("measure"), start=1):
        attrs = measure_el.find("attributes")
        if attrs is not None:
            div_txt = attrs.findtext("divisions")
            if div_txt and div_txt.strip().isdigit():
                divisions = max(1, int(div_txt.strip()))
            beats_txt = attrs.findtext("time/beats")
            btype_txt = attrs.findtext("time/beat-type")
            if beats_txt and beats_txt.strip().isdigit():
                beats = max(1, int(beats_txt.strip()))
            if btype_txt and btype_txt.strip().isdigit():
                beat_type = max(1, int(btype_txt.strip()))

        tempo_bpm = _extract_tempo(measure_el, tempo_bpm)
        quarters = _measure_duration_quarters(measure_el, divisions, beats, beat_type)
        dur_s = quarters * (60.0 / tempo_bpm)
        # Clone element lightly so _check_measure_rhythm never mutates anything external.
        rhythm_ok = _check_measure_rhythm(measure_el, divisions, beats, beat_type)
        m_num = (measure_el.get("number") or str(idx)).strip()
        spans.append(
            MeasureSpan(
                measure=m_num,
                start_s=cursor_s,
                end_s=cursor_s + dur_s,
                rhythm_ok=rhythm_ok,
                lyrics=_measure_lyrics_text(measure_el),
            )
        )
        cursor_s += dur_s
    return spans


def evaluate_score_alignment(
    musicxml_path: Path,
    alignment: AlignmentResult,
    reference_meta: dict[str, str],
    top_n: int = 8,
) -> AudioEvalResult:
    """Project framewise DTW loss onto MusicXML measures and build combined error report."""
    spans = extract_measure_timeline(musicxml_path)
    total_xml_s = spans[-1].end_s if spans else 0.0
    frame_t = alignment.frame_times_s
    frame_l = alignment.frame_losses
    frame_r = alignment.frame_ref_times_s
    offset = alignment.score_offset_s
    frame_span_s = (frame_t[-1] - offset) if len(frame_t) >= 2 else alignment.score_active_duration_s
    scale = frame_span_s / total_xml_s if total_xml_s > 0.01 and frame_span_s > 0.01 else 1.0

    measure_losses: list[MeasureLoss] = []
    structural_issues = 0
    for span in spans:
        if not span.rhythm_ok:
            structural_issues += 1
        s_start = offset + span.start_s * scale
        s_end = offset + span.end_s * scale
        idxs = [i for i, t in enumerate(frame_t) if s_start <= t <= s_end]
        if not idxs and frame_t:
            mid = 0.5 * (s_start + s_end)
            nearest = min(range(len(frame_t)), key=lambda i: abs(frame_t[i] - mid))
            idxs = [nearest]

        if idxs:
            m_loss = sum(frame_l[i] for i in idxs) / len(idxs)
            r_start = min(frame_r[i] for i in idxs)
            r_end = max(frame_r[i] for i in idxs)
        else:
            m_loss = alignment.global_loss
            r_start = alignment.ref_match_start_s
            r_end = alignment.ref_match_end_s

        measure_losses.append(
            MeasureLoss(
                measure=span.measure,
                loss=round(m_loss, 5),
                rhythm_ok=span.rhythm_ok,
                score_start_s=round(s_start, 2),
                score_end_s=round(s_end, 2),
                ref_start_s=round(r_start, 2),
                ref_end_s=round(r_end, 2),
                lyrics=span.lyrics,
            )
        )

    n_measures = max(1, len(measure_losses))
    combined = alignment.global_loss + 0.05 * (structural_issues / n_measures)
    worst = tuple(sorted(measure_losses, key=lambda m: m.loss, reverse=True)[: max(1, top_n)])

    return AudioEvalResult(
        musicxml=str(musicxml_path),
        reference=reference_meta,
        global_loss=alignment.global_loss,
        structural_issues=structural_issues,
        combined_loss=round(combined, 5),
        transposition_semitones=alignment.transposition_semitones,
        tuning_offset_bins=alignment.tuning_offset_bins,
        ref_match_start_s=alignment.ref_match_start_s,
        ref_match_end_s=alignment.ref_match_end_s,
        ref_duration_s=alignment.ref_duration_s,
        score_duration_s=alignment.score_active_duration_s,
        subsequence_mode=alignment.subsequence_mode,
        measure_count=len(measure_losses),
        worst_measures=worst,
        measures=tuple(measure_losses),
    )
