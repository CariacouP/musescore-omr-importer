"""Deterministic compiler from Not Angka DSL to SATB MusicXML 4.0."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from xml.dom import minidom

from .dsl import LyricSyllable, NotAngkaToken, ScoreDSL
from .music_theory import (
    DEGREE_SCALE_BY_FIFTHS,
    DIVISIONS,
    KeyInfo,
    Pitch,
    TimeSignature,
    not_angka_to_pitch,
    parse_key_signature,
    parse_tempo,
    parse_time_signature,
)

# Exact standard MusicXML durations at DIVISIONS = 24 per quarter note
_DURATION_CATALOG: List[Tuple[int, str, int]] = [
    (96, "whole", 0),
    (72, "half", 1),
    (48, "half", 0),
    (36, "quarter", 1),
    (24, "quarter", 0),
    (18, "eighth", 1),
    (12, "eighth", 0),
    (9, "16th", 1),
    (6, "16th", 0),
    (4, "32nd", 0),
    (3, "32nd", 0),
]

# Triplet ratios mapped to base non-tuplet visual types
_TRIPLET_CATALOG: List[Tuple[int, str, int]] = [
    (32, "half", 0),      # half-note triplet (1/3 of 96? no, 2/3 of 48 = 32)
    (16, "quarter", 0),   # quarter-note triplet (2/3 of 24 = 16)
    (8, "eighth", 0),     # eighth-note triplet (2/3 of 12 = 8)
    (4, "16th", 0),       # 16th-note triplet (2/3 of 6 = 4)
]


@dataclass
class ResolvedEvent:
    kind: str  # "note" | "rest"
    deg: int = 0
    alt: int = 0
    oct: int = 0
    duration: int = 0
    measure_idx: int = 0
    offset_in_measure: int = 0
    tie_start: bool = False
    tie_stop: bool = False
    slur_start: bool = False
    slur_stop: bool = False
    tuplet_ratio: Optional[Tuple[int, int]] = None
    tuplet_start: bool = False
    tuplet_stop: bool = False
    beam_group_id: Optional[int] = None
    lyrics: Dict[int, LyricSyllable] = field(default_factory=dict)


@dataclass
class MusicXMLNoteSlice:
    kind: str  # "note" | "rest"
    pitch: Optional[Pitch]
    duration: int
    type_name: str
    dots: int
    tie_start: bool
    tie_stop: bool
    slur_start: bool
    slur_stop: bool
    tuplet_ratio: Optional[Tuple[int, int]]
    tuplet_start: bool
    tuplet_stop: bool
    beam_state: Optional[str] = None  # "begin" | "continue" | "end" | None
    beam_level: int = 1
    lyrics: Dict[int, LyricSyllable] = field(default_factory=dict)


def _token_ticks(tok: NotAngkaToken, time_sig: TimeSignature) -> int:
    base = time_sig.beat_ticks
    ticks = max(3, base // (2 ** tok.beam_level))
    if tok.tuplet_ratio:
        actual, normal = tok.tuplet_ratio
        if actual > 0:
            ticks = max(2, (ticks * normal) // actual)
    return ticks


def _resolve_voice_measures(
    raw_measures: List[List[NotAngkaToken]],
    total_measures: int,
    time_sig: TimeSignature,
    voice_name: str,
    pickup_ticks: Optional[int],
    warnings: List[str],
    measure_time_sigs: Optional[List[TimeSignature]] = None,
) -> List[List[ResolvedEvent]]:
    """Resolve prolongation dots (including across barlines) and validate measure lengths."""
    resolved_measures: List[List[ResolvedEvent]] = []
    last_sounding_event: Optional[ResolvedEvent] = None

    for m_idx in range(total_measures):
        m_ts = measure_time_sigs[m_idx] if (measure_time_sigs and m_idx < len(measure_time_sigs)) else time_sig
        toks = raw_measures[m_idx] if m_idx < len(raw_measures) else []
        target_ticks = pickup_ticks if (m_idx == 0 and pickup_ticks is not None) else m_ts.measure_ticks
        events: List[ResolvedEvent] = []
        cursor = 0

        if not toks:
            events.append(
                ResolvedEvent(
                    kind="rest",
                    duration=target_ticks,
                    measure_idx=m_idx,
                    offset_in_measure=0,
                )
            )
            last_sounding_event = None
            resolved_measures.append(events)
            continue

        for tok in toks:
            dur = _token_ticks(tok, m_ts)
            if tok.kind == "dot":
                if events and events[-1].kind in ("note", "rest"):
                    events[-1].duration += dur
                    cursor += dur
                elif last_sounding_event is not None and last_sounding_event.kind == "note":
                    # Prolongation dot across barline -> tie from previous measure's last note
                    last_sounding_event.tie_start = True
                    cont = ResolvedEvent(
                        kind="note",
                        deg=last_sounding_event.deg,
                        alt=last_sounding_event.alt,
                        oct=last_sounding_event.oct,
                        duration=dur,
                        measure_idx=m_idx,
                        offset_in_measure=cursor,
                        tie_stop=True,
                    )
                    events.append(cont)
                    last_sounding_event = cont
                    cursor += dur
                else:
                    ev = ResolvedEvent(
                        kind="rest",
                        duration=dur,
                        measure_idx=m_idx,
                        offset_in_measure=cursor,
                    )
                    events.append(ev)
                    cursor += dur
                continue

            if tok.kind == "rest":
                ev = ResolvedEvent(
                    kind="rest",
                    duration=dur,
                    measure_idx=m_idx,
                    offset_in_measure=cursor,
                    tuplet_ratio=tok.tuplet_ratio,
                    tuplet_start=tok.tuplet_start,
                    tuplet_stop=tok.tuplet_stop,
                    beam_group_id=tok.beam_group_id if tok.beam_level > 0 else None,
                )
                events.append(ev)
                last_sounding_event = None
                cursor += dur
                continue

            # Sounding note
            ev = ResolvedEvent(
                kind="note",
                deg=tok.deg,
                alt=tok.alt,
                oct=tok.oct,
                duration=dur,
                measure_idx=m_idx,
                offset_in_measure=cursor,
                slur_start=tok.slur_start,
                slur_stop=tok.slur_stop,
                tuplet_ratio=tok.tuplet_ratio,
                tuplet_start=tok.tuplet_start,
                tuplet_stop=tok.tuplet_stop,
                beam_group_id=tok.beam_group_id if tok.beam_level > 0 else None,
            )
            events.append(ev)
            last_sounding_event = ev
            cursor += dur

        # Measure length validation & automatic repair
        actual_ticks = sum(e.duration for e in events)
        if actual_ticks < target_ticks:
            diff = target_ticks - actual_ticks
            warnings.append(
                f"Measure {m_idx + 1} ({voice_name}): {actual_ticks}/{target_ticks} ticks -> padded with {diff}-tick rest."
            )
            events.append(
                ResolvedEvent(
                    kind="rest",
                    duration=diff,
                    measure_idx=m_idx,
                    offset_in_measure=actual_ticks,
                )
            )
        elif actual_ticks > target_ticks:
            overflow = actual_ticks - target_ticks
            warnings.append(
                f"Measure {m_idx + 1} ({voice_name}): {actual_ticks}/{target_ticks} ticks -> trimmed {overflow} ticks."
            )
            rem_to_trim = overflow
            while rem_to_trim > 0 and events:
                if events[-1].duration <= rem_to_trim:
                    rem_to_trim -= events[-1].duration
                    events.pop()
                else:
                    events[-1].duration -= rem_to_trim
                    rem_to_trim = 0

        # Update last_sounding_event from the final committed event of this measure
        last_sounding_event = events[-1] if (events and events[-1].kind == "note") else None
        resolved_measures.append(events)

    return resolved_measures


def _detect_pickup_ticks(
    measures_by_voice: Dict[str, List[List[NotAngkaToken]]],
    active_voices: List[str],
    time_sig: TimeSignature,
) -> Optional[int]:
    """Detect whether measure 1 is a shared anacrusis (pickup measure)."""
    if not active_voices:
        return None
    totals: List[int] = []
    for v in active_voices:
        v_meas = measures_by_voice.get(v, [])
        if not v_meas or not v_meas[0]:
            return None
        t = sum(_token_ticks(tok, time_sig) for tok in v_meas[0])
        totals.append(t)
    if totals and len(set(totals)) == 1 and 0 < totals[0] < time_sig.measure_ticks:
        # Only treat as pickup if there is at least a second measure
        max_len = max(len(measures_by_voice.get(v, [])) for v in active_voices)
        if max_len > 1:
            return totals[0]
    return None


def _decompose_duration(
    dur: int,
    offset_in_measure: int,
    beat_ticks: int,
    tuplet_ratio: Optional[Tuple[int, int]] = None,
) -> List[Tuple[int, str, int]]:
    """Split a duration in ticks into valid MusicXML note/rest values (duration, type, dots)."""
    if dur <= 0:
        return []

    if tuplet_ratio:
        for t_dur, t_type, t_dots in _TRIPLET_CATALOG:
            if dur == t_dur:
                return [(t_dur, t_type, t_dots)]

    # Exact single-symbol match when aligned on beat or standard durations
    for c_dur, c_type, c_dots in _DURATION_CATALOG:
        if dur == c_dur:
            # Prefer splitting across mid-bar or awkward beat boundaries only when needed;
            # dotted half/quarter/whole on valid beat start stay single notation
            if c_dur >= 24 and (offset_in_measure % beat_ticks != 0) and (dur > beat_ticks):
                break
            return [(c_dur, c_type, c_dots)]

    slices: List[Tuple[int, str, int]] = []
    rem = dur
    pos = offset_in_measure
    guard = 0
    while rem > 0 and guard < 16:
        guard += 1
        to_next_beat = beat_ticks - (pos % beat_ticks)
        if to_next_beat <= 0:
            to_next_beat = beat_ticks

        picked = None
        # Allow multi-beat single note if currently on a beat boundary
        limit = rem if (pos % beat_ticks == 0) else min(rem, to_next_beat)
        for c_dur, c_type, c_dots in _DURATION_CATALOG:
            if c_dur <= limit:
                picked = (c_dur, c_type, c_dots)
                break
        if picked is None:
            for c_dur, c_type, c_dots in _DURATION_CATALOG:
                if c_dur <= rem:
                    picked = (c_dur, c_type, c_dots)
                    break
        if picked is None:
            slices.append((rem, "32nd", 0))
            break
        slices.append(picked)
        rem -= picked[0]
        pos += picked[0]

    return slices


def _attach_lyrics_to_voice(
    resolved_measures: List[List[ResolvedEvent]],
    lyric_chunks: List[List[LyricSyllable]],
    verse: int,
    warnings: List[str],
    label: str,
) -> None:
    """Attach lyric syllables to note attacks, respecting ties and melismatic slurs."""
    if not lyric_chunks:
        return

    per_measure_mode = len(lyric_chunks) == len(resolved_measures)

    def _assign_to_events(events: List[ResolvedEvent], syls: List[LyricSyllable]) -> int:
        s_idx = 0
        in_melisma_slur = False
        for ev in events:
            if ev.kind != "note" or ev.tie_stop:
                if ev.slur_stop:
                    in_melisma_slur = False
                continue

            if in_melisma_slur:
                if ev.slur_stop:
                    in_melisma_slur = False
                continue

            while s_idx < len(syls) and syls[s_idx].skip:
                s_idx += 1
                # One skip advances past one note attack
                break
            else:
                if s_idx < len(syls):
                    syl = syls[s_idx]
                    s_idx += 1
                    ev.lyrics[verse] = LyricSyllable(
                        text=syl.text,
                        syllabic=syl.syllabic,
                        extend=(syl.extend or ev.slur_start or ev.tie_start),
                        skip=False,
                    )

            if ev.slur_start and not ev.slur_stop:
                in_melisma_slur = True
            elif ev.slur_stop:
                in_melisma_slur = False
        return s_idx

    if per_measure_mode:
        for m_idx, events in enumerate(resolved_measures):
            syls = lyric_chunks[m_idx]
            used = _assign_to_events(events, syls)
            unskipped = [s for s in syls[used:] if not s.skip]
            if unskipped:
                warnings.append(
                    f"Measure {m_idx + 1} ({label} v{verse}): {len(unskipped)} extra lyric syllable(s) could not be placed."
                )
    else:
        flat_events = [ev for m in resolved_measures for ev in m]
        flat_syls = [s for chunk in lyric_chunks for s in chunk]
        used = _assign_to_events(flat_events, flat_syls)
        unskipped = [s for s in flat_syls[used:] if not s.skip]
        if unskipped:
            warnings.append(
                f"Lyrics ({label} v{verse}): {len(unskipped)} extra syllable(s) left over after last note."
            )


def _events_to_slices(
    events: List[ResolvedEvent],
    key_info: KeyInfo,
    voice_name: str,
    time_sig: TimeSignature,
    tb_octave_shift: bool,
) -> List[MusicXMLNoteSlice]:
    """Expand resolved measure events into MusicXML note slices with ties and beaming."""
    slices: List[MusicXMLNoteSlice] = []
    # Track beam group membership across slice expansion
    slice_beam_groups: List[Optional[int]] = []

    for ev in events:
        parts = _decompose_duration(
            ev.duration,
            ev.offset_in_measure,
            time_sig.beat_ticks,
            ev.tuplet_ratio,
        )
        pitch = (
            not_angka_to_pitch(ev.deg, ev.alt, ev.oct, key_info, voice_name, tb_octave_shift)
            if ev.kind == "note"
            else None
        )
        n_parts = len(parts)
        for idx, (s_dur, s_type, s_dots) in enumerate(parts):
            is_first = idx == 0
            is_last = idx == n_parts - 1
            t_start = (ev.kind == "note") and ((not is_last) or ev.tie_start)
            t_stop = (ev.kind == "note") and ((not is_first) or ev.tie_stop)
            sl_start = ev.slur_start and is_first
            sl_stop = ev.slur_stop and is_last
            tup_start = ev.tuplet_start and is_first
            tup_stop = ev.tuplet_stop and is_last
            lyr = ev.lyrics if is_first else {}

            # Determine beamability (eighth or shorter)
            can_beam = s_type in ("eighth", "16th", "32nd") and ev.kind == "note"
            grp = ev.beam_group_id if can_beam else None
            slice_beam_groups.append(grp)

            slices.append(
                MusicXMLNoteSlice(
                    kind=ev.kind,
                    pitch=pitch,
                    duration=s_dur,
                    type_name=s_type,
                    dots=s_dots,
                    tie_start=t_start,
                    tie_stop=t_stop,
                    slur_start=sl_start,
                    slur_stop=sl_stop,
                    tuplet_ratio=ev.tuplet_ratio,
                    tuplet_start=tup_start,
                    tuplet_stop=tup_stop,
                    lyrics=lyr,
                )
            )

    # Compute begin/continue/end for contiguous beam groups with >= 2 slices
    n = len(slices)
    i = 0
    while i < n:
        gid = slice_beam_groups[i]
        if gid is None:
            i += 1
            continue
        j = i
        while j + 1 < n and slice_beam_groups[j + 1] == gid:
            j += 1
        if j > i:
            slices[i].beam_state = "begin"
            for k in range(i + 1, j):
                slices[k].beam_state = "continue"
            slices[j].beam_state = "end"
        i = j + 1

    return slices


def _append_note_element(
    measure_el: ET.Element,
    nslice: MusicXMLNoteSlice,
    voice_num: str,
    staff_num: Optional[str],
    stem_dir: Optional[str],
    measure_accidental_state: Dict[Tuple[str, int], int],
    key_diatonic_alters: Dict[str, int],
    lyric_placement: Optional[str] = None,
) -> None:
    note_el = ET.SubElement(measure_el, "note")

    if nslice.kind == "rest":
        ET.SubElement(note_el, "rest")
    elif nslice.pitch is not None:
        pitch_el = ET.SubElement(note_el, "pitch")
        ET.SubElement(pitch_el, "step").text = nslice.pitch.step
        if nslice.pitch.alter != 0:
            ET.SubElement(pitch_el, "alter").text = str(nslice.pitch.alter)
        ET.SubElement(pitch_el, "octave").text = str(nslice.pitch.octave)

    ET.SubElement(note_el, "duration").text = str(nslice.duration)

    if nslice.tie_stop:
        ET.SubElement(note_el, "tie", type="stop")
    if nslice.tie_start:
        ET.SubElement(note_el, "tie", type="start")

    ET.SubElement(note_el, "voice").text = voice_num
    ET.SubElement(note_el, "type").text = nslice.type_name
    for _ in range(nslice.dots):
        ET.SubElement(note_el, "dot")

    # Accidental rendering (only on attack or non-tied notes when differing from active key/measure state)
    if nslice.kind == "note" and nslice.pitch is not None:
        key_tuple = (nslice.pitch.step, nslice.pitch.octave)
        prev_alter = measure_accidental_state.get(key_tuple, key_diatonic_alters.get(nslice.pitch.step, 0))
        if nslice.pitch.alter != prev_alter and not nslice.tie_stop:
            acc_map = {-2: "flat-flat", -1: "flat", 0: "natural", 1: "sharp", 2: "double-sharp"}
            acc_name = acc_map.get(nslice.pitch.alter)
            if acc_name:
                ET.SubElement(note_el, "accidental").text = acc_name
            measure_accidental_state[key_tuple] = nslice.pitch.alter

    if nslice.tuplet_ratio:
        tm_el = ET.SubElement(note_el, "time-modification")
        ET.SubElement(tm_el, "actual-notes").text = str(nslice.tuplet_ratio[0])
        ET.SubElement(tm_el, "normal-notes").text = str(nslice.tuplet_ratio[1])

    if stem_dir and nslice.kind == "note":
        ET.SubElement(note_el, "stem").text = stem_dir

    if staff_num:
        ET.SubElement(note_el, "staff").text = staff_num

    if nslice.beam_state:
        beam_el = ET.SubElement(note_el, "beam", number=str(nslice.beam_level))
        beam_el.text = nslice.beam_state

    # Notations (tied / slur / tuplet)
    if nslice.tie_stop or nslice.tie_start or nslice.slur_start or nslice.slur_stop or nslice.tuplet_start or nslice.tuplet_stop:
        not_el = ET.SubElement(note_el, "notations")
        if nslice.tie_stop:
            ET.SubElement(not_el, "tied", type="stop")
        if nslice.tie_start:
            ET.SubElement(not_el, "tied", type="start")
        if nslice.slur_start:
            ET.SubElement(not_el, "slur", type="start", number="1")
        if nslice.slur_stop:
            ET.SubElement(not_el, "slur", type="stop", number="1")
        if nslice.tuplet_start:
            ET.SubElement(not_el, "tuplet", type="start", bracket="yes")
        if nslice.tuplet_stop:
            ET.SubElement(not_el, "tuplet", type="stop")

    # Lyrics
    for verse in sorted(nslice.lyrics.keys()):
        syl = nslice.lyrics[verse]
        if syl.skip or not syl.text:
            continue
        lyr_attrs = {"number": str(verse)}
        if lyric_placement:
            lyr_attrs["placement"] = lyric_placement
        lyr_el = ET.SubElement(note_el, "lyric", **lyr_attrs)
        ET.SubElement(lyr_el, "syllabic").text = syl.syllabic
        ET.SubElement(lyr_el, "text").text = syl.text
        if syl.extend:
            ET.SubElement(lyr_el, "extend")


def _serialize_musicxml(root: ET.Element) -> str:
    rough = ET.tostring(root, encoding="utf-8")
    reparsed = minidom.parseString(rough)
    pretty = reparsed.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")
    # Inject MusicXML 4.0 DOCTYPE right after XML declaration
    lines = pretty.splitlines()
    doctype = (
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">'
    )
    if lines and lines[0].startswith("<?xml"):
        lines.insert(1, doctype)
    return "\n".join(lines) + "\n"


def compile_dsl_to_musicxml(
    score: ScoreDSL,
    layout: str = "short_satb",
    tb_octave_shift: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    """Compile a ScoreDSL into MusicXML 4.0 (short_satb 2-staff SA/TB or open_satb 4-staff)."""
    key_info = parse_key_signature(score.key, mode_override=score.mode)
    time_sig = parse_time_signature(score.time_sig)
    tempo_bpm = parse_tempo(score.tempo)
    warnings: List[str] = []

    active_voices = [v for v in ("S", "A", "T", "B") if score.measures_by_voice.get(v)]
    if not active_voices:
        raise ValueError("No voice measures found in Not Angka input (expected S:, A:, T:, or B:).")

    total_measures = max(len(score.measures_by_voice[v]) for v in active_voices)
    pickup_ticks = _detect_pickup_ticks(score.measures_by_voice, active_voices, time_sig)
    raw_measure_counts = {v: len(score.measures_by_voice[v]) for v in active_voices}

    # Build per-measure time signature and key signature schedules (supports mid-piece modulations)
    measure_time_sigs: List[TimeSignature] = []
    cur_ts = time_sig
    for m_idx in range(total_measures):
        if m_idx in score.time_sigs_by_measure:
            cur_ts = parse_time_signature(score.time_sigs_by_measure[m_idx])
        measure_time_sigs.append(cur_ts)

    measure_keys: List[KeyInfo] = []
    cur_key = key_info
    for m_idx in range(total_measures):
        if m_idx in score.keys_by_measure:
            cand_key = parse_key_signature(score.keys_by_measure[m_idx], mode_override=score.mode)
            # Keep mid-score modulations in the nearest tonic octave (e.g. Bb3=58 -> G3=55, not G4=67)
            bm = cand_key.base_midi
            while bm - cur_key.base_midi > 6:
                bm -= 12
            while cur_key.base_midi - bm > 6:
                bm += 12
            cur_key = KeyInfo(
                tonic_pc=cand_key.tonic_pc,
                fifths=cand_key.fifths,
                mode=cand_key.mode,
                canonical_key=cand_key.canonical_key,
                base_midi=bm,
            )
        measure_keys.append(cur_key)

    resolved_by_voice: Dict[str, List[List[ResolvedEvent]]] = {}
    for v in ("S", "A", "T", "B"):
        if v in active_voices:
            resolved_by_voice[v] = _resolve_voice_measures(
                score.measures_by_voice[v],
                total_measures,
                time_sig,
                v,
                pickup_ticks,
                warnings,
                measure_time_sigs=measure_time_sigs,
            )

    # Attach shared lyrics onto primary upper voice (S if present, else first active voice)
    shared_target = "S" if "S" in resolved_by_voice else active_voices[0]
    for verse, chunks in sorted(score.lyrics_shared.items()):
        _attach_lyrics_to_voice(resolved_by_voice[shared_target], chunks, verse, warnings, f"Shared->{shared_target}")

    # Attach voice-specific lyrics (LS, LA, LT, LB)
    for v_name, v_verses in score.lyrics_by_voice.items():
        if v_name not in resolved_by_voice:
            continue
        for verse, chunks in sorted(v_verses.items()):
            _attach_lyrics_to_voice(resolved_by_voice[v_name], chunks, verse, warnings, v_name)

    key_diatonic_alters = {
        step: alter for _deg, (step, alter, _semi) in DEGREE_SCALE_BY_FIFTHS[key_info.fifths].items()
    }

    # Build MusicXML DOM
    root = ET.Element("score-partwise", version="4.0")

    work_el = ET.SubElement(root, "work")
    ET.SubElement(work_el, "work-title").text = score.title or "Not Angka Score"

    ident_el = ET.SubElement(root, "identification")
    if score.composer:
        creator_el = ET.SubElement(ident_el, "creator", type="composer")
        creator_el.text = score.composer
    if score.lyricist:
        lyr_el = ET.SubElement(ident_el, "creator", type="lyricist")
        lyr_el.text = score.lyricist
    enc_el = ET.SubElement(ident_el, "encoding")
    ET.SubElement(enc_el, "software").text = "Not Angka Importer"

    # Standard A4 page defaults so positioned <credit> elements render at exact top/bottom coordinates
    defaults_el = ET.SubElement(root, "defaults")
    scaling_el = ET.SubElement(defaults_el, "scaling")
    ET.SubElement(scaling_el, "millimeters").text = "7.056"
    ET.SubElement(scaling_el, "tenths").text = "40"
    pl_el = ET.SubElement(defaults_el, "page-layout")
    ET.SubElement(pl_el, "page-height").text = "1683.78"
    ET.SubElement(pl_el, "page-width").text = "1190.55"
    pm_el = ET.SubElement(pl_el, "page-margins", type="both")
    for m_tag in ("left-margin", "right-margin", "top-margin", "bottom-margin"):
        ET.SubElement(pm_el, m_tag).text = "85.04"

    # Positioned header credits (Title, Subtitle, Composer, Lyricist)
    if score.title:
        c_title = ET.SubElement(root, "credit", page="1")
        ET.SubElement(c_title, "credit-type").text = "title"
        ET.SubElement(
            c_title,
            "credit-words",
            **{
                "default-x": "595.3",
                "default-y": "1598.7",
                "justify": "center",
                "valign": "top",
                "font-size": "22",
            },
        ).text = score.title
    if score.subtitle:
        c_sub = ET.SubElement(root, "credit", page="1")
        ET.SubElement(c_sub, "credit-type").text = "subtitle"
        ET.SubElement(
            c_sub,
            "credit-words",
            **{
                "default-x": "595.3",
                "default-y": "1548.0",
                "justify": "center",
                "valign": "top",
                "font-size": "13",
            },
        ).text = score.subtitle
    right_credits = [ln for ln in (score.composer, score.lyricist) if ln]
    if right_credits:
        c_comp = ET.SubElement(root, "credit", page="1")
        ET.SubElement(c_comp, "credit-type").text = "composer"
        ET.SubElement(
            c_comp,
            "credit-words",
            **{
                "default-x": "1105.5",
                "default-y": "1510.0",
                "justify": "right",
                "valign": "top",
                "font-size": "10",
            },
        ).text = "\n".join(right_credits)

    if score.footer_verses:
        # Group lines into numbered stanzas in one clean <credit> block (MuseScore stacks multiple lyrics credits)
        stanzas: List[List[str]] = []
        for ln in score.footer_verses:
            if re.match(r"^[1-9]\s*[-–.)]", ln) or not stanzas:
                stanzas.append([ln])
            else:
                stanzas[-1].append(ln)

        c_all = ET.SubElement(root, "credit", page="1")
        ET.SubElement(c_all, "credit-type").text = "lyrics"
        ET.SubElement(
            c_all,
            "credit-words",
            **{
                "default-x": "85.0",
                "default-y": "285.0",
                "justify": "left",
                "valign": "top",
                "font-size": "9.5",
            },
        ).text = "\n\n".join("\n".join(st) for st in stanzas)

    part_list_el = ET.SubElement(root, "part-list")
    pg_start = ET.SubElement(part_list_el, "part-group", type="start", number="1")
    ET.SubElement(pg_start, "group-symbol").text = "bracket"
    ET.SubElement(pg_start, "group-barline").text = "yes"

    def _add_score_part(pid: str, name: str, abbr: str, sound: str = "voice.vocals") -> None:
        sp = ET.SubElement(part_list_el, "score-part", id=pid)
        ET.SubElement(sp, "part-name").text = name
        ET.SubElement(sp, "part-abbreviation").text = abbr
        si = ET.SubElement(sp, "score-instrument", id=f"{pid}-I1")
        ET.SubElement(si, "instrument-name").text = "Choir"
        ET.SubElement(si, "instrument-sound").text = sound
        mi = ET.SubElement(sp, "midi-instrument", id=f"{pid}-I1")
        ET.SubElement(mi, "midi-program").text = "53"

    if layout == "open_satb":
        voice_defs = [
            ("P1", "Soprano", "S", "S", "G", "2", None),
            ("P2", "Alto", "A", "A", "G", "2", None),
            ("P3", "Tenor", "T", "T", "G", "2", "-1"),
            ("P4", "Bass", "B", "B", "F", "4", None),
        ]
        active_parts = [vd for vd in voice_defs if vd[3] in resolved_by_voice]
        for pid, pname, pabbr, _v, _cs, _cl, _co in active_parts:
            _add_score_part(pid, pname, pabbr)
        ET.SubElement(part_list_el, "part-group", type="stop", number="1")

        for pid, _pname, _pabbr, v_name, clef_sign, clef_line, clef_oct in active_parts:
            part_el = ET.SubElement(root, "part", id=pid)
            for m_idx in range(total_measures):
                m_attrs: Dict[str, str] = {"number": str(m_idx + 1)}
                if m_idx == 0 and pickup_ticks is not None:
                    m_attrs["implicit"] = "yes"
                m_el = ET.SubElement(part_el, "measure", **m_attrs)

                m_ts = measure_time_sigs[m_idx]
                m_key = measure_keys[m_idx]
                m_diatonic_alters = {
                    step: alter for _deg, (step, alter, _semi) in DEGREE_SCALE_BY_FIFTHS[m_key.fifths].items()
                }
                if m_idx == 0:
                    attr_el = ET.SubElement(m_el, "attributes")
                    ET.SubElement(attr_el, "divisions").text = str(DIVISIONS)
                    key_el = ET.SubElement(attr_el, "key")
                    ET.SubElement(key_el, "fifths").text = str(m_key.fifths)
                    ET.SubElement(key_el, "mode").text = m_key.mode
                    time_el = ET.SubElement(attr_el, "time")
                    ET.SubElement(time_el, "beats").text = str(m_ts.beats)
                    ET.SubElement(time_el, "beat-type").text = str(m_ts.beat_type)
                    clef_el = ET.SubElement(attr_el, "clef")
                    ET.SubElement(clef_el, "sign").text = clef_sign
                    ET.SubElement(clef_el, "line").text = clef_line
                    if clef_oct:
                        ET.SubElement(clef_el, "clef-octave-change").text = clef_oct
                    if pid == active_parts[0][0] and tempo_bpm is not None:
                        _append_tempo_direction(m_el, tempo_bpm)
                else:
                    key_changed = m_key.canonical_key != measure_keys[m_idx - 1].canonical_key
                    ts_changed = m_ts.canonical != measure_time_sigs[m_idx - 1].canonical
                    if key_changed or ts_changed:
                        attr_el = ET.SubElement(m_el, "attributes")
                        if key_changed:
                            key_el = ET.SubElement(attr_el, "key")
                            ET.SubElement(key_el, "fifths").text = str(m_key.fifths)
                            ET.SubElement(key_el, "mode").text = m_key.mode
                        if ts_changed:
                            time_el = ET.SubElement(attr_el, "time")
                            ET.SubElement(time_el, "beats").text = str(m_ts.beats)
                            ET.SubElement(time_el, "beat-type").text = str(m_ts.beat_type)

                acc_state: Dict[Tuple[str, int], int] = {}
                slices = _events_to_slices(
                    resolved_by_voice[v_name][m_idx],
                    m_key,
                    v_name,
                    m_ts,
                    tb_octave_shift,
                )
                for sl in slices:
                    _append_note_element(m_el, sl, "1", None, None, acc_state, m_diatonic_alters)

                if m_idx == total_measures - 1:
                    bl_el = ET.SubElement(m_el, "barline", location="right")
                    ET.SubElement(bl_el, "bar-style").text = "light-heavy"
    else:
        # Default: short_satb (2 staves: P1 = S+A treble, P2 = T+B bass)
        has_sa = ("S" in resolved_by_voice) or ("A" in resolved_by_voice)
        has_tb = ("T" in resolved_by_voice) or ("B" in resolved_by_voice)
        if has_sa:
            _add_score_part("P1", "Soprano\nAlto", "S\nA")
        if has_tb:
            _add_score_part("P2", "Tenor\nBass", "T\nB")
        ET.SubElement(part_list_el, "part-group", type="stop", number="1")

        staff_groups: List[Tuple[str, List[Tuple[str, str, str]], str, str]] = []
        if has_sa:
            sa_voices = []
            if "S" in resolved_by_voice:
                sa_voices.append(("S", "1", "up"))
            if "A" in resolved_by_voice:
                sa_voices.append(("A", "2", "down"))
            staff_groups.append(("P1", sa_voices, "G", "2"))
        if has_tb:
            tb_voices = []
            if "T" in resolved_by_voice:
                tb_voices.append(("T", "1", "up"))
            if "B" in resolved_by_voice:
                tb_voices.append(("B", "2", "down"))
            staff_groups.append(("P2", tb_voices, "F", "4"))

        for group_idx, (pid, voices_in_part, clef_sign, clef_line) in enumerate(staff_groups):
            part_el = ET.SubElement(root, "part", id=pid)
            for m_idx in range(total_measures):
                m_attrs = {"number": str(m_idx + 1)}
                if m_idx == 0 and pickup_ticks is not None:
                    m_attrs["implicit"] = "yes"
                m_el = ET.SubElement(part_el, "measure", **m_attrs)

                m_ts = measure_time_sigs[m_idx]
                m_key = measure_keys[m_idx]
                m_diatonic_alters = {
                    step: alter for _deg, (step, alter, _semi) in DEGREE_SCALE_BY_FIFTHS[m_key.fifths].items()
                }
                if m_idx == 0:
                    attr_el = ET.SubElement(m_el, "attributes")
                    ET.SubElement(attr_el, "divisions").text = str(DIVISIONS)
                    key_el = ET.SubElement(attr_el, "key")
                    ET.SubElement(key_el, "fifths").text = str(m_key.fifths)
                    ET.SubElement(key_el, "mode").text = m_key.mode
                    time_el = ET.SubElement(attr_el, "time")
                    ET.SubElement(time_el, "beats").text = str(m_ts.beats)
                    ET.SubElement(time_el, "beat-type").text = str(m_ts.beat_type)
                    clef_el = ET.SubElement(attr_el, "clef")
                    ET.SubElement(clef_el, "sign").text = clef_sign
                    ET.SubElement(clef_el, "line").text = clef_line
                    if group_idx == 0 and tempo_bpm is not None:
                        _append_tempo_direction(m_el, tempo_bpm)
                else:
                    key_changed = m_key.canonical_key != measure_keys[m_idx - 1].canonical_key
                    ts_changed = m_ts.canonical != measure_time_sigs[m_idx - 1].canonical
                    if key_changed or ts_changed:
                        attr_el = ET.SubElement(m_el, "attributes")
                        if key_changed:
                            key_el = ET.SubElement(attr_el, "key")
                            ET.SubElement(key_el, "fifths").text = str(m_key.fifths)
                            ET.SubElement(key_el, "mode").text = m_key.mode
                        if ts_changed:
                            time_el = ET.SubElement(attr_el, "time")
                            ET.SubElement(time_el, "beats").text = str(m_ts.beats)
                            ET.SubElement(time_el, "beat-type").text = str(m_ts.beat_type)

                acc_state: Dict[Tuple[str, int], int] = {}
                measure_dur = pickup_ticks if (m_idx == 0 and pickup_ticks is not None) else m_ts.measure_ticks
                # Omit voice 2 (A/B) in solo/unison measures where only voice 1 (S/T) has content
                active_in_meas = [
                    (vn, vnum, vstem)
                    for (vn, vnum, vstem) in voices_in_part
                    if (vnum == "1")
                    or (m_idx < raw_measure_counts.get(vn, 0) and bool(score.measures_by_voice[vn][m_idx]))
                ]
                stem_override = len(active_in_meas) > 1

                # When both voices on a short_satb staff have lyrics in this measure, place voice 1 above
                # and voice 2 below so MuseScore does not stack them on top of each other.
                dual_lyrics_in_meas = (
                    len(active_in_meas) == 2
                    and any(ev.lyrics for ev in resolved_by_voice[active_in_meas[0][0]][m_idx])
                    and any(ev.lyrics for ev in resolved_by_voice[active_in_meas[1][0]][m_idx])
                )

                for v_idx, (v_name, v_num, v_stem) in enumerate(active_in_meas):
                    if v_idx > 0:
                        bk_el = ET.SubElement(m_el, "backup")
                        ET.SubElement(bk_el, "duration").text = str(measure_dur)
                    slices = _events_to_slices(
                        resolved_by_voice[v_name][m_idx],
                        m_key,
                        v_name,
                        m_ts,
                        tb_octave_shift,
                    )
                    l_place = ("above" if v_num == "1" else "below") if dual_lyrics_in_meas else None
                    for sl in slices:
                        _append_note_element(
                            m_el,
                            sl,
                            v_num,
                            None,
                            v_stem if stem_override else None,
                            acc_state,
                            m_diatonic_alters,
                            lyric_placement=l_place,
                        )

                if m_idx == total_measures - 1:
                    bl_el = ET.SubElement(m_el, "barline", location="right")
                    ET.SubElement(bl_el, "bar-style").text = "light-heavy"

    xml_str = _serialize_musicxml(root)
    report: Dict[str, Any] = {
        "measures": total_measures,
        "voices": active_voices,
        "fifths": key_info.fifths,
        "mode": key_info.mode,
        "canonical_key": key_info.canonical_key,
        "time_sig": time_sig.canonical,
        "tempo_bpm": tempo_bpm,
        "pickup_ticks": pickup_ticks,
        "layout": layout,
        "warnings": warnings,
    }
    return xml_str, report


def _append_tempo_direction(measure_el: ET.Element, bpm: int) -> None:
    dir_el = ET.SubElement(measure_el, "direction", placement="above")
    dt_el = ET.SubElement(dir_el, "direction-type")
    met_el = ET.SubElement(dt_el, "metronome")
    ET.SubElement(met_el, "beat-unit").text = "quarter"
    ET.SubElement(met_el, "per-minute").text = str(bpm)
    ET.SubElement(dir_el, "sound", tempo=str(bpm))
