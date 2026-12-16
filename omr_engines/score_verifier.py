"""Post-reconciliation verification and auto-correction for MusicXML scores."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import xml.etree.ElementTree as ET

from omr_engines.spatial_reconciler import attacked_notes_in_measure

DEFAULT_LEXICON: frozenset[str] = frozenset({
    "alleluia", "amen", "ave", "maria", "gratia", "plena", "dominus", "tecum",
    "benedicta", "sanctus", "gloria", "kyrie", "eleison", "christe", "agnus",
    "dei", "dona", "nobis", "pacem", "credo", "pater", "noster", "laudate",
    "cantate", "domino", "canticum", "novum", "magnificat", "anima", "mea",
    "seigneur", "dieu", "amour", "chantez", "gloire", "paix", "coeur", "ciel",
    "terre", "lumiere", "nuit", "jour", "esprit", "grace", "merci", "saint",
    "lord", "god", "love", "peace", "sing", "praise", "holy", "heaven",
    "earth", "light", "night", "day", "spirit", "heart", "soul", "king",
    "allegro", "andante", "adagio", "largo", "moderato", "presto", "cresc", "dim",
})


@dataclass(frozen=True)
class VerificationReport:
    """Summary of automatic score verification and repairs."""

    rhythm_issues: int = 0
    lyric_adjustments: int = 0
    lyric_issues: int = 0
    lexical_fixes: int = 0
    uncertain_marks: int = 0


def _check_measure_rhythm(measure_el: ET.Element, divisions: int, beats: int, beat_type: int) -> bool:
    if measure_el.get("implicit") == "yes" or measure_el.find("./note/rest[@measure='yes']") is not None:
        return True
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
    if not voice_totals:
        return True
    expected = divisions * beats * (4.0 / max(1, beat_type))
    primary = voice_totals.get("1", next(iter(voice_totals.values())))
    if measure_el.get("number") == "1" and 0.0 < primary < expected - 0.01:
        measure_el.set("implicit", "yes")
        return True
    return abs(primary - expected) <= 0.01


def _split_syllable_text(text: str, allow_heuristic: bool = True) -> tuple[str, str] | None:
    for sep in ("-", " "):
        if sep in text and len(text) >= 3:
            parts = [p for p in text.split(sep, 1) if p]
            if len(parts) == 2:
                return parts[0], parts[1]
    if not allow_heuristic or len(text) < 6:
        return None
    m = re.search(r"[aeiouyàâäéèêëîïôöùûü][^aeiouyàâäéèêëîïôöùûü]+(?=[aeiouyàâäéèêëîïôöùûü])", text, re.I)
    if m:
        cut = max(2, m.start() + 1)
        if 1 <= cut < len(text):
            return text[:cut], text[cut:]
    return None


def _repair_measure_lyrics(measure_el: ET.Element, staff_number: int | None = None) -> tuple[int, bool]:
    if staff_number is None:
        staves = sorted({int((n.findtext("staff") or "1").strip()) for n in measure_el.findall("note") if (n.findtext("staff") or "1").strip().isdigit()})
        if len(staves) > 1:
            adj, ok = 0, True
            for st in staves:
                a, s_ok = _repair_measure_lyrics(measure_el, staff_number=st)
                adj, ok = adj + a, ok and s_ok
            return adj, ok
    attacked = attacked_notes_in_measure(measure_el, staff_number=staff_number)
    st_str = str(staff_number) if staff_number is not None else None
    verse_notes = [
        (n, l_el)
        for n in measure_el.findall("note")
        if st_str is None or (n.findtext("staff") or "1").strip() == st_str
        for l_el in n.findall("lyric")
        if l_el.get("number", "1") == "1" and l_el.get("placement") != "above" and (l_el.findtext("text") or "").strip()
    ]
    if not verse_notes:
        return 0, True
    diff = len(attacked) - len(verse_notes)
    if diff == 0:
        return 0, True

    if diff > 0:
        if diff == 1:
            labelled = {id(n) for n, _ in verse_notes}
            target_note = next((n for n in attacked if id(n) not in labelled), None)
            if target_note is not None:
                for _, lyr_el in verse_notes:
                    parts = _split_syllable_text((lyr_el.findtext("text") or "").strip(), allow_heuristic=False)
                    if parts is None:
                        continue
                    old_role = lyr_el.findtext("syllabic", "single")
                    if (t_el := lyr_el.find("text")) is not None:
                        t_el.text = parts[0]
                    s_el = lyr_el.find("syllabic")
                    if s_el is None:
                        s_el = ET.Element("syllabic")
                        lyr_el.insert(0, s_el)
                    s_el.text = "middle" if old_role in {"middle", "end"} else "begin"
                    new_lyr = ET.SubElement(target_note, "lyric", number="1")
                    ET.SubElement(new_lyr, "syllabic").text = "middle" if old_role in {"begin", "middle"} else "end"
                    ET.SubElement(new_lyr, "text").text = parts[1]
                    return 1, True
        return 0, True

    if diff == -1 and len(verse_notes) >= 2:
        for idx in range(len(verse_notes) - 1):
            _, l1 = verse_notes[idx]
            n2, l2 = verse_notes[idx + 1]
            t1, t2 = (l1.findtext("text") or "").strip(), (l2.findtext("text") or "").strip()
            if len(t1) <= 3 or len(t2) <= 3:
                t_el = l1.find("text")
                if t_el is not None:
                    t_el.text = t1 + t2
                s1 = l1.find("syllabic")
                if s1 is not None and l2.findtext("syllabic", "single") == "end":
                    s1.text = "single" if s1.text == "begin" else "end"
                n2.remove(l2)
                return 1, True
    return 0, False


def _lexical_repair(root: ET.Element, vocab: frozenset[str]) -> int:
    vocab_map = {w.lower(): w for w in vocab if len(w) >= 3}
    fixes = 0
    for part in root.findall("part"):
        seq = [
            el for el in part.iter("lyric")
            if el.get("number", "1") == "1" and (el.findtext("text") or "").strip()
        ]
        i = 0
        while i < len(seq):
            group = [seq[i]]
            if seq[i].findtext("syllabic", "single") == "begin":
                j = i + 1
                while j < len(seq) and seq[j].findtext("syllabic", "single") == "middle":
                    j += 1
                if j < len(seq) and seq[j].findtext("syllabic", "single") == "end":
                    group = seq[i : j + 1]
                    i = j + 1
                else:
                    i += 1
            else:
                i += 1
            parts = [(el.findtext("text") or "").strip() for el in group]
            joined = "".join(parts)
            if len(joined) < 4 or joined.lower() in vocab_map:
                continue
            best = max(
                ((SequenceMatcher(None, joined.lower(), cl).ratio(), cw) for cl, cw in vocab_map.items() if abs(len(cl) - len(joined)) <= 1),
                default=(0.0, ""),
            )
            if best[0] >= 0.80:
                total = max(1, sum(len(p) for p in parts))
                pos = 0
                for k, (el, old_p) in enumerate(zip(group, parts)):
                    new_p = best[1][pos:] if k == len(group) - 1 else best[1][pos : pos + max(1, round(len(best[1]) * len(old_p) / total))]
                    pos += len(new_p)
                    if new_p and new_p.lower() != old_p.lower() and (t_el := el.find("text")) is not None:
                        t_el.text = new_p
                        fixes += 1
    return fixes


def verify_and_repair_score(
    root: ET.Element,
    vocabulary: set[str] | None = None,
    mark_uncertain: bool = False,
    skip_lexical: bool = False,
) -> VerificationReport:
    """Verify rhythm and lyric alignment, apply local repairs, and optionally mark uncertain measures."""
    rhythm_issues = lyric_adj = lyric_issues = marks = 0
    vocab = DEFAULT_LEXICON | frozenset(vocabulary or ())
    for part in root.findall("part"):
        divisions, beats, beat_type = 1, 4, 4
        for measure in part.findall("measure"):
            attr = measure.find("attributes")
            if attr is not None:
                if (dt := attr.findtext("divisions")) and dt.isdigit():
                    divisions = max(1, int(dt))
                if (te := attr.find("time")) is not None:
                    if (bt := te.findtext("beats")) and bt.isdigit():
                        beats = max(1, int(bt))
                    if (bty := te.findtext("beat-type")) and bty.isdigit():
                        beat_type = max(1, int(bty))
            reasons: list[str] = []
            if not _check_measure_rhythm(measure, divisions, beats, beat_type):
                rhythm_issues += 1
                reasons.append("rhythm")
            adj, aligned = _repair_measure_lyrics(measure)
            lyric_adj += adj
            if not aligned:
                lyric_issues += 1
                reasons.append("lyrics")
            if mark_uncertain and reasons and not any((w.text or "").startswith("@check:") for w in measure.findall("./direction/direction-type/words")):
                d_el = ET.Element("direction", placement="above")
                w_el = ET.SubElement(ET.SubElement(d_el, "direction-type"), "words", color="#C0392B")
                w_el.text = f"@check: {', '.join(reasons)}"
                measure.insert(0, d_el)
                marks += 1

    return VerificationReport(
        rhythm_issues=rhythm_issues,
        lyric_adjustments=lyric_adj,
        lyric_issues=lyric_issues,
        lexical_fixes=0 if skip_lexical else _lexical_repair(root, vocab),
        uncertain_marks=marks,
    )
