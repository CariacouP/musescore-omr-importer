"""Intermediate Not Angka DSL representation, parser, and formatter."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class NotAngkaToken:
    kind: str  # "note" | "rest" | "dot"
    deg: int = 0  # 1..7 for note
    alt: int = 0  # -1 flat (\), 0 natural, +1 sharp (/)
    oct: int = 0  # -2..+2 octave dots
    beam_level: int = 0  # 0=beat unit, 1=half-beat, 2=quarter-beat, etc.
    beam_group_id: Optional[int] = None
    slur_start: bool = False
    slur_stop: bool = False
    tuplet_ratio: Optional[Tuple[int, int]] = None  # e.g. (3, 2)
    tuplet_start: bool = False
    tuplet_stop: bool = False


@dataclass
class LyricSyllable:
    text: str = ""
    syllabic: str = "single"  # "single" | "begin" | "middle" | "end"
    extend: bool = False
    skip: bool = False


@dataclass
class ScoreDSL:
    title: str = "Not Angka Score"
    subtitle: str = ""
    composer: str = ""
    lyricist: str = ""
    key: str = "1 = C"
    mode: str = "major"
    time_sig: str = "4/4"
    tempo: str = ""
    measures_by_voice: Dict[str, List[List[NotAngkaToken]]] = field(
        default_factory=lambda: {"S": [], "A": [], "T": [], "B": []}
    )
    lyrics_shared: Dict[int, List[List[LyricSyllable]]] = field(default_factory=dict)
    lyrics_by_voice: Dict[str, Dict[int, List[List[LyricSyllable]]]] = field(default_factory=dict)
    time_sigs_by_measure: Dict[int, str] = field(default_factory=dict)
    keys_by_measure: Dict[int, str] = field(default_factory=dict)
    footer_verses: List[str] = field(default_factory=list)


def normalize_ocr_text(raw: str) -> str:
    """Normalize common Unicode OCR quirks into canonical ASCII Not Angka DSL symbols."""
    if not raw:
        return ""
    replacements = {
        "\u00b7": ".",  # middle dot ·
        "\u2022": ".",  # bullet •
        "\u22c5": ".",  # dot operator ⋅
        "\u2027": ".",  # hyphenation point ‧
        "\u2013": "-",  # en dash –
        "\u2014": "-",  # em dash —
        "\u2212": "-",  # minus sign −
        "\u2502": "|",  # box vertical │
        "\uff5c": "|",  # fullwidth vertical line ｜
        "\u2018": "'",  # left single quote ‘
        "\u2019": "'",  # right single quote ’
        "\u2032": "'",  # prime ′
        "\u2033": "''",  # double prime ″
        "\u02bc": "'",
        "\uff0f": "/",  # fullwidth slash ／
        "\uff3c": "\\",  # fullwidth backslash ＼
        "\u2215": "/",
        "\u29f5": "\\",
        "\u201c": "\"",
        "\u201d": "\"",
    }
    out = raw
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    # Strip markdown fences if an LLM returned ``` ... ```
    out = re.sub(r"^\s*```[a-zA-Z0-9_-]*\s*$", "", out, flags=re.MULTILINE)
    return out


def _split_measures_raw(body: str) -> List[str]:
    """Split a voice or barline-aligned lyric line into measure chunks."""
    cleaned = body.strip()
    # Strip trailing final barline "|." only at end of line; preserve "| ." (barline + leading dot)
    cleaned = re.sub(r"\|\.\s*$", "|", cleaned)
    cleaned = re.sub(r"\|\||:\||\|:", "|", cleaned)
    parts = cleaned.split("|")
    if parts and parts[0].strip() == "":
        parts = parts[1:]
    if parts and parts[-1].strip() == "":
        parts = parts[:-1]
    return [p.strip() for p in parts]


def _parse_single_note_or_rest(chunk: str) -> Optional[NotAngkaToken]:
    """Parse a single note/rest token such as '5', '4/', '3\\', '1\'', '6,', '5,\'', '0', '.'."""
    if not chunk:
        return None
    if chunk == "." or chunk == "-":
        return NotAngkaToken(kind="dot")
    if chunk == "0":
        return NotAngkaToken(kind="rest")

    m = re.match(r"^([1-7])([/\\#b',]*)$", chunk)
    if not m:
        return None
    deg = int(m.group(1))
    suffix = m.group(2)
    alt = 0
    oct_val = 0
    for ch in suffix:
        if ch in ("/", "#"):
            alt = 1
        elif ch in ("\\", "b"):
            alt = -1
        elif ch == "'":
            oct_val += 1
        elif ch == ",":
            oct_val -= 1
    return NotAngkaToken(kind="note", deg=deg, alt=alt, oct=oct_val)


def tokenize_measure(measure_str: str, next_group_id: List[int]) -> List[NotAngkaToken]:
    """Tokenize one measure of Not Angka symbols into NotAngkaToken objects."""
    s = normalize_ocr_text(measure_str).strip()
    if not s:
        return []

    tokens: List[NotAngkaToken] = []
    bracket_stack: List[int] = []  # stores beam_group_id per active beam bracket
    underscore_level1_open = False
    underscore_level2_open = False
    slur_depth = 0
    slur_pending_start = False
    tuplet_active = False
    tuplet_pending_start = False
    tuplet_ratio: Optional[Tuple[int, int]] = None

    def current_beam_level() -> int:
        lvl = len(bracket_stack)
        if underscore_level1_open:
            lvl += 1
        if underscore_level2_open:
            lvl += 2
        return lvl

    def current_beam_group() -> Optional[int]:
        if bracket_stack:
            return bracket_stack[-1]
        return None

    def alloc_group() -> int:
        gid = next_group_id[0]
        next_group_id[0] += 1
        return gid

    underscore_group_1: Optional[int] = None
    underscore_group_2: Optional[int] = None

    i = 0
    n = len(s)
    while i < n:
        ch = s[i]

        if ch.isspace():
            i += 1
            continue

        # Triplet prefix 3(...)
        if ch == "3" and i + 1 < n and s[i + 1] == "(":
            tuplet_active = True
            tuplet_pending_start = True
            tuplet_ratio = (3, 2)
            i += 2
            continue

        if ch == "(":
            slur_depth += 1
            slur_pending_start = True
            i += 1
            continue

        if ch == ")":
            if tuplet_active and slur_depth == 0:
                tuplet_active = False
                tuplet_ratio = None
                for tok in reversed(tokens):
                    if tok.kind in ("note", "rest"):
                        tok.tuplet_stop = True
                        break
            else:
                if slur_depth > 0:
                    slur_depth -= 1
                for tok in reversed(tokens):
                    if tok.kind in ("note", "rest"):
                        tok.slur_stop = True
                        break
            i += 1
            continue

        if ch == "[":
            bracket_stack.append(alloc_group())
            i += 1
            continue

        if ch == "]":
            if bracket_stack:
                bracket_stack.pop()
            i += 1
            continue

        if ch == "_":
            if not underscore_level1_open:
                underscore_level1_open = True
                underscore_group_1 = alloc_group()
            else:
                underscore_level1_open = False
                underscore_group_1 = None
            i += 1
            continue

        if ch == "=":
            if not underscore_level2_open:
                underscore_level2_open = True
                underscore_group_2 = alloc_group()
            else:
                underscore_level2_open = False
                underscore_group_2 = None
            i += 1
            continue

        if ch == "." or ch == "-":
            tok = NotAngkaToken(
                kind="dot",
                beam_level=current_beam_level(),
                beam_group_id=(
                    current_beam_group()
                    or underscore_group_2
                    or underscore_group_1
                ),
                tuplet_ratio=tuplet_ratio if tuplet_active else None,
            )
            tokens.append(tok)
            i += 1
            continue

        if ch == "0":
            tok = NotAngkaToken(
                kind="rest",
                beam_level=current_beam_level(),
                beam_group_id=(
                    current_beam_group()
                    or underscore_group_2
                    or underscore_group_1
                ),
                tuplet_ratio=tuplet_ratio if tuplet_active else None,
                tuplet_start=tuplet_pending_start,
            )
            tuplet_pending_start = False
            tokens.append(tok)
            i += 1
            continue

        if ch in "1234567":
            j = i + 1
            while j < n and s[j] in "/\\#b',":
                j += 1
            parsed = _parse_single_note_or_rest(s[i:j])
            if parsed is not None:
                parsed.beam_level = current_beam_level()
                parsed.beam_group_id = (
                    current_beam_group()
                    or underscore_group_2
                    or underscore_group_1
                )
                if slur_pending_start:
                    parsed.slur_start = True
                    slur_pending_start = False
                if tuplet_active:
                    parsed.tuplet_ratio = tuplet_ratio
                    if tuplet_pending_start:
                        parsed.tuplet_start = True
                        tuplet_pending_start = False
                tokens.append(parsed)
                i = j
                continue

        # Skip unrecognized stray punctuation
        i += 1

    return tokens


def parse_lyric_tokens(raw_chunk: str) -> List[LyricSyllable]:
    """Parse a lyric chunk into LyricSyllable entries preserving hyphenation and melismas."""
    s = normalize_ocr_text(raw_chunk).strip()
    if not s:
        return []

    # Normalize spaces around hyphens: "Ma - ri - a" -> "Ma-ri-a", "ce -" -> "ce-"
    s = re.sub(r"\s+-\s+", "-", s)
    s = re.sub(r"\s+-\s*$", "-", s)
    # Trailing hyphen before space: "Ma- ria" -> "Ma-ria"
    s = re.sub(r"-\s+", "-", s)

    out: List[LyricSyllable] = []
    for word in re.split(r"[ \t]+", s):
        if not word or word == "-":
            continue
        if word in ("~", "*"):
            out.append(LyricSyllable(skip=True))
            continue
        if word in ("_", "__"):
            if out and not out[-1].skip:
                out[-1].extend = True
            else:
                out.append(LyricSyllable(skip=True))
            continue

        has_extend = False
        if word.endswith("__") and len(word) > 2:
            word = word[:-2]
            has_extend = True
        elif word.endswith("_") and len(word) > 1:
            word = word[:-1]
            has_extend = True

        # Split hyphenated word into begin / middle / end syllables
        if "-" in word and word != "-":
            parts = [p for p in word.split("-") if p]
            if len(parts) == 1:
                out.append(LyricSyllable(text=parts[0], syllabic="single", extend=has_extend))
            else:
                for idx, part in enumerate(parts):
                    if idx == 0:
                        syl_type = "begin"
                    elif idx == len(parts) - 1:
                        syl_type = "end"
                    else:
                        syl_type = "middle"
                    out.append(
                        LyricSyllable(
                            text=part,
                            syllabic=syl_type,
                            extend=(has_extend and idx == len(parts) - 1),
                        )
                    )
        else:
            out.append(LyricSyllable(text=word, syllabic="single", extend=has_extend))

    return out


def parse_dsl(text: str) -> ScoreDSL:
    """Parse a complete Not Angka DSL document into a ScoreDSL structure."""
    norm = normalize_ocr_text(text)
    score = ScoreDSL()
    next_group_id = [1]

    pending_shared_continuous: Dict[int, List[LyricSyllable]] = {}
    pending_voice_continuous: Dict[str, Dict[int, List[LyricSyllable]]] = {}
    barline_shared_verses: set[int] = set()
    barline_voice_verses: set[Tuple[str, int]] = set()
    system_start_measure = 0

    for raw_line in norm.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        if re.match(r"^\[System\s+\d+\]$", line, flags=re.IGNORECASE):
            system_start_measure = max((len(ms) for ms in score.measures_by_voice.values()), default=0)
            continue

        # Header metadata (or inline Time: / Key: / Key@<offset>: change inside a [System N] block)
        m_key_at = re.match(r"^Key@(\d+)\s*:\s*(.+)$", line, flags=re.IGNORECASE)
        if m_key_at:
            off = int(m_key_at.group(1))
            score.keys_by_measure[system_start_measure + off] = m_key_at.group(2).strip()
            continue

        m_hdr = re.match(r"^(Title|Subtitle|Composer|Lyricist|Key|Mode|Time|Tempo|VerseText)\s*:\s*(.*)$", line, flags=re.IGNORECASE)
        if m_hdr:
            k = m_hdr.group(1).lower()
            v = m_hdr.group(2).strip()
            if k == "title" and v:
                score.title = v
            elif k == "subtitle":
                score.subtitle = v
            elif k == "composer":
                score.composer = v
            elif k == "lyricist":
                score.lyricist = v
            elif k == "key" and v:
                cur_m = max((len(ms) for ms in score.measures_by_voice.values()), default=0)
                if cur_m > 0:
                    score.keys_by_measure[cur_m] = v
                else:
                    score.key = v
            elif k == "mode" and v:
                score.mode = v.lower()
            elif k == "time" and v:
                cur_m = max((len(ms) for ms in score.measures_by_voice.values()), default=0)
                if cur_m > 0:
                    score.time_sigs_by_measure[cur_m] = v
                else:
                    score.time_sig = v
            elif k == "tempo":
                score.tempo = v
            elif k == "versetext" and v:
                score.footer_verses.append(v)
            continue

        # Voice lines: S:, A:, T:, B:, or generic V1:..V4: / SA: / TB:
        m_voice = re.match(r"^(S|A|T|B|SA|TB|V[1-4])\s*:\s*(.*)$", line, flags=re.IGNORECASE)
        if m_voice:
            raw_v = m_voice.group(1).upper()
            v_alias = {"V1": "S", "V2": "A", "V3": "T", "V4": "B", "SA": "S", "TB": "T"}
            v_name = v_alias.get(raw_v, raw_v)
            body = m_voice.group(2).strip()
            measures_raw = _split_measures_raw(body) if "|" in body else [body]
            v_list = score.measures_by_voice[v_name]
            if len(v_list) < system_start_measure:
                v_list.extend([] for _ in range(system_start_measure - len(v_list)))
            for m_str in measures_raw:
                toks = tokenize_measure(m_str, next_group_id)
                v_list.append(toks)
            continue

        # Lyric lines: L:, L1:, L2:, LS:, LA:, LT:, LB:, SAT:, AT:
        m_lyr = re.match(r"^(L[1-9]?|L[SATB][1-9]?|SAT|AT)\s*:\s*(.*)$", line, flags=re.IGNORECASE)
        if m_lyr:
            tag = m_lyr.group(1).upper()
            body = m_lyr.group(2).strip()
            if not body:
                continue

            # Determine target voice & verse
            target_voice: Optional[str] = None
            verse = 1
            if tag in ("SAT", "AT"):
                target_voice = "S" if tag == "SAT" else "A"
            elif tag.startswith("L") and len(tag) >= 2 and tag[1] in "SATB":
                target_voice = tag[1]
                if len(tag) >= 3 and tag[2:].isdigit():
                    verse = int(tag[2:])
            elif tag.startswith("L") and len(tag) >= 2 and tag[1:].isdigit():
                verse = int(tag[1:])

            if "|" in body:
                chunks = _split_measures_raw(body)
                parsed_chunks = [parse_lyric_tokens(c) for c in chunks]
                if target_voice is None:
                    arr = score.lyrics_shared.setdefault(verse, [])
                    if len(arr) < system_start_measure:
                        arr.extend([] for _ in range(system_start_measure - len(arr)))
                    arr.extend(parsed_chunks)
                    barline_shared_verses.add(verse)
                else:
                    vdict = score.lyrics_by_voice.setdefault(target_voice, {})
                    arr = vdict.setdefault(verse, [])
                    if len(arr) < system_start_measure:
                        arr.extend([] for _ in range(system_start_measure - len(arr)))
                    arr.extend(parsed_chunks)
                    barline_voice_verses.add((target_voice, verse))
            else:
                syls = parse_lyric_tokens(body)
                if target_voice is None:
                    pending_shared_continuous.setdefault(verse, []).extend(syls)
                else:
                    vdict = pending_voice_continuous.setdefault(target_voice, {})
                    vdict.setdefault(verse, []).extend(syls)

    # Pad barline-aligned lyric lists to total measure count so per-measure alignment holds
    # even when a voice only has lyrics on a subset of systems (e.g., staggered entries).
    total_measures = max((len(ms) for ms in score.measures_by_voice.values()), default=0)
    if total_measures > 0:
        for verse in barline_shared_verses:
            arr = score.lyrics_shared.get(verse)
            if arr is not None and len(arr) < total_measures:
                arr.extend([] for _ in range(total_measures - len(arr)))
        for v_name, verse in barline_voice_verses:
            arr = score.lyrics_by_voice.get(v_name, {}).get(verse)
            if arr is not None and len(arr) < total_measures:
                arr.extend([] for _ in range(total_measures - len(arr)))

    # Store continuous lyrics under measure index -1 sentinel in a dedicated list
    # represented as [all_syllables] when per-measure chunks weren't provided
    for verse, syls in pending_shared_continuous.items():
        if syls:
            score.lyrics_shared.setdefault(verse, []).append(syls)
    for v_name, vdict in pending_voice_continuous.items():
        for verse, syls in vdict.items():
            if syls:
                score.lyrics_by_voice.setdefault(v_name, {}).setdefault(verse, []).append(syls)

    return score


def format_token(tok: NotAngkaToken) -> str:
    """Format a single NotAngkaToken back to canonical Not Angka text."""
    if tok.kind == "dot":
        return "."
    if tok.kind == "rest":
        return "0"
    s = str(tok.deg)
    if tok.alt > 0:
        s += "/"
    elif tok.alt < 0:
        s += "\\"
    if tok.oct > 0:
        s += "'" * tok.oct
    elif tok.oct < 0:
        s += "," * (-tok.oct)
    return s


def format_measure(tokens: List[NotAngkaToken]) -> str:
    """Format one measure's tokens into readable Not Angka DSL with _..._ / =...= beams."""
    parts: List[str] = []
    cur_level = 0
    for tok in tokens:
        lvl = tok.beam_level
        if lvl != cur_level:
            # Close previous beam markers
            if cur_level == 2:
                parts.append("=")
            elif cur_level == 1:
                parts.append("_")
            # Open new beam markers
            if lvl == 1:
                parts.append("_")
            elif lvl >= 2:
                parts.append("=")
            cur_level = lvl
        sym = format_token(tok)
        if tok.slur_start:
            sym = "(" + sym
        if tok.slur_stop:
            sym = sym + ")"
        parts.append(sym)
    if cur_level == 2:
        parts.append("=")
    elif cur_level == 1:
        parts.append("_")
    out = " ".join(parts)
    # Clean spacing inside beam markers: "_ 2 3 _" -> "_2 3_"
    out = re.sub(r"_\s+", "_", out)
    out = re.sub(r"\s+_", "_", out)
    out = re.sub(r"=\s+", "=", out)
    out = re.sub(r"\s+=", "=", out)
    return out


def format_dsl(score: ScoreDSL, measures_per_system: int = 4) -> str:
    """Serialize a ScoreDSL into canonical human-editable Not Angka text."""
    lines: List[str] = [
        f"Title: {score.title}",
        f"Composer: {score.composer}" if score.composer else "Composer:",
        f"Key: {score.key}",
        f"Mode: {score.mode}",
        f"Time: {score.time_sig}",
    ]
    if score.tempo:
        lines.append(f"Tempo: {score.tempo}")
    lines.append("")

    max_m = max((len(v) for v in score.measures_by_voice.values()), default=0)
    if max_m == 0:
        return "\n".join(lines) + "\n"

    sys_idx = 1
    for start in range(0, max_m, measures_per_system):
        end = min(max_m, start + measures_per_system)
        lines.append(f"[System {sys_idx}]")
        for v_name in ("S", "A", "T", "B"):
            v_measures = score.measures_by_voice.get(v_name, [])
            if not v_measures:
                continue
            row_chunks = []
            for m_idx in range(start, end):
                toks = v_measures[m_idx] if m_idx < len(v_measures) else []
                row_chunks.append(format_measure(toks))
            lines.append(f"{v_name}: | " + " | ".join(row_chunks) + " |")

        for verse in sorted(score.lyrics_shared.keys()):
            l_measures = score.lyrics_shared[verse]
            if len(l_measures) >= max_m:
                l_chunks = []
                for m_idx in range(start, end):
                    syls = l_measures[m_idx]
                    l_chunks.append(_format_lyric_chunk(syls))
                prefix = "L:" if verse == 1 else f"L{verse}:"
                lines.append(f"{prefix} | " + " | ".join(l_chunks) + " |")
            elif sys_idx == 1:
                prefix = "L:" if verse == 1 else f"L{verse}:"
                flat = [s for m in l_measures for s in m]
                lines.append(f"{prefix} " + _format_lyric_chunk(flat))

        for v_name in ("S", "A", "T", "B"):
            v_lyr = score.lyrics_by_voice.get(v_name, {})
            for verse in sorted(v_lyr.keys()):
                l_measures = v_lyr[verse]
                prefix = f"L{v_name}:" if verse == 1 else f"L{v_name}{verse}:"
                if len(l_measures) >= max_m:
                    l_chunks = [_format_lyric_chunk(l_measures[m_idx]) for m_idx in range(start, end)]
                    lines.append(f"{prefix} | " + " | ".join(l_chunks) + " |")
                elif sys_idx == 1:
                    flat = [s for m in l_measures for s in m]
                    lines.append(f"{prefix} " + _format_lyric_chunk(flat))

        lines.append("")
        sys_idx += 1

    return "\n".join(lines)


def _format_lyric_chunk(syls: List[LyricSyllable]) -> str:
    out: List[str] = []
    buf = ""
    for syl in syls:
        if syl.skip:
            if buf:
                out.append(buf)
                buf = ""
            out.append("~")
            continue
        if syl.syllabic in ("begin", "middle"):
            buf += syl.text + "-"
        elif syl.syllabic == "end":
            buf += syl.text + ("__" if syl.extend else "")
            out.append(buf)
            buf = ""
        else:
            if buf:
                out.append(buf)
                buf = ""
            out.append(syl.text + ("__" if syl.extend else ""))
    if buf:
        out.append(buf)
    return " ".join(out)
