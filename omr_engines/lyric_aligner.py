"""Monotonic lyric-to-note alignment and verse-row clustering."""

from __future__ import annotations

from typing import Any
import xml.etree.ElementTree as ET

from omr_engines.text_tokens import TextBox


def monotonize_xs(xs: list[float]) -> list[float]:
    """Enforce non-decreasing note x-coordinates via Pool Adjacent Violators."""
    blocks: list[list[float | int]] = []
    for x in xs:
        blocks.append([float(x), 1])
        while len(blocks) >= 2:
            m_prev = float(blocks[-2][0]) / int(blocks[-2][1])
            m_curr = float(blocks[-1][0]) / int(blocks[-1][1])
            if m_prev <= m_curr:
                break
            last = blocks.pop()
            blocks[-1][0] = float(blocks[-1][0]) + float(last[0])
            blocks[-1][1] = int(blocks[-1][1]) + int(last[1])
    result: list[float] = []
    for total, count in blocks:
        mean_x = float(total) / int(count)
        result.extend([mean_x] * int(count))
    return result


def cluster_verse_rows(boxes: list[TextBox], unit_size: float) -> dict[int, str]:
    """Group lyric boxes into stacked verse numbers using running mean cy."""
    clusters: list[list[Any]] = []
    tol = max(10.0, unit_size * 1.1)
    for idx, box in sorted(enumerate(boxes), key=lambda it: it[1].cy):
        if clusters and abs(box.cy - (clusters[-1][0] / clusters[-1][1])) <= tol:
            clusters[-1][0] += box.cy
            clusters[-1][1] += 1
            clusters[-1][2].append(idx)
        else:
            clusters.append([box.cy, 1, [idx]])
    return {idx: str(v) for v, (_, _, members) in enumerate(clusters, start=1) for idx in members}


def align_lyrics_dp(
    syls: list[TextBox],
    notes: list[ET.Element],
    note_xs: list[float],
    max_dist: float = 180.0,
) -> list[tuple[ET.Element, TextBox]]:
    """Align sorted syllables to XML-ordered notes with a max-distance cap."""
    ordered = sorted(syls, key=lambda b: b.cx)
    m, n = len(ordered), len(notes)
    if m == 0 or n == 0:
        return []
    mono_xs = monotonize_xs(note_xs)
    skip_syl_cost = max_dist + 1e-3

    dp: list[list[float]] = [[0.0] * (n + 1) for _ in range(m + 1)]
    parent: list[list[tuple[int, int, bool]]] = [[(0, 0, False)] * (n + 1) for _ in range(m + 1)]
    for j in range(1, n + 1):
        parent[0][j] = (0, j - 1, False)
    for i in range(1, m + 1):
        dp[i][0] = i * skip_syl_cost
        parent[i][0] = (i - 1, 0, False)

    for i in range(1, m + 1):
        scx = ordered[i - 1].cx
        for j in range(1, n + 1):
            best_cost = dp[i][j - 1]
            best_prev = (i, j - 1, False)
            dist = abs(scx - mono_xs[j - 1])
            if dist <= max_dist:
                match_cost = dp[i - 1][j - 1] + dist
                if match_cost < best_cost - 1e-9:
                    best_cost = match_cost
                    best_prev = (i - 1, j - 1, True)
            skip_cost = dp[i - 1][j] + skip_syl_cost
            if skip_cost < best_cost - 1e-9:
                best_cost = skip_cost
                best_prev = (i - 1, j, False)
            dp[i][j] = best_cost
            parent[i][j] = best_prev

    pairs: list[tuple[ET.Element, TextBox]] = []
    i, j = m, n
    while i > 0 or j > 0:
        pi, pj, matched = parent[i][j]
        if matched:
            pairs.append((notes[j - 1], ordered[i - 1]))
        i, j = pi, pj
    pairs.reverse()
    return pairs


def write_lyric(note_el: ET.Element, box: TextBox, verse: str, in_word: bool) -> bool:
    """Attach a MusicXML <lyric> element and return updated hyphenation state."""
    if any(el.get("number", "1") == verse for el in note_el.findall("lyric")):
        return in_word
    raw_txt = box.text.strip()
    has_trail = raw_txt.endswith("-") and len(raw_txt) > 1
    role = ("middle" if has_trail else "end") if in_word else ("begin" if has_trail else "single")
    lyr_el = ET.SubElement(note_el, "lyric", number=verse)
    ET.SubElement(lyr_el, "syllabic").text = role
    ET.SubElement(lyr_el, "text").text = raw_txt.strip("-") or raw_txt
    return has_trail
