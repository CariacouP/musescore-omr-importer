"""Sanitize MusicXML structural hazards (malformed tuplets, non-dyadic durations, voice overlaps) for MuseScore 4."""

from __future__ import annotations

from math import gcd
import xml.etree.ElementTree as ET


def _is_dyadic_fraction(dur: int, div: int) -> bool:
    if dur <= 0 or div <= 0:
        return False
    den = div // gcd(dur, div)
    return (den & (den - 1)) == 0


def _snap_step(div: int) -> int:
    if div % 4 == 0:
        return max(1, div // 4)
    if div % 2 == 0:
        return max(1, div // 2)
    return max(1, div)


def _snap_duration_el(el: ET.Element, div: int) -> int:
    d_el = el.find("duration")
    if d_el is None or not (d_el.text or "").isdigit():
        return 0
    d_val = int(d_el.text)
    if _is_dyadic_fraction(d_val, div):
        return 0
    step = _snap_step(div)
    d_el.text = str(max(step, round(d_val / step) * step))
    return 1


def sanitize_malformed_tuplets(root: ET.Element) -> int:
    """Strip orphan/malformed tuplets and snap non-dyadic durations outside valid tuplet spans."""
    fixed = 0
    for part in root.findall("part"):
        div = 1
        for measure in part.findall("measure"):
            if (dt := measure.findtext("./attributes/divisions")) and dt.isdigit():
                div = max(1, int(dt))
            by_v: dict[str, list[ET.Element]] = {}
            for n in measure.findall("note"):
                by_v.setdefault((n.findtext("voice") or "1").strip(), []).append(n)
            for notes in by_v.values():
                clusters: list[list[ET.Element]] = []
                for n in notes:
                    if n.find("chord") is not None and clusters:
                        clusters[-1].append(n)
                    else:
                        clusters.append([n])
                valid_ci: set[int] = set()
                open_ci: int | None = None
                for ci, cl in enumerate(clusters):
                    types = [t.get("type", "") for n in cl for t in n.findall("./notations/tuplet")]
                    if "start" in types:
                        open_ci = ci
                    if "stop" in types and open_ci is not None:
                        span = clusters[open_ci : ci + 1]
                        tms = [
                            (c[0].findtext("./time-modification/actual-notes"),
                             c[0].findtext("./time-modification/normal-notes"),
                             c[0].findtext("type"))
                            for c in span
                        ]
                        act_s = tms[0][0] if tms else None
                        ok = (
                            len(span) >= 2
                            and all(a is not None and nn is not None and a == act_s for a, nn, _ in tms)
                            and (not all(t == tms[0][2] for _, _, t in tms) or (act_s.isdigit() and len(span) == int(act_s)))
                        )
                        if ok:
                            valid_ci.update(range(open_ci, ci + 1))
                        open_ci = None
                for ci, cl in enumerate(clusters):
                    if ci not in valid_ci:
                        for n in cl:
                            for tm in list(n.findall("time-modification")):
                                n.remove(tm)
                                fixed += 1
                            if (nt := n.find("notations")) is not None:
                                for t in list(nt.findall("tuplet")):
                                    nt.remove(t)
                                    fixed += 1
                                if len(nt) == 0:
                                    n.remove(nt)
                            fixed += _snap_duration_el(n, div)
            for tag in ("forward", "backup"):
                for el in measure.findall(tag):
                    fixed += _snap_duration_el(el, div)
    return fixed


def sanitize_voice_time_overlaps(root: ET.Element) -> int:
    """Reassign notes that overlap an existing tick interval in the same (staff, voice)."""
    fixed = 0
    for measure in root.findall("./part/measure"):
        tick = 0
        occupied: dict[tuple[str, str], list[tuple[int, int]]] = {}
        last_span: tuple[int, int] = (0, 0)
        for child in list(measure):
            if child.tag == "backup":
                d = int(child.findtext("duration") or "0") if (child.findtext("duration") or "").isdigit() else 0
                tick = max(0, tick - d)
            elif child.tag == "forward":
                d = int(child.findtext("duration") or "0") if (child.findtext("duration") or "").isdigit() else 0
                tick += d
            elif child.tag == "note":
                if child.find("grace") is not None:
                    continue
                d = int(child.findtext("duration") or "0") if (child.findtext("duration") or "").isdigit() else 0
                if child.find("chord") is not None:
                    continue
                t0, t1 = tick, tick + max(0, d)
                tick = t1
                last_span = (t0, t1)
                if d <= 0:
                    continue
                st = (child.findtext("staff") or "1").strip() or "1"
                v = (child.findtext("voice") or "1").strip() or "1"
                spans = occupied.setdefault((st, v), [])
                if any(max(t0, a) < min(t1, b) for a, b in spans):
                    base = 1 if st == "1" else 5
                    free_v = next(
                        (str(cand) for cand in range(base, base + 4)
                         if not any(max(t0, a) < min(t1, b) for a, b in occupied.get((st, str(cand)), []))),
                        None,
                    )
                    if free_v is not None:
                        v_el = child.find("voice")
                        if v_el is None:
                            v_el = ET.SubElement(child, "voice")
                        v_el.text = free_v
                        occupied.setdefault((st, free_v), []).append((t0, t1))
                    else:
                        measure.remove(child)
                    fixed += 1
                else:
                    spans.append((t0, t1))
    return fixed


def sanitize_musicxml_for_musescore(root: ET.Element) -> int:
    """Run all MuseScore 4 structural safety sanitizers on a MusicXML tree."""
    return sanitize_malformed_tuplets(root) + sanitize_voice_time_overlaps(root)
