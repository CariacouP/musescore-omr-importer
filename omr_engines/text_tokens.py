"""TextBox dataclass, music-font dynamic decoding, and visual-order token normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TextSource = Literal["pdf", "ocr"]

SMUFL_DYNAMICS: dict[int, str] = {
    0xE520: "p", 0xE521: "m", 0xE522: "f", 0xE523: "r", 0xE524: "s", 0xE525: "z", 0xE526: "n",
    0xE52A: "ppp", 0xE52B: "pp", 0xE52C: "mp", 0xE52D: "mf", 0xE52E: "pf",
    0xE52F: "ff", 0xE530: "fff", 0xE531: "ffff", 0xE534: "fp", 0xE535: "fz",
    0xE536: "sf", 0xE537: "sfp", 0xE538: "sfpp", 0xE539: "sfz", 0xE53A: "sfzp",
    0xE53B: "sfzz", 0xE53C: "rf", 0xE53D: "rfz",
}

LEGACY_MUSIC_DYNAMICS: dict[str, str] = {
    "π": "pp", "p": "p", "P": "mp", "F": "mf", "f": "f",
    "ƒ": "ff", "Ä": "ff", "Í": "fp", "Î": "sfz", "ß": "sfz",
}

_COMPOUND_DYNAMICS: frozenset[str] = frozenset({
    "pp", "ppp", "pppp", "mp", "mf", "pf", "ff", "fff", "ffff",
    "fp", "fz", "sf", "sfp", "sfpp", "sfz", "sfzp", "sfzz", "rf", "rfz",
})


def decode_music_dynamic(ch: str) -> str | None:
    """Decode a SMuFL or legacy music-font dynamic glyph into standard dynamic text."""
    if not ch:
        return None
    if (smufl := SMUFL_DYNAMICS.get(ord(ch))) is not None:
        return smufl
    return LEGACY_MUSIC_DYNAMICS.get(ch)


def is_legacy_music_glyph_token(text: str) -> bool:
    """Return True when a token is an unmistakable legacy music-font glyph (notehead, rest, fermata)."""
    t = text.strip()
    if not t or any(ch in t for ch in "∑‰˙"):
        return True
    if t in {"w", "U", "V", "&", "?", "Œ", "Ó", "œ", "b", "#"}:
        return True
    return t.startswith("œ") and all(ch in "œb#n()." for ch in t)


@dataclass(frozen=True)
class TextBox:
    """Recognized text token with pixel bounding box in input image space."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float
    source: TextSource

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)


def _union_box(a: TextBox, b: TextBox, new_text: str) -> TextBox:
    return TextBox(
        new_text, min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1),
        min(a.confidence, b.confidence), a.source,
    )


def normalize_line_tokens(boxes: list[TextBox]) -> list[TextBox]:
    """Sort boxes visually by horizontal line and merge '-', apostrophes, dynamics, punctuation."""
    if not boxes:
        return []
    lines: list[list[TextBox]] = []
    for box in sorted(boxes, key=lambda b: (b.cy, b.x0)):
        if lines and abs(box.cy - lines[-1][0].cy) <= max(14.0, lines[-1][0].height * 0.65):
            lines[-1].append(box)
        else:
            lines.append([box])

    out: list[TextBox] = []
    for line in lines:
        line_out: list[TextBox] = []
        for box in sorted(line, key=lambda b: b.x0):
            if box.text in {"-", "--"}:
                if line_out and not line_out[-1].text.endswith("-") and (box.x0 - line_out[-1].x1) <= max(60.0, line_out[-1].height * 3.0):
                    line_out[-1] = _union_box(line_out[-1], box, line_out[-1].text + "-")
                continue
            if line_out and (box.x0 - line_out[-1].x1) <= max(14.0, line_out[-1].height * 0.5):
                if box.text.startswith(("'", "’")):
                    line_out[-1] = _union_box(line_out[-1], box, line_out[-1].text + box.text)
                    continue
                if (line_out[-1].text + box.text) in _COMPOUND_DYNAMICS:
                    line_out[-1] = _union_box(line_out[-1], box, line_out[-1].text + box.text)
                    continue
            if box.text in {",", ".", ";", ":", "!", "?"} and line_out and (box.x0 - line_out[-1].x1) <= 14.0:
                line_out[-1] = _union_box(line_out[-1], box, line_out[-1].text + box.text)
                continue
            line_out.append(box)
        out.extend(line_out)
    return out
