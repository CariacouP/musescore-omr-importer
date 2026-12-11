"""Base contracts and MusicXML validation for OMR engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET


class OmrEngineError(RuntimeError):
    """Raised when an OMR engine cannot process the input file."""


@dataclass(frozen=True)
class OmrResult:
    """Immutable result produced by an OMR engine."""

    engine: str
    input_path: Path
    output_musicxml: Path
    pages_processed: int
    geometries: tuple[Any, ...] = ()


def validate_musicxml(path: Path) -> None:
    """Verify that a generated file exists and is well-formed MusicXML."""
    if not path.is_file() or path.stat().st_size == 0:
        raise OmrEngineError(f"Generated MusicXML is missing or empty: {path}")
    try:
        tree = ET.parse(path)
    except ET.ParseError as exc:
        raise OmrEngineError(f"Invalid MusicXML XML syntax in {path}: {exc}") from exc
    root_tag = tree.getroot().tag.split("}")[-1]
    if root_tag not in {"score-partwise", "score-timewise"}:
        raise OmrEngineError(
            f"Unexpected MusicXML root element '<{root_tag}>' in {path}"
        )


class OmrEngine(ABC):
    """Abstract interface implemented by every OMR backend."""

    name: str

    @abstractmethod
    def is_available(self) -> bool:
        """Return True when the backend binary or package is usable."""

    @abstractmethod
    def run(
        self,
        image_paths: list[Path],
        work_dir: Path,
        output_path: Path,
        source_input: Path | None = None,
    ) -> OmrResult:
        """Convert one or more page images (or native PDF) into a single MusicXML file."""
