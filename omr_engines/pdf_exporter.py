"""Headless MusicXML-to-PDF export via the local MuseScore 4 binary."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

from omr_engines.base import OmrEngineError

_DEFAULT_CANDIDATES: tuple[str, ...] = (
    "/Applications/MuseScore 4.app/Contents/MacOS/mscore",
    "/Applications/MuseScore 3.app/Contents/MacOS/mscore",
    "C:/Program Files/MuseScore 4/bin/MuseScore4.exe",
    "/usr/bin/mscore4",
    "/usr/bin/mscore",
)


def find_musescore_binary() -> Path | None:
    """Locate a usable local MuseScore executable without hardcoding user paths."""
    env_bin = os.environ.get("MUSESCORE_BIN", "").strip()
    if env_bin:
        candidate = Path(env_bin).expanduser()
        if candidate.is_file():
            return candidate
    for name in ("mscore4", "mscore", "musescore4", "musescore"):
        found = shutil.which(name)
        if found:
            return Path(found)
    for raw in _DEFAULT_CANDIDATES:
        candidate = Path(raw)
        if candidate.is_file():
            return candidate
    return None


def _validate_pdf_file(pdf_path: Path) -> None:
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise OmrEngineError(f"Exported PDF is missing or empty: {pdf_path}")
    try:
        import pypdfium2 as pdfium  # type: ignore[import-untyped]
    except ImportError:
        return
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        if len(doc) <= 0:
            raise OmrEngineError(f"Exported PDF has zero pages: {pdf_path}")
    finally:
        doc.close()


def export_musicxml_to_pdf(
    musicxml_path: Path,
    pdf_output_path: Path,
    mscore_bin: Path | None = None,
    timeout: int = 90,
) -> Path:
    """Render MusicXML into a PDF file using local MuseScore CLI."""
    if not musicxml_path.is_file():
        raise OmrEngineError(f"Cannot export missing MusicXML: {musicxml_path}")
    binary = mscore_bin or find_musescore_binary()
    if binary is None or not binary.is_file():
        raise OmrEngineError(
            "MuseScore binary not found for PDF export (set MUSESCORE_BIN or install MuseScore 4)."
        )

    pdf_output_path.parent.mkdir(parents=True, exist_ok=True)
    if pdf_output_path.exists():
        pdf_output_path.unlink()

    try:
        proc = subprocess.run(
            [str(binary), str(musicxml_path), "-o", str(pdf_output_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise OmrEngineError(f"MuseScore PDF export failed: {exc}") from exc

    # MuseScore 4 on macOS may exit 134 on shutdown after writing a valid PDF.
    try:
        _validate_pdf_file(pdf_output_path)
    except OmrEngineError as exc:
        err = (proc.stderr or proc.stdout or "").strip()
        raise OmrEngineError(f"{exc} (exit={proc.returncode}): {err[:300]}") from exc
    return pdf_output_path
