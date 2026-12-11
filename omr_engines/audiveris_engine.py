"""OMR adapter for Audiveris (CLI batch mode with full Tesseract text/lyrics OCR)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import zipfile

from omr_engines.base import OmrEngine, OmrEngineError, OmrResult, validate_musicxml

_KNOWN_BINARY_PATHS: tuple[str, ...] = (
    "/Applications/Audiveris.app/Contents/MacOS/Audiveris",
    "/usr/local/bin/audiveris",
    "/usr/bin/audiveris",
    "/opt/audiveris/bin/Audiveris",
    r"C:\Program Files\Audiveris\Audiveris.exe",
    r"C:\Program Files (x86)\Audiveris\Audiveris.exe",
)


def find_audiveris_binary() -> str | None:
    """Locate Audiveris executable across macOS, Windows, and Linux."""
    env_bin = os.environ.get("AUDIVERIS_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for name in ("audiveris", "Audiveris"):
        found = shutil.which(name)
        if found:
            return found
    for candidate in _KNOWN_BINARY_PATHS:
        if Path(candidate).is_file():
            return candidate
    return None


def detect_ocr_language_spec() -> str | None:
    """Detect installed Tesseract languages in Audiveris tessdata directory."""
    candidates = [
        Path.home() / "Library/Application Support/AudiverisLtd/audiveris/tessdata",
        Path.home() / ".config/AudiverisLtd/audiveris/tessdata",
        Path(os.environ.get("APPDATA", "")) / "AudiverisLtd/audiveris/tessdata",
    ]
    for folder in candidates:
        if folder.is_dir():
            langs = sorted(
                p.stem
                for p in folder.glob("*.traineddata")
                if p.stem != "osd"
            )
            if langs:
                return "+".join(langs)
    return None


class AudiverisEngine(OmrEngine):
    """Runs Audiveris in headless batch mode (supports multi-page PDFs and lyrics OCR)."""

    name = "audiveris"

    def is_available(self) -> bool:
        return find_audiveris_binary() is not None

    def run(
        self,
        image_paths: list[Path],
        work_dir: Path,
        output_path: Path,
        source_input: Path | None = None,
    ) -> OmrResult:
        binary = find_audiveris_binary()
        if not binary:
            raise OmrEngineError(
                "Audiveris not found. Install Audiveris or set AUDIVERIS_BIN."
            )

        # Prefer original PDF directly so Audiveris transcribes all pages as one Book
        if source_input is not None and source_input.suffix.lower() == ".pdf" and source_input.is_file():
            target_input = source_input
            pages_count = max(len(image_paths), 1)
        elif image_paths:
            target_input = image_paths[0]
            pages_count = len(image_paths)
        else:
            raise OmrEngineError("No input file supplied to Audiveris.")

        out_dir = work_dir / "audiveris_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            binary,
            "-batch",
            "-transcribe",
            "-export",
            "-output",
            str(out_dir),
        ]
        lang_spec = detect_ocr_language_spec()
        if lang_spec:
            cmd.extend(
                ["-constant", f"org.audiveris.omr.text.Language.defaultSpecification={lang_spec}"]
            )
        cmd.extend(["--", str(target_input)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            raise OmrEngineError(f"Audiveris failed (exit {proc.returncode}): {err}")

        xml_files = sorted(out_dir.rglob("*.musicxml")) + sorted(out_dir.rglob("*.xml"))
        mxl_files = sorted(out_dir.rglob("*.mxl"))
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if xml_files:
            shutil.copy2(xml_files[0], output_path)
        elif mxl_files:
            self._extract_mxl(mxl_files[0], output_path)
        else:
            raise OmrEngineError("Audiveris finished without producing MusicXML or MXL.")

        validate_musicxml(output_path)
        return OmrResult(
            engine=self.name,
            input_path=target_input,
            output_musicxml=output_path,
            pages_processed=pages_count,
        )

    @staticmethod
    def _extract_mxl(mxl_path: Path, output_path: Path, max_bytes: int = 50 * 1024 * 1024) -> None:
        with zipfile.ZipFile(mxl_path, "r") as zf:
            xml_members = [
                n
                for n in zf.namelist()
                if n.endswith((".musicxml", ".xml")) and not n.startswith("META-INF/")
            ]
            if not xml_members:
                raise OmrEngineError(f"No MusicXML entry found inside {mxl_path}")
            info = zf.getinfo(xml_members[0])
            if info.file_size > max_bytes:
                raise OmrEngineError(
                    f"Refusing to extract oversized MXL entry ({info.file_size} bytes > {max_bytes})"
                )
            output_path.write_bytes(zf.read(info))
