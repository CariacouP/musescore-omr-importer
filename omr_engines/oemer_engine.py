"""Optional OMR adapter for oemer (CLI)."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

from omr_engines.base import OmrEngine, OmrEngineError, OmrResult, validate_musicxml


class OemerEngine(OmrEngine):
    """Runs oemer CLI when installed in the local virtual environment."""

    name = "oemer"

    def is_available(self) -> bool:
        return shutil.which("oemer") is not None

    def run(
        self,
        image_paths: list[Path],
        work_dir: Path,
        output_path: Path,
        source_input: Path | None = None,
    ) -> OmrResult:
        binary = shutil.which("oemer")
        if not binary:
            raise OmrEngineError(
                "Engine 'oemer' is not installed. Install with: pip install oemer"
            )
        if not image_paths:
            raise OmrEngineError("No input images supplied to oemer.")

        out_dir = work_dir / "oemer_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [binary, str(image_paths[0]), "-o", str(out_dir)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise OmrEngineError(
                f"oemer failed (exit {proc.returncode}): {proc.stderr.strip()}"
            )

        candidates = sorted(out_dir.glob("*.musicxml")) + sorted(out_dir.glob("*.xml"))
        if not candidates:
            raise OmrEngineError("oemer finished without producing a MusicXML file.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidates[0], output_path)
        validate_musicxml(output_path)
        return OmrResult(
            engine=self.name,
            input_path=image_paths[0],
            output_musicxml=output_path,
            pages_processed=1,
        )
