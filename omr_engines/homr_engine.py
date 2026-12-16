"""Default OMR adapter using homr (local ONNX/CoreML vision transformer OMR)."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

from omr_engines.base import OmrEngine, OmrEngineError, OmrResult, validate_musicxml
from omr_engines.homr_geometry import run_homr_direct


class HomrEngine(OmrEngine):
    """Runs homr directly via Python API (capturing geometry) with CLI fallback."""

    name = "homr"

    def __init__(self, use_direct_api: bool = True) -> None:
        self.use_direct_api = use_direct_api

    def _resolve_command(self) -> list[str]:
        bin_dir = Path(sys.executable).parent
        for name in ("homr", "homr.exe"):
            candidate = bin_dir / name
            if candidate.is_file():
                return [str(candidate)]
        system_homr = shutil.which("homr")
        if system_homr:
            return [system_homr]
        return [sys.executable, "-m", "homr.main"]

    def is_available(self) -> bool:
        bin_dir = Path(sys.executable).parent
        if any((bin_dir / name).is_file() for name in ("homr", "homr.exe")) or shutil.which("homr"):
            return True
        try:
            __import__("homr")
            return True
        except ImportError:
            return False

    def run(
        self,
        image_paths: list[Path],
        work_dir: Path,
        output_path: Path,
        source_input: Path | None = None,
    ) -> OmrResult:
        if not image_paths:
            raise OmrEngineError("No input images supplied to homr.")

        if self.use_direct_api:
            try:
                produced_path, geometries = (
                    run_homr_direct(image_paths, work_dir, output_path, source_input=source_input)
                    if source_input is not None
                    else run_homr_direct(image_paths, work_dir, output_path)
                )
                validate_musicxml(produced_path)
                return OmrResult(
                    engine=self.name,
                    input_path=image_paths[0],
                    output_musicxml=produced_path,
                    pages_processed=len(image_paths),
                    geometries=tuple(geometries),
                )
            except ImportError:
                pass
            except Exception as exc:
                raise OmrEngineError(f"homr direct execution failed: {exc}") from exc

        return self._run_cli_fallback(image_paths, output_path)

    def _run_cli_fallback(self, image_paths: list[Path], output_path: Path) -> OmrResult:
        cmd = [*self._resolve_command(), *[str(p) for p in image_paths]]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            raise OmrEngineError(f"homr failed (exit {proc.returncode}): {err}")

        produced = self._find_musicxml(image_paths[0].parent, image_paths[0].stem)
        if produced is None:
            raise OmrEngineError(
                f"homr exited cleanly but no .musicxml was found in {image_paths[0].parent}"
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(produced, output_path)
        validate_musicxml(output_path)
        return OmrResult(
            engine=self.name,
            input_path=image_paths[0],
            output_musicxml=output_path,
            pages_processed=len(image_paths),
        )

    @staticmethod
    def _find_musicxml(search_dir: Path, first_stem: str) -> Path | None:
        preferred = [
            search_dir / f"merged_{first_stem}.musicxml",
            search_dir / f"{first_stem}.musicxml",
        ]
        for candidate in preferred:
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
        matches = sorted(
            search_dir.glob("*.musicxml"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return matches[0] if matches else None
