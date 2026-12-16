"""Hermetic unit tests for omr_worker and modular OMR engines (no network, no heavy inference)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from omr_engines.base import OmrEngine, OmrEngineError, OmrResult, validate_musicxml
from omr_engines.homr_engine import HomrEngine
from omr_engines.pdf_utils import prepare_input_images
from omr_engines.registry import get_engine, list_engines
import omr_worker

MINIMAL_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1"><measure number="1"></measure></part>
</score-partwise>
"""


class FakeEngine(OmrEngine):
    name = "fake"

    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.received_pages: list[Path] = []

    def is_available(self) -> bool:
        return True

    def run(
        self,
        image_paths: list[Path],
        work_dir: Path,
        output_path: Path,
        source_input: Path | None = None,
    ) -> OmrResult:
        self.received_pages = list(image_paths)
        if self.should_fail:
            raise OmrEngineError("Simulated OMR failure")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(MINIMAL_MUSICXML, encoding="utf-8")
        return OmrResult(
            engine=self.name,
            input_path=image_paths[0],
            output_musicxml=output_path,
            pages_processed=len(image_paths),
        )


def test_normalize_input_path_handles_file_url_spaces_and_accents(tmp_path: Path) -> None:
    target = tmp_path / "Ma Partition Été 2026.png"
    target.write_bytes(b"fake-png")
    uri = "file://" + str(target).replace(" ", "%20").replace("É", "%C3%89").replace("é", "%C3%A9")
    assert omr_worker.normalize_input_path(uri) == target.resolve()


def test_normalize_input_path_strips_windows_file_url_leading_slash() -> None:
    # Verify parsing logic strips leading slash before Windows drive letter
    with patch.object(Path, "resolve", lambda self: self):
        result = omr_worker.normalize_input_path("file:///C:/Users/Alice/My%20Score.pdf")
    assert str(result).startswith("C:/Users/Alice/My Score.pdf") or str(result).endswith(
        "C:/Users/Alice/My Score.pdf"
    )


def test_registry_lists_and_resolves_engines() -> None:
    assert set(list_engines()) == {"homr", "oemer", "audiveris", "not_angka"}
    assert get_engine("homr").name == "homr"
    with pytest.raises(OmrEngineError, match="Unknown OMR engine"):
        get_engine("unknown_backend")


def test_validate_musicxml_accepts_valid_and_rejects_invalid(tmp_path: Path) -> None:
    valid = tmp_path / "ok.musicxml"
    valid.write_text(MINIMAL_MUSICXML, encoding="utf-8")
    validate_musicxml(valid)

    bad_root = tmp_path / "bad.musicxml"
    bad_root.write_text("<html></html>", encoding="utf-8")
    with pytest.raises(OmrEngineError, match="Unexpected MusicXML root"):
        validate_musicxml(bad_root)

    empty = tmp_path / "empty.musicxml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(OmrEngineError, match="missing or empty"):
        validate_musicxml(empty)


def test_prepare_input_images_copies_image_and_rejects_unsupported(tmp_path: Path) -> None:
    img = tmp_path / "score.png"
    img.write_bytes(b"png-bytes")
    work = tmp_path / "work"
    pages = prepare_input_images(img, work)
    assert len(pages) == 1
    assert pages[0].is_file()

    bad = tmp_path / "score.txt"
    bad.write_text("hello", encoding="utf-8")
    with pytest.raises(OmrEngineError, match="Unsupported file format"):
        prepare_input_images(bad, work)


def test_run_omr_pipeline_cleans_temp_and_writes_done_status(tmp_path: Path) -> None:
    src = tmp_path / "Étude N°1.png"
    src.write_bytes(b"fake-png")
    out_dir = tmp_path / "omr_out"
    status_file = out_dir / ".omr_status.json"
    fake = FakeEngine()

    with patch.object(omr_worker, "get_engine", return_value=fake):
        produced = omr_worker.run_omr_pipeline(
            input_raw=str(src),
            output_dir_raw=str(out_dir),
            engine_name="homr",
            status_file=status_file,
        )

    assert produced.is_file()
    assert produced.suffix == ".musicxml"
    assert not list(out_dir.glob("omr_*"))  # temp working directory cleaned up
    payload = json.loads(status_file.read_text(encoding="utf-8"))
    assert payload["status"] == "done"
    assert payload["output_musicxml"] == str(produced)


def test_run_omr_pipeline_writes_error_status_and_cleans_temp_on_failure(tmp_path: Path) -> None:
    src = tmp_path / "broken.png"
    src.write_bytes(b"fake-png")
    out_dir = tmp_path / "omr_out"
    status_file = out_dir / ".omr_status.json"
    fake = FakeEngine(should_fail=True)

    with patch.object(omr_worker, "get_engine", return_value=fake):
        with pytest.raises(OmrEngineError, match="Simulated OMR failure"):
            omr_worker.run_omr_pipeline(
                input_raw=str(src),
                output_dir_raw=str(out_dir),
                engine_name="homr",
                status_file=status_file,
            )

    assert not list(out_dir.glob("omr_*"))
    payload = json.loads(status_file.read_text(encoding="utf-8"))
    assert payload["status"] == "error"
    assert "Simulated OMR failure" in payload["message"]


def test_homr_engine_invokes_cli_and_copies_merged_musicxml(tmp_path: Path) -> None:
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    p1 = pages_dir / "page_001.png"
    p2 = pages_dir / "page_002.png"
    p1.write_bytes(b"img1")
    p2.write_bytes(b"img2")
    out_xml = tmp_path / "final.musicxml"

    def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
        (pages_dir / "merged_page_001.musicxml").write_text(MINIMAL_MUSICXML, encoding="utf-8")
        proc = MagicMock()
        proc.returncode = 0
        proc.stderr = ""
        proc.stdout = ""
        return proc

    engine = HomrEngine(use_direct_api=False)
    with patch("omr_engines.homr_engine.subprocess.run", side_effect=fake_run) as mock_run:
        res = engine.run([p1, p2], tmp_path, out_xml)

    assert res.pages_processed == 2
    assert out_xml.is_file()
    called_cmd = mock_run.call_args[0][0]
    assert str(p1) in called_cmd and str(p2) in called_cmd


def test_main_accepts_job_file_for_zero_arg_qml_launcher(tmp_path: Path) -> None:
    src = tmp_path / "My Score.png"
    src.write_bytes(b"png")
    out_dir = tmp_path / "out"
    status_file = tmp_path / ".omr_status.json"
    job_file = tmp_path / ".omr_job.json"
    job_file.write_text(
        json.dumps(
            {
                "input_file": str(src),
                "output_dir": str(out_dir),
                "engine": "homr",
                "status_file": str(status_file),
            }
        ),
        encoding="utf-8",
    )
    fake = FakeEngine()
    with patch.object(omr_worker, "get_engine", return_value=fake):
        exit_code = omr_worker.main(["--job-file", str(job_file)])

    assert exit_code == 0
    payload = json.loads(status_file.read_text(encoding="utf-8"))
    assert payload["status"] == "done"
