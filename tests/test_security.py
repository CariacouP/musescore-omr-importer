"""Security tests: shell injection, path traversal, zip-bomb, XML safety, and static AST audit."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch
import zipfile

import pytest

from omr_engines.audiveris_engine import AudiverisEngine
from omr_engines.base import OmrEngineError, validate_musicxml
import omr_worker
from tests.test_worker import FakeEngine

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_safe_stem_blocks_path_traversal_and_shell_metacharacters() -> None:
    malicious = Path("../../etc/passwd; rm -rf / $(whoami) `id`.pdf")
    stem = omr_worker.safe_stem(malicious)
    assert ".." not in stem
    assert "/" not in stem
    assert ";" not in stem
    assert "$" not in stem
    assert "`" not in stem


def test_pipeline_handles_shell_metacharacters_in_filename_without_injection(tmp_path: Path) -> None:
    tricky = tmp_path / "Score $(touch pwned); 'quoted' & été.png"
    tricky.write_bytes(b"fake-png")
    out_dir = tmp_path / "out dir; $(echo nope)"
    fake = FakeEngine()

    with patch.object(omr_worker, "get_engine", return_value=fake):
        result = omr_worker.run_omr_pipeline(
            input_raw=str(tricky),
            output_dir_raw=str(out_dir),
            engine_name="homr",
        )

    assert result.is_file()
    assert result.parent == out_dir.resolve()
    assert not (tmp_path / "pwned").exists()


def test_extract_mxl_rejects_oversized_entry_zip_bomb(tmp_path: Path) -> None:
    mxl = tmp_path / "bomb.mxl"
    with zipfile.ZipFile(mxl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("score.musicxml", "A" * 2048)

    with pytest.raises(OmrEngineError, match="oversized MXL entry"):
        AudiverisEngine._extract_mxl(mxl, tmp_path / "out.musicxml", max_bytes=1024)


def test_validate_musicxml_rejects_external_entity_or_non_score_xml(tmp_path: Path) -> None:
    xxe = tmp_path / "xxe.musicxml"
    xxe.write_text(
        '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        "<foo>&xxe;</foo>",
        encoding="utf-8",
    )
    with pytest.raises(OmrEngineError):
        validate_musicxml(xxe)


def test_no_shell_true_or_dangerous_calls_in_python_sources() -> None:
    py_files = [REPO_ROOT / "omr_worker.py", *sorted((REPO_ROOT / "omr_engines").glob("*.py"))]
    forbidden_calls = {"eval", "exec", "system", "popen"}

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        pytest.fail(f"shell=True forbidden in {path}:{node.lineno}")
                func_name = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else node.func.attr
                    if isinstance(node.func, ast.Attribute)
                    else ""
                )
                assert func_name not in forbidden_calls, f"Forbidden call '{func_name}' in {path}:{node.lineno}"


def test_no_personal_paths_or_secrets_in_source_files() -> None:
    files = [
        REPO_ROOT / "omr_worker.py",
        REPO_ROOT / "omr_importer.qml",
        REPO_ROOT / "README.md",
        REPO_ROOT / "run_worker.sh",
        REPO_ROOT / "run_worker.bat",
        REPO_ROOT / "install_mac.command",
        REPO_ROOT / "install_linux.sh",
        REPO_ROOT / "install_windows.bat",
        *sorted((REPO_ROOT / "omr_engines").glob("*.py")),
    ]
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert "/Users/lucabankofski" not in text, f"Personal path leaked in {path}"
        assert "ghp_" not in text and "gho_" not in text and "sk-" not in text
