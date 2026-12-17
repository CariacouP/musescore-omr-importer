#!/usr/bin/env python3
"""Standalone OMR worker converting PDF/PNG/JPG sheet music into MusicXML."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any
from urllib.parse import unquote, urlparse

from omr_engines.base import OmrEngineError, validate_musicxml
from omr_engines.concordance_verifier import verify_score_concordance
from omr_engines.musicxml_postprocess import run_hybrid_postprocess
from omr_engines.pdf_exporter import export_musicxml_to_pdf
from omr_engines.pdf_utils import prepare_input_images
from omr_engines.registry import get_engine, list_engines


def normalize_input_path(raw: str) -> Path:
    """Convert a local path or file:// URL (macOS/Linux/Windows, spaces/accents) into a Path."""
    text = raw.strip()
    if text.startswith("file://"):
        text = unquote(urlparse(text).path)
        if re.match(r"^/[A-Za-z]:/", text):
            text = text[1:]
    return Path(text).expanduser().resolve()


def safe_stem(path: Path) -> str:
    """Build a filesystem-safe stem preserving readability."""
    cleaned = re.sub(r"[^\w\-]+", "_", path.stem, flags=re.UNICODE).strip("_")
    return cleaned or "score"


def write_status(status_file: Path | None, payload: dict[str, Any]) -> None:
    """Atomically write JSON status for QML FileIO + Timer polling."""
    if status_file is None:
        return
    status_file.parent.mkdir(parents=True, exist_ok=True)
    enriched = {**payload, "updated_at": datetime.now(timezone.utc).isoformat()}
    tmp_path = status_file.with_suffix(status_file.suffix + ".tmp")
    tmp_path.write_text(json.dumps(enriched, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(status_file)


def run_omr_pipeline(
    input_raw: str,
    output_dir_raw: str,
    engine_name: str = "homr",
    status_file: Path | None = None,
    dpi: int = 300,
    keep_temp: bool = False,
    refine_lyrics: bool = True,
    strip_articulations: bool = False,
    ocr_text: bool = True,
    mark_uncertain: bool = False,
    scan_annotations: bool = False,
    export_pdf: bool = False,
    verify_concordance: bool = False,
) -> Path:
    """Execute full OMR conversion, hybrid OCR reconciliation, and cleanup."""
    input_path = normalize_input_path(input_raw)
    output_root = normalize_input_path(output_dir_raw)
    output_root.mkdir(parents=True, exist_ok=True)

    stem = safe_stem(input_path)
    final_musicxml = output_root / f"{stem}.musicxml"
    work_dir = Path(tempfile.mkdtemp(prefix=f"omr_{stem}_", dir=str(output_root)))

    try:
        write_status(status_file, {
            "status": "running", "stage": "preparing_input",
            "message": f"Preparing input: {input_path.name}", "engine": engine_name,
        })
        image_paths = prepare_input_images(input_path, work_dir, dpi=dpi)

        engine = get_engine(engine_name)
        write_status(status_file, {
            "status": "running", "stage": "running_omr",
            "message": f"Running {engine.name} on {len(image_paths)} page(s)...",
            "engine": engine.name, "pages": len(image_paths),
        })
        result = engine.run(
            image_paths=image_paths, work_dir=work_dir, output_path=final_musicxml, source_input=input_path,
        )
        if result.engine != "not_angka":
            run_hybrid_postprocess(
                result.output_musicxml, image_paths=image_paths, geometries=result.geometries,
                source_input=input_path, dpi=dpi, ocr_text=ocr_text, refine_lyrics=refine_lyrics,
                strip_articulations=strip_articulations, mark_uncertain=mark_uncertain, scan_annotations=scan_annotations,
            )
        validate_musicxml(result.output_musicxml)

        done_payload: dict[str, Any] = {
            "status": "done", "stage": "completed",
            "message": f"MusicXML generated: {result.output_musicxml.name}",
            "engine": result.engine, "output_musicxml": str(result.output_musicxml),
            "pages": result.pages_processed,
        }
        if export_pdf or verify_concordance:
            try:
                write_status(status_file, {
                    "status": "running", "stage": "exporting_pdf",
                    "message": "Exporting rendered PDF via MuseScore...", "engine": result.engine,
                })
                rendered_pdf = export_musicxml_to_pdf(result.output_musicxml, output_root / f"{stem}_rendered.pdf")
                done_payload["rendered_pdf"] = str(rendered_pdf)
                if verify_concordance:
                    write_status(status_file, {
                        "status": "running", "stage": "verifying_concordance",
                        "message": "Verifying concordance vs original...", "engine": result.engine,
                    })
                    music_idxs = [g.page_index for g in result.geometries if g.page_index < len(image_paths)]
                    conc_imgs = [image_paths[i] for i in music_idxs] if music_idxs else image_paths
                    rep = verify_score_concordance(
                        input_path, conc_imgs, rendered_pdf, result.output_musicxml, orig_dpi=dpi,
                        orig_page_indices=music_idxs or None,
                    )
                    conc_file = output_root / f"{stem}_concordance.json"
                    conc_file.write_text(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
                    done_payload["concordance_file"] = str(conc_file)
                    done_payload["concordance_score"] = rep.overall_score
                    done_payload["concordance_summary"] = (
                        f"Concordance {int(round(rep.overall_score * 100))}% "
                        f"(title {int(round(rep.title.score * 100))}%, author {int(round(rep.author.score * 100))}%, "
                        f"lyrics {int(round(rep.lyrics.score * 100))}%, annot {int(round(rep.annotations.score * 100))}%, "
                        f"notes {int(round(rep.notes.score * 100))}%)"
                    )
            except Exception as exc:
                done_payload["export_warning"] = str(exc)
                done_payload["message"] = f"{done_payload['message']} (PDF/concordance warning: {exc})"

        write_status(status_file, done_payload)
        return result.output_musicxml
    except Exception as exc:
        write_status(status_file, {
            "status": "error", "stage": "failed", "message": str(exc), "engine": engine_name,
        })
        raise
    finally:
        if not keep_temp and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for omr_worker.py."""
    parser = argparse.ArgumentParser(
        description="Convert sheet music PDF/PNG/JPG to MusicXML using a local OMR engine."
    )
    parser.add_argument("input_file", nargs="?", help="Path or file:// URL to input PDF/PNG/JPG.")
    parser.add_argument("output_dir", nargs="?", help="Destination folder for the generated .musicxml.")
    parser.add_argument("--job-file", type=Path, default=None, help="Optional JSON job file.")
    parser.add_argument(
        "--job-file-temp", action="store_true",
        help="Read musescore_omr_job.json from the OS temp directory.",
    )
    parser.add_argument("--engine", default="homr", choices=list_engines(), help="OMR backend (default: homr).")
    parser.add_argument("--status-file", type=Path, default=None, help="Optional JSON status file path.")
    parser.add_argument("--dpi", type=int, default=300, help="PDF rasterization DPI (default: 300).")
    parser.add_argument("--keep-temp", action="store_true", help="Keep temporary rendered images.")
    parser.add_argument("--no-refine-lyrics", action="store_true", help="Disable PDF text lyric refinement.")
    parser.add_argument("--no-ocr-text", action="store_true", help="Disable PDF/RapidOCR spatial text extraction.")
    parser.add_argument("--strip-articulations", action="store_true", help="Strip stray articulations/ornaments.")
    parser.add_argument(
        "--mark-uncertain", action="store_true",
        help="Insert visible @check annotations in measures with unresolved rhythm/lyric issues.",
    )
    parser.add_argument(
        "--scan-annotations", action="store_true",
        help="Also run image OCR on digital PDFs to capture handwritten annotations and chords.",
    )
    parser.add_argument("--export-pdf", action="store_true", help="Export rendered PDF via MuseScore 4.")
    parser.add_argument(
        "--verify-concordance", action="store_true",
        help="Export rendered PDF and write original-vs-rendered concordance report JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    input_raw, output_dir_raw = args.input_file, args.output_dir
    engine_name, status_file, dpi, keep_temp = args.engine, args.status_file, args.dpi, args.keep_temp
    refine_lyrics = not args.no_refine_lyrics
    strip_articulations = args.strip_articulations
    ocr_text = not args.no_ocr_text
    mark_uncertain = args.mark_uncertain
    scan_annotations = args.scan_annotations
    export_pdf = args.export_pdf
    verify_concordance = args.verify_concordance

    job_file = (
        Path(tempfile.gettempdir()) / "musescore_omr_job.json"
        if args.job_file_temp
        else args.job_file
    )
    if job_file is not None:
        job_data = json.loads(job_file.read_text(encoding="utf-8"))
        input_raw = job_data.get("input_file")
        output_dir_raw = job_data.get("output_dir")
        engine_name = job_data.get("engine", engine_name)
        if job_data.get("status_file"):
            status_file = Path(job_data["status_file"])
        dpi = int(job_data.get("dpi", dpi))
        refine_lyrics = bool(job_data.get("refine_lyrics", refine_lyrics))
        strip_articulations = bool(job_data.get("strip_articulations", strip_articulations))
        ocr_text = bool(job_data.get("ocr_text", ocr_text))
        mark_uncertain = bool(job_data.get("mark_uncertain", mark_uncertain))
        scan_annotations = bool(job_data.get("scan_annotations", scan_annotations))
        export_pdf = bool(job_data.get("export_pdf", export_pdf))
        verify_concordance = bool(job_data.get("verify_concordance", verify_concordance))

    if not input_raw or not output_dir_raw:
        print("ERROR: input_file and output_dir are required (or pass --job-file).", file=sys.stderr)
        return 1

    try:
        output_path = run_omr_pipeline(
            input_raw=input_raw, output_dir_raw=output_dir_raw, engine_name=engine_name,
            status_file=status_file, dpi=dpi, keep_temp=keep_temp,
            refine_lyrics=refine_lyrics, strip_articulations=strip_articulations,
            ocr_text=ocr_text, mark_uncertain=mark_uncertain, scan_annotations=scan_annotations,
            export_pdf=export_pdf, verify_concordance=verify_concordance,
        )
    except (OmrEngineError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"UNEXPECTED ERROR: {exc}", file=sys.stderr)
        return 2

    print(str(output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
