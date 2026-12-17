#!/usr/bin/env python3
"""CLI error function: evaluate MusicXML or PDF OMR output against YouTube/local audio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

# Ensure repo root is importable when invoked as `python scripts/eval_audio_loss.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dev_tools.audio_aligner import align_audio_files
from dev_tools.audio_fetcher import (
    DEFAULT_CACHE_DIR,
    extract_search_query,
    fetch_reference_audio,
    synthesize_musicxml,
)
from dev_tools.measure_loss import AudioEvalResult, evaluate_score_alignment
from omr_engines.registry import list_engines


def _run_omr_on_pdf(pdf_path: Path, engine: str, work_dir: Path) -> Path:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "omr_worker.py"),
        str(pdf_path),
        str(work_dir),
        "--engine",
        engine,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"omr_worker failed (exit={proc.returncode}): {err[:400]}")
    out_line = (proc.stdout or "").strip().splitlines()
    if out_line:
        candidate = Path(out_line[-1].strip())
        if candidate.is_file():
            return candidate
    found = sorted(work_dir.glob("*.musicxml"))
    if found:
        return found[0]
    raise RuntimeError(f"omr_worker produced no .musicxml in {work_dir}")


def evaluate_single(
    *,
    musicxml_path: Path | None,
    pdf_path: Path | None,
    engine: str,
    audio_source: str | None,
    search_query: str | None,
    auto_search: bool,
    cache_dir: Path,
    top_n: int,
) -> AudioEvalResult:
    """Run OMR (if PDF), synthesize WAV, fetch reference audio, and compute loss."""
    with tempfile.TemporaryDirectory(prefix="omr_audio_eval_") as tmp:
        if musicxml_path is None:
            if pdf_path is None:
                raise ValueError("Provide either --musicxml or --pdf.")
            musicxml_path = _run_omr_on_pdf(pdf_path.expanduser().resolve(), engine, Path(tmp))
        else:
            musicxml_path = musicxml_path.expanduser().resolve()

        resolved_query = search_query
        if not audio_source and not resolved_query:
            if auto_search:
                resolved_query = extract_search_query(musicxml_path)
            else:
                raise ValueError("Provide --audio <url|path>, --search <query>, or --auto-search.")

        score_wav = synthesize_musicxml(musicxml_path, cache_dir=cache_dir)
        ref_wav, ref_meta = fetch_reference_audio(
            source=audio_source,
            search_query=resolved_query,
            cache_dir=cache_dir,
        )
        alignment = align_audio_files(score_wav=score_wav, ref_wav=ref_wav)
        return evaluate_score_alignment(
            musicxml_path=musicxml_path,
            alignment=alignment,
            reference_meta=ref_meta,
            top_n=top_n,
        )


def _format_report(result: AudioEvalResult) -> str:
    ref_title = result.reference.get("title") or result.reference.get("source") or "unknown"
    ref_url = result.reference.get("url") or result.reference.get("source") or ""
    lines = [
        f"Score: {result.musicxml}",
        f"Ref:   {ref_title} ({ref_url})",
        (
            f"Loss:  combined={result.combined_loss:.4f} | audio={result.global_loss:.4f} | "
            f"rhythm_issues={result.structural_issues}/{result.measure_count}"
        ),
        (
            f"Align: transpose={result.transposition_semitones:+d} st | "
            f"tuning={result.tuning_offset_bins:+.3f} | "
            f"ref_span={result.ref_match_start_s:.1f}s..{result.ref_match_end_s:.1f}s "
            f"(of {result.ref_duration_s:.1f}s) | score={result.score_duration_s:.1f}s"
        ),
        "Worst measures:",
    ]
    for m in result.worst_measures:
        flag = "" if m.rhythm_ok else " [RHYTHM]"
        lyr = f" | lyrics='{m.lyrics}'" if m.lyrics else ""
        lines.append(
            f"  m.{m.measure:<4} loss={m.loss:.4f} "
            f"ref={m.ref_start_s:5.1f}s..{m.ref_end_s:5.1f}s{flag}{lyr}"
        )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Audio-score error function for OMR development.")
    p.add_argument("--musicxml", type=Path, help="Existing MusicXML file to evaluate.")
    p.add_argument("--pdf", type=Path, help="Input PDF/image to run through omr_worker.py first.")
    p.add_argument(
        "--engine",
        default="homr",
        choices=list_engines(),
        help="OMR engine when using --pdf (default: homr).",
    )
    p.add_argument("--audio", help="YouTube URL or local audio file path.")
    p.add_argument("--search", help="YouTube search query (uses top result via yt-dlp).")
    p.add_argument("--auto-search", action="store_true", help="Auto-search YouTube from MusicXML title.")
    p.add_argument("--manifest", type=Path, help="JSON list of benchmark cases for batch evaluation.")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Cache directory for WAVs.")
    p.add_argument("--top", type=int, default=8, help="Number of worst measures to report.")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    p.add_argument("--all-measures", action="store_true", help="Include all measures in JSON output.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    results: list[AudioEvalResult] = []

    if args.manifest:
        cases = json.loads(args.manifest.read_text(encoding="utf-8"))
        for case in cases:
            results.append(
                evaluate_single(
                    musicxml_path=Path(case["musicxml"]) if case.get("musicxml") else None,
                    pdf_path=Path(case["pdf"]) if case.get("pdf") else None,
                    engine=str(case.get("engine", args.engine)),
                    audio_source=case.get("audio"),
                    search_query=case.get("search"),
                    auto_search=bool(case.get("auto_search", False)),
                    cache_dir=args.cache_dir,
                    top_n=args.top,
                )
            )
    else:
        results.append(
            evaluate_single(
                musicxml_path=args.musicxml,
                pdf_path=args.pdf,
                engine=args.engine,
                audio_source=args.audio,
                search_query=args.search,
                auto_search=args.auto_search,
                cache_dir=args.cache_dir,
                top_n=args.top,
            )
        )

    if args.as_json:
        mean_combined = sum(r.combined_loss for r in results) / max(1, len(results))
        payload = {
            "mean_combined_loss": round(mean_combined, 5),
            "cases": [r.to_dict(include_all_measures=args.all_measures) for r in results],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for res in results:
            print(_format_report(res))
            print()
        if len(results) > 1:
            mean_combined = sum(r.combined_loss for r in results) / len(results)
            print(f"Corpus mean combined loss ({len(results)} cases): {mean_combined:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
