"""Reference audio fetching (YouTube/local) and MuseScore WAV synthesis."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

from omr_engines.pdf_exporter import find_musescore_binary

DEFAULT_CACHE_DIR = Path(".audio_bench_cache")
DEFAULT_SAMPLE_RATE = 22050


class AudioFetchError(RuntimeError):
    """Raised when reference audio retrieval or MusicXML synthesis fails."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _require_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise AudioFetchError("ffmpeg not found in PATH (install via `brew install ffmpeg`).")
    return ffmpeg


def convert_to_mono_wav(
    input_path: Path,
    output_wav: Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Path:
    """Convert any audio file to mono PCM WAV at `sample_rate` Hz using ffmpeg."""
    ffmpeg = _require_ffmpeg()
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = output_wav.with_suffix(".tmp.wav")
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(tmp_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not tmp_wav.is_file() or tmp_wav.stat().st_size == 0:
        if tmp_wav.exists():
            tmp_wav.unlink()
        raise AudioFetchError(f"ffmpeg conversion failed: {(proc.stderr or '')[:300]}")
    tmp_wav.replace(output_wav)
    return output_wav


def extract_search_query(musicxml_path: Path) -> str:
    """Derive a YouTube search query from MusicXML title/composer metadata."""
    try:
        root = ET.parse(musicxml_path).getroot()
    except ET.ParseError:
        return musicxml_path.stem.replace("_", " ").replace("-", " ").strip()

    parts: list[str] = []
    for xpath in ("work/work-title", "movement-title"):
        val = (root.findtext(xpath) or "").strip()
        if val and val not in parts:
            parts.append(val)

    if not parts:
        for credit in root.findall("credit"):
            ctype = (credit.findtext("credit-type") or "").strip().lower()
            words = " ".join(
                (w.text or "").strip() for w in credit.findall("credit-words") if (w.text or "").strip()
            ).strip()
            if words and (ctype in {"title", ""} or not parts):
                parts.append(words)
                if len(parts) >= 2:
                    break

    composer = ""
    for creator in root.findall("identification/creator"):
        if (creator.get("type") or "").lower() == "composer" and (creator.text or "").strip():
            composer = creator.text.strip()
            break
    if composer and composer.lower() not in " ".join(parts).lower():
        parts.append(composer)

    query = " ".join(parts).strip()
    return query or musicxml_path.stem.replace("_", " ").replace("-", " ").strip()


def _run_yt_dlp(args: list[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
    extra = ["--js-runtimes", f"node:{node_bin}", "--remote-components", "ejs:github"] if (node_bin := shutil.which("node")) else []
    cmd = [sys.executable, "-m", "yt_dlp", *extra, *args]
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AudioFetchError(f"yt-dlp execution failed: {exc}") from exc


def fetch_reference_audio(
    source: str | None = None,
    search_query: str | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> tuple[Path, dict[str, str]]:
    """Fetch and cache a mono WAV reference audio from a local path, URL, or YouTube search."""
    if not source and not search_query:
        raise AudioFetchError("Provide either a local path/URL (`source`) or `search_query`.")

    ref_dir = cache_dir / "ref"
    ref_dir.mkdir(parents=True, exist_ok=True)

    # Local file path
    if source and not source.startswith(("http://", "https://", "ytsearch")):
        local_path = Path(source).expanduser().resolve()
        if not local_path.is_file():
            raise AudioFetchError(f"Reference audio file not found: {local_path}")
        key = f"local_{_sha256_file(local_path)}_{sample_rate}"
        cached_wav = ref_dir / f"{key}.wav"
        if not cached_wav.is_file():
            convert_to_mono_wav(local_path, cached_wav, sample_rate=sample_rate)
        return cached_wav, {"source": str(local_path), "title": local_path.stem, "kind": "local"}

    # Remote URL or ytsearch1:<query>
    target = source if source else f"ytsearch1:{search_query}"
    lookup_key = _sha256_text(target)
    meta_file = ref_dir / f"yt_{lookup_key}.meta.json"
    cached_wav = ref_dir / f"yt_{lookup_key}_{sample_rate}.wav"

    if cached_wav.is_file() and meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        return cached_wav, meta

    _require_ffmpeg()
    info_proc = _run_yt_dlp(["--no-playlist", "--dump-single-json", target], timeout=60)
    if info_proc.returncode != 0 or not info_proc.stdout.strip():
        raise AudioFetchError(f"yt-dlp metadata lookup failed: {(info_proc.stderr or '')[:300]}")

    raw_info = json.loads(info_proc.stdout)
    entry = raw_info["entries"][0] if raw_info.get("entries") else raw_info
    video_url = str(entry.get("webpage_url") or target)
    video_id = str(entry.get("id") or lookup_key)
    title = str(entry.get("title") or search_query or video_id)
    duration = str(entry.get("duration") or "")

    raw_template = ref_dir / f"raw_{lookup_key}.%(ext)s"
    dl_proc = _run_yt_dlp(
        ["--no-playlist", "-f", "bestaudio/best", "-o", str(raw_template), video_url],
        timeout=180,
    )
    if dl_proc.returncode != 0:
        raise AudioFetchError(f"yt-dlp download failed: {(dl_proc.stderr or '')[:300]}")

    downloaded = sorted(ref_dir.glob(f"raw_{lookup_key}.*"))
    if not downloaded:
        raise AudioFetchError(f"yt-dlp did not produce an audio file for {video_url}")

    try:
        convert_to_mono_wav(downloaded[0], cached_wav, sample_rate=sample_rate)
    finally:
        for tmp in downloaded:
            tmp.unlink(missing_ok=True)

    meta = {
        "kind": "youtube",
        "video_id": video_id,
        "title": title,
        "url": video_url,
        "duration_s": duration,
        "query": search_query or "",
    }
    meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return cached_wav, meta


def synthesize_musicxml(
    musicxml_path: Path,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    mscore_bin: Path | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    timeout: int = 120,
) -> Path:
    """Synthesize a MusicXML file to a cached mono WAV via local MuseScore CLI."""
    if not musicxml_path.is_file():
        raise AudioFetchError(f"MusicXML file not found: {musicxml_path}")

    synth_dir = cache_dir / "synth"
    synth_dir.mkdir(parents=True, exist_ok=True)
    digest = _sha256_file(musicxml_path)
    cached_wav = synth_dir / f"score_{digest}_{sample_rate}.wav"
    if cached_wav.is_file() and cached_wav.stat().st_size > 0:
        return cached_wav

    binary = mscore_bin or find_musescore_binary()
    if binary is None or not binary.is_file():
        raise AudioFetchError("MuseScore binary not found (set MUSESCORE_BIN or install MuseScore 4).")

    raw_wav = synth_dir / f"raw_{digest}.wav"
    if raw_wav.exists():
        raw_wav.unlink()

    try:
        proc = subprocess.run(
            [str(binary), str(musicxml_path), "-o", str(raw_wav)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AudioFetchError(f"MuseScore WAV synthesis failed: {exc}") from exc

    # MuseScore 4 on macOS may exit 134 on shutdown after writing a valid WAV.
    if not raw_wav.is_file() or raw_wav.stat().st_size == 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise AudioFetchError(f"MuseScore produced no WAV (exit={proc.returncode}): {err[:300]}")

    try:
        convert_to_mono_wav(raw_wav, cached_wav, sample_rate=sample_rate)
    finally:
        raw_wav.unlink(missing_ok=True)
    return cached_wav
