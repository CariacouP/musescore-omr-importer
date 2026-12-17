"""Subsequence DTW audio-to-score aligner (pure NumPy, automatic transposition & offset)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from dev_tools.chroma_dsp import (
    estimate_tuning_semitones,
    extract_chroma_cens,
    load_mono_wav,
    trim_silence,
)

DEFAULT_SAMPLE_RATE = 22050
DEFAULT_HOP_LENGTH = 2205  # 100 ms/frame (10 Hz CENS standard for MIR alignment)


@dataclass(frozen=True)
class AlignmentResult:
    """Result of aligning a synthesized score WAV against a reference recording."""

    global_loss: float
    transposition_semitones: int
    tuning_offset_bins: float
    score_offset_s: float
    score_active_duration_s: float
    ref_duration_s: float
    ref_match_start_s: float
    ref_match_end_s: float
    subsequence_mode: bool
    frame_times_s: tuple[float, ...]
    frame_losses: tuple[float, ...]
    frame_ref_times_s: tuple[float, ...]


def _normalize_columns(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=0, keepdims=True)
    safe = np.where(norms > 1e-8, norms, 1.0)
    return matrix / safe


def _dtw_music(cost: np.ndarray, subseq: bool) -> np.ndarray:
    """Vectorized DTW using MIR step set {(1, 1), (1, 2), (2, 1)} with backtracking.

    Supports tempo ratios from 0.5x to 2.0x while preventing degenerate stalls.
    Returns warping path as (K, 2) int array of (i_score, j_ref) in forward order.
    """
    n, m = cost.shape
    if n == 1:
        best_j = int(np.argmin(cost[0])) if subseq else 0
        return np.array([[0, best_j]], dtype=np.int64)
    if m == 1:
        return np.column_stack([np.arange(n, dtype=np.int64), np.zeros(n, dtype=np.int64)])

    inf = 1e18
    dp = np.full((n, m), inf, dtype=np.float64)
    # Backpointer codes: 0=(1,1), 1=(1,2), 2=(2,1)
    ptr = np.full((n, m), -1, dtype=np.int8)

    if subseq:
        dp[0, :] = cost[0, :]
    else:
        dp[0, 0] = cost[0, 0]

    for i in range(1, n):
        c_row = cost[i]
        # Candidate 0: from (i-1, j-1)
        prev0 = np.full(m, inf, dtype=np.float64)
        prev0[1:] = dp[i - 1, :-1]

        # Candidate 1: from (i-1, j-2)
        prev1 = np.full(m, inf, dtype=np.float64)
        if m >= 2:
            prev1[2:] = dp[i - 1, :-2]

        # Candidate 2: from (i-2, j-1)
        prev2 = np.full(m, inf, dtype=np.float64)
        if i >= 2:
            prev2[1:] = dp[i - 2, :-1]

        best = prev0
        best_code = np.zeros(m, dtype=np.int8)

        m1 = prev1 < best
        best = np.where(m1, prev1, best)
        best_code = np.where(m1, 1, best_code)

        m2 = prev2 < best
        best = np.where(m2, prev2, best)
        best_code = np.where(m2, 2, best_code)

        dp[i] = c_row + best
        ptr[i] = np.where(best < inf * 0.5, best_code, -1)

    end_j = int(np.argmin(dp[n - 1])) if subseq else m - 1
    if dp[n - 1, end_j] >= inf * 0.5:
        # Fallback when tempo ratio exceeds 2x: linear mapping.
        js = np.linspace(0, m - 1, n).round().astype(np.int64)
        return np.column_stack([np.arange(n, dtype=np.int64), js])

    path: list[tuple[int, int]] = []
    i, j = n - 1, end_j
    while i >= 0 and j >= 0:
        path.append((i, j))
        if i == 0:
            break
        code = int(ptr[i, j])
        if code == 0:
            i, j = i - 1, j - 1
        elif code == 1:
            i, j = i - 1, j - 2
        elif code == 2:
            i, j = i - 2, j - 1
        else:
            break
    path.reverse()
    return np.asarray(path, dtype=np.int64)


def align_chroma_matrices(
    score_chroma: np.ndarray,
    ref_chroma: np.ndarray,
    hop_length: int = DEFAULT_HOP_LENGTH,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    score_offset_s: float = 0.0,
    score_active_duration_s: float | None = None,
    ref_duration_s: float | None = None,
    tuning_offset_bins: float = 0.0,
) -> AlignmentResult:
    """Align score chroma to reference chroma across all 12 circular transpositions."""
    if score_chroma.ndim != 2 or score_chroma.shape[0] != 12 or score_chroma.shape[1] == 0:
        raise ValueError(f"Expected score_chroma shape (12, N>0), got {score_chroma.shape}")
    if ref_chroma.ndim != 2 or ref_chroma.shape[0] != 12 or ref_chroma.shape[1] == 0:
        raise ValueError(f"Expected ref_chroma shape (12, M>0), got {ref_chroma.shape}")

    n_score = score_chroma.shape[1]
    n_ref = ref_chroma.shape[1]
    use_subseq = n_ref >= (n_score + 1) // 2

    score_norm = _normalize_columns(score_chroma)
    best_loss = float("inf")
    best_shift = 0
    best_wp: np.ndarray | None = None
    best_dists: np.ndarray | None = None

    for shift in range(12):
        # Rolling ref down by `shift` aligns a recording sung +shift semitones higher.
        ref_shifted = np.roll(ref_chroma, -shift, axis=0)
        ref_norm = _normalize_columns(ref_shifted)
        cost_matrix = np.clip(1.0 - (score_norm.T @ ref_norm), 0.0, 1.0)
        wp = _dtw_music(cost_matrix, subseq=use_subseq)
        step_dists = cost_matrix[wp[:, 0], wp[:, 1]]
        mean_loss = float(np.mean(step_dists))
        if mean_loss < best_loss:
            best_loss = mean_loss
            best_shift = shift
            best_wp = wp
            best_dists = step_dists

    assert best_wp is not None and best_dists is not None
    signed_shift = best_shift - 12 if best_shift > 6 else best_shift
    frame_sec = hop_length / float(sample_rate)

    # Interpolate any skipped score frames (from (2, 1) steps) cleanly.
    wp_i = best_wp[:, 0].astype(np.float64)
    wp_j_t = best_wp[:, 1].astype(np.float64) * frame_sec
    all_i = np.arange(n_score, dtype=np.float64)
    per_frame_loss = np.interp(all_i, wp_i, best_dists)
    per_frame_ref_t = np.interp(all_i, wp_i, wp_j_t)
    per_frame_score_t = score_offset_s + all_i * frame_sec

    ref_start_s = float(best_wp[0, 1]) * frame_sec
    ref_end_s = float(best_wp[-1, 1]) * frame_sec
    active_dur = score_active_duration_s if score_active_duration_s is not None else n_score * frame_sec
    total_ref_dur = ref_duration_s if ref_duration_s is not None else n_ref * frame_sec

    return AlignmentResult(
        global_loss=round(best_loss, 5),
        transposition_semitones=signed_shift,
        tuning_offset_bins=round(tuning_offset_bins, 4),
        score_offset_s=round(score_offset_s, 3),
        score_active_duration_s=round(active_dur, 3),
        ref_duration_s=round(total_ref_dur, 3),
        ref_match_start_s=round(ref_start_s, 3),
        ref_match_end_s=round(ref_end_s, 3),
        subsequence_mode=use_subseq,
        frame_times_s=tuple(float(x) for x in per_frame_score_t),
        frame_losses=tuple(float(x) for x in per_frame_loss),
        frame_ref_times_s=tuple(float(x) for x in per_frame_ref_t),
    )


def align_audio_files(
    score_wav: Path,
    ref_wav: Path,
    hop_length: int = DEFAULT_HOP_LENGTH,
) -> AlignmentResult:
    """Load synthesized score WAV and reference WAV, then compute subsequence DTW alignment."""
    y_score, sr_score = load_mono_wav(score_wav)
    y_ref, sr_ref = load_mono_wav(ref_wav)
    if sr_score != sr_ref:
        raise ValueError(f"Sample rate mismatch: score={sr_score} Hz vs ref={sr_ref} Hz")
    if len(y_score) == 0:
        raise ValueError(f"Synthesized score audio is empty: {score_wav}")
    if len(y_ref) == 0:
        raise ValueError(f"Reference audio is empty: {ref_wav}")

    y_score_trim, start_idx, end_idx = trim_silence(y_score, top_db=45.0)
    if len(y_score_trim) < hop_length * 2:
        y_score_trim = y_score
        start_idx, end_idx = 0, len(y_score)

    score_offset_s = float(start_idx) / float(sr_score)
    score_active_s = float(end_idx - start_idx) / float(sr_score)
    ref_dur_s = float(len(y_ref)) / float(sr_ref)

    tuning = estimate_tuning_semitones(y_ref, sr=sr_ref)
    score_chroma = extract_chroma_cens(y_score_trim, sr=sr_score, hop_length=hop_length, tuning_semitones=0.0)
    ref_chroma = extract_chroma_cens(y_ref, sr=sr_ref, hop_length=hop_length, tuning_semitones=tuning)

    return align_chroma_matrices(
        score_chroma=score_chroma,
        ref_chroma=ref_chroma,
        hop_length=hop_length,
        sample_rate=sr_score,
        score_offset_s=score_offset_s,
        score_active_duration_s=score_active_s,
        ref_duration_s=ref_dur_s,
        tuning_offset_bins=tuning,
    )
