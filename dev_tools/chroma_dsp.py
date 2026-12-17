"""Pure-NumPy WAV loader, tuning estimator, and CENS chromagram extractor."""

from __future__ import annotations

from pathlib import Path
import wave
import numpy as np


def load_mono_wav(wav_path: Path) -> tuple[np.ndarray, int]:
    """Load a 16-bit PCM WAV file into a float64 mono array in [-1.0, 1.0]."""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got {sampwidth} in {wav_path}")
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    return samples, sr


def trim_silence(
    y: np.ndarray,
    frame_length: int = 2048,
    hop_length: int = 512,
    top_db: float = 45.0,
) -> tuple[np.ndarray, int, int]:
    """Trim leading and trailing silence below `-top_db` relative to peak RMS."""
    if len(y) < frame_length:
        return y, 0, len(y)

    frames = np.lib.stride_tricks.sliding_window_view(y, frame_length)[::hop_length]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak = float(np.max(rms))
    if peak <= 1e-9:
        return y, 0, len(y)

    threshold = peak * (10.0 ** (-top_db / 20.0))
    active = np.flatnonzero(rms >= threshold)
    if len(active) == 0:
        return y, 0, len(y)

    start = int(active[0] * hop_length)
    end = min(len(y), int(active[-1] * hop_length + frame_length))
    return y[start:end], start, end


def _stft_power(y: np.ndarray, n_fft: int, hop_length: int) -> np.ndarray:
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    window = np.hanning(n_fft).astype(np.float64)
    frames = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::hop_length]
    spec = np.fft.rfft(frames * window[None, :], axis=1)
    return (spec.real * spec.real + spec.imag * spec.imag).T


def estimate_tuning_semitones(
    y: np.ndarray,
    sr: int,
    n_fft: int = 4096,
    hop_length: int = 4096,
) -> float:
    """Estimate global tuning deviation from A4=440 Hz in [-0.5, +0.5] semitones."""
    power = _stft_power(y, n_fft=n_fft, hop_length=hop_length)
    avg_spec = np.mean(power, axis=1)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    # Restrict to musical fundamental/harmonic range [110 Hz, 2000 Hz].
    mask = (freqs >= 110.0) & (freqs <= 2000.0)
    idx_all = np.flatnonzero(mask)
    if len(idx_all) < 3:
        return 0.0

    sub = avg_spec[idx_all]
    peaks = np.flatnonzero((sub[1:-1] > sub[:-2]) & (sub[1:-1] > sub[2:])) + 1
    if len(peaks) == 0:
        return 0.0

    # Keep top 40 strongest spectral peaks for robust tuning estimation.
    top_k = peaks[np.argsort(sub[peaks])[-40:]]
    deviations: list[float] = []
    weights: list[float] = []
    for p in top_k:
        k = int(idx_all[p])
        # Parabolic interpolation around peak bin.
        a, b, c = avg_spec[k - 1], avg_spec[k], avg_spec[k + 1]
        denom = a - 2.0 * b + c
        delta = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
        freq = (k + delta) * sr / float(n_fft)
        if freq <= 0:
            continue
        midi = 69.0 + 12.0 * np.log2(freq / 440.0)
        dev = midi - round(midi)
        deviations.append(float(dev))
        weights.append(float(b))

    if not deviations:
        return 0.0
    # Circular weighted median/mean on [-0.5, 0.5] semitones.
    angles = 2.0 * np.pi * np.asarray(deviations)
    w = np.asarray(weights)
    mean_angle = float(np.arctan2(np.sum(w * np.sin(angles)), np.sum(w * np.cos(angles))))
    return float(mean_angle / (2.0 * np.pi))


def _build_chroma_filterbank(
    sr: int,
    n_fft: int,
    tuning_semitones: float = 0.0,
    fmin: float = 65.4,
    fmax: float = 4200.0,
) -> np.ndarray:
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    fb = np.zeros((12, len(freqs)), dtype=np.float64)
    ref_a4 = 440.0 * (2.0 ** (tuning_semitones / 12.0))
    sigma = 0.35

    for k, freq in enumerate(freqs):
        if freq < fmin or freq > fmax:
            continue
        midi = 69.0 + 12.0 * np.log2(freq / ref_a4)
        pc = midi % 12.0
        for c in range(12):
            diff = abs(pc - c)
            diff = min(diff, 12.0 - diff)
            if diff <= 1.5:
                fb[c, k] = np.exp(-0.5 * (diff / sigma) ** 2)

    col_sum = np.sum(fb, axis=0, keepdims=True)
    fb = np.where(col_sum > 1e-12, fb / np.where(col_sum > 1e-12, col_sum, 1.0), 0.0)
    return fb


def extract_chroma_cens(
    y: np.ndarray,
    sr: int,
    hop_length: int = 2205,
    n_fft: int = 4096,
    tuning_semitones: float = 0.0,
    smooth_len: int = 5,
) -> np.ndarray:
    """Compute CENS-style 12-bin chromagram robust to timbre, lyrics, and compression."""
    power = _stft_power(y, n_fft=n_fft, hop_length=hop_length)
    fb = _build_chroma_filterbank(sr=sr, n_fft=n_fft, tuning_semitones=tuning_semitones)
    chroma = fb @ power

    # L1 normalize per frame + logarithmic compression (CENS energy quantization proxy).
    l1 = np.sum(chroma, axis=0, keepdims=True)
    chroma = np.where(l1 > 1e-10, chroma / np.where(l1 > 1e-10, l1, 1.0), 1.0 / 12.0)
    chroma = np.log1p(10.0 * chroma)

    # Temporal Hann smoothing across frames.
    n_frames = chroma.shape[1]
    win = min(smooth_len, n_frames)
    if win >= 3:
        kernel = np.hanning(win + 2)[1:-1]
        kernel /= np.sum(kernel)
        padded = np.pad(chroma, ((0, 0), (win // 2, win - 1 - win // 2)), mode="edge")
        smoothed = np.empty_like(chroma)
        for c in range(12):
            smoothed[c] = np.convolve(padded[c], kernel, mode="valid")
        chroma = smoothed

    # Final L2 normalization per column.
    l2 = np.linalg.norm(chroma, axis=0, keepdims=True)
    return chroma / np.where(l2 > 1e-10, l2, 1.0)
