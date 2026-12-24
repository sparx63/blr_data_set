"""Audio loading and window slicing (sliding windows for soundscapes, whole clip for short audio)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from src.config_loader import AppConfig


@dataclass
class AudioWindow:
    """Single analysis window extracted from an audio recording."""

    window_idx: int
    start_s: float
    end_s: float
    signal: np.ndarray  # Fixed length (window_samples) float32 mono for encoders
    unpadded_signal: np.ndarray  # Exact samples present in the window for quality checks
    sample_rate: int
    is_short_clip: bool


@dataclass
class WindowedRecording:
    """Full recording metadata and sliced analysis windows."""

    file_path: str
    sample_rate: int
    duration_s: float
    is_short_clip: bool
    windows: list[AudioWindow]


def load_mono_audio(path: str | Path, target_sr: int = 32000) -> tuple[np.ndarray, int, float]:
    """Load audio as mono float32 resampled to target_sr, returning (waveform, sr, duration_s)."""
    p = Path(path)
    try:
        y, orig_sr = sf.read(str(p), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1, dtype=np.float32)
    except (OSError, RuntimeError, ValueError):
        y, orig_sr = librosa.load(str(p), sr=None, mono=True)
        y = np.asarray(y, dtype=np.float32)

    orig_sr = int(orig_sr)
    if len(y) == 0:
        return np.zeros(0, dtype=np.float32), target_sr, 0.0

    duration_s = float(len(y) / orig_sr)
    if orig_sr != target_sr:
        g = int(np.gcd(orig_sr, target_sr))
        up = target_sr // g
        down = orig_sr // g
        if up <= 64 and down <= 64:
            y = resample_poly(y, up, down).astype(np.float32)
        else:
            y = librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)

    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return y, target_sr, duration_s


def slice_audio_windows(
    waveform: np.ndarray,
    sr: int,
    cfg: AppConfig,
    file_path: str = "",
) -> WindowedRecording:
    """Slice long soundscapes into configured overlapping windows; keep short clips whole."""
    window_s = float(cfg.audio.primary.window_s)
    hop_s = float(cfg.audio.primary.hop_s)
    max_windows = int(cfg.audio.primary.max_windows_per_clip)

    n_samples = len(waveform)
    duration_s = float(n_samples / sr) if sr > 0 else 0.0
    win_len = max(1, int(round(window_s * sr)))
    hop_len = max(1, int(round(hop_s * sr)))

    if n_samples == 0:
        empty = np.zeros(win_len, dtype=np.float32)
        return WindowedRecording(
            file_path=file_path,
            sample_rate=sr,
            duration_s=0.0,
            is_short_clip=True,
            windows=[
                AudioWindow(
                    window_idx=0,
                    start_s=0.0,
                    end_s=0.0,
                    signal=empty,
                    unpadded_signal=np.zeros(0, dtype=np.float32),
                    sample_rate=sr,
                    is_short_clip=True,
                )
            ],
        )

    # Short clips (up to 1.15x window_s) stay intact as a single analysis window.
    if n_samples <= int(round(win_len * 1.15)):
        unpadded = waveform.astype(np.float32)
        if len(unpadded) < win_len:
            padded = np.pad(unpadded, (0, win_len - len(unpadded)), mode="constant")
        else:
            padded = unpadded[:win_len]
        return WindowedRecording(
            file_path=file_path,
            sample_rate=sr,
            duration_s=duration_s,
            is_short_clip=True,
            windows=[
                AudioWindow(
                    window_idx=0,
                    start_s=0.0,
                    end_s=duration_s,
                    signal=padded.astype(np.float32),
                    unpadded_signal=unpadded,
                    sample_rate=sr,
                    is_short_clip=True,
                )
            ],
        )

    # Long soundscape: generate sliding window starts.
    starts: list[int] = list(range(0, max(1, n_samples - win_len + 1), hop_len))
    last_start = starts[-1]
    if last_start + win_len < n_samples:
        remaining = n_samples - (last_start + win_len)
        if remaining >= int(0.25 * sr):
            starts.append(max(0, n_samples - win_len))

    # Bound CPU work on very long soundscapes via uniform stride subsampling.
    if len(starts) > max_windows:
        indices = np.linspace(0, len(starts) - 1, num=max_windows, dtype=int)
        starts = [starts[int(i)] for i in indices]

    windows: list[AudioWindow] = []
    for idx, start in enumerate(starts):
        seg = waveform[start : start + win_len].astype(np.float32)
        padded = np.pad(seg, (0, win_len - len(seg)), mode="constant") if len(seg) < win_len else seg
        windows.append(
            AudioWindow(
                window_idx=idx,
                start_s=float(start / sr),
                end_s=float(min(n_samples, start + win_len) / sr),
                signal=padded.astype(np.float32),
                unpadded_signal=seg,
                sample_rate=sr,
                is_short_clip=False,
            )
        )

    return WindowedRecording(
        file_path=file_path,
        sample_rate=sr,
        duration_s=duration_s,
        is_short_clip=False,
        windows=windows,
    )


def load_and_window_audio(path: str | Path, cfg: AppConfig) -> WindowedRecording:
    """Convenience loader: load mono audio at primary sample rate and slice into windows."""
    y, sr, _ = load_mono_audio(path, target_sr=int(cfg.audio.primary.sample_rate))
    return slice_audio_windows(y, sr, cfg, file_path=str(path))
