"""Log-mel and PCEN acoustic feature extraction + contract spectrogram export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.audio.windows import load_mono_audio
from src.config_loader import AppConfig, load_config


def compute_log_mel(
    y: np.ndarray,
    sr: int,
    n_mels: int = 64,
    n_fft: int = 1024,
    hop_length: int = 320,
    fmin: float = 50.0,
    fmax: float = 14000.0,
) -> np.ndarray:
    """Compute log-mel spectrogram (dB) matching shape (n_mels, n_frames)."""
    if len(y) == 0:
        return np.zeros((n_mels, 1), dtype=np.float32)
    mel = librosa.feature.melspectrogram(
        y=np.asarray(y, dtype=np.float32),
        sr=int(sr),
        n_fft=int(n_fft),
        hop_length=int(hop_length),
        n_mels=int(n_mels),
        fmin=float(fmin),
        fmax=min(float(fmax), 0.49 * sr),
        power=2.0,
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def compute_pcen(
    y: np.ndarray,
    sr: int,
    n_mels: int = 64,
    n_fft: int = 1024,
    hop_length: int = 320,
    fmin: float = 50.0,
    fmax: float = 14000.0,
) -> np.ndarray:
    """Compute Per-Channel Energy Normalization (PCEN) spectrogram (n_mels, n_frames)."""
    if len(y) == 0:
        return np.zeros((n_mels, 1), dtype=np.float32)
    mel_power = librosa.feature.melspectrogram(
        y=np.asarray(y, dtype=np.float32),
        sr=int(sr),
        n_fft=int(n_fft),
        hop_length=int(hop_length),
        n_mels=int(n_mels),
        fmin=float(fmin),
        fmax=min(float(fmax), 0.49 * sr),
        power=1.0,
    )
    # librosa.pcen expects magnitude-scaled input in 2**31 range or scaled S*(2**31) for numerical stability.
    scaled = np.maximum(mel_power, 0.0) * (2.0**31)
    pcen = librosa.pcen(scaled, sr=int(sr), hop_length=int(hop_length))
    return pcen.astype(np.float32)


def mel_spectrogram(audio_path: str | Path, sr: int = 32000, n_mels: int = 64) -> np.ndarray:
    """Compatibility helper used by src/explain.py for quick log-mel extraction."""
    y, actual_sr, _ = load_mono_audio(audio_path, target_sr=sr)
    return compute_log_mel(y, actual_sr, n_mels=n_mels)


def save_spectrogram_image(
    spec_2d: np.ndarray,
    dest_path: str | Path,
) -> Path:
    """Render 2D spectrogram (log-mel or PCEN) to dark-themed PNG for dashboard /media/spectrogram/."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=120)
    ax.imshow(spec_2d, origin="lower", aspect="auto", cmap="magma")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout(pad=0.05)
    fig.savefig(dest, facecolor="#10160f")
    plt.close(fig)
    return dest


def extract_spectrogram_payload(
    audio_path: str | Path,
    cfg: AppConfig | None = None,
    obs_id: str | None = None,
    save_png: bool = False,
    outputs_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compute log-mel & PCEN matrices and contract-compatible spectrogram summary + PNG URL."""
    cfg = cfg or load_config()
    pre = cfg.audio.preprocessing
    sr = int(cfg.audio.primary.sample_rate)
    y, sr, duration_s = load_mono_audio(audio_path, target_sr=sr)

    log_mel = compute_log_mel(
        y,
        sr,
        n_mels=int(pre.n_mels),
        n_fft=int(pre.n_fft),
        hop_length=int(pre.hop_length),
        fmin=float(pre.fmin_hz),
        fmax=float(pre.fmax_hz),
    )
    pcen = (
        compute_pcen(
            y,
            sr,
            n_mels=int(pre.n_mels),
            n_fft=int(pre.n_fft),
            hop_length=int(pre.hop_length),
            fmin=float(pre.fmin_hz),
            fmax=float(pre.fmax_hz),
        )
        if pre.pcen_enabled
        else None
    )

    spectrogram_url = None
    png_path = None
    if save_png and obs_id:
        out_base = Path(outputs_dir) if outputs_dir is not None else cfg.paths.resolve(cfg.paths.outputs_dir)
        dest = out_base / "spectrograms" / f"{obs_id}.png"
        display_mat = pcen if pcen is not None else log_mel
        save_spectrogram_image(display_mat, dest)
        png_path = str(dest)
        spectrogram_url = f"/media/spectrogram/{obs_id}.png"

    return {
        "sample_rate_hz": sr,
        "duration_s": round(duration_s, 4),
        "n_mels": int(pre.n_mels),
        "log_mel": log_mel,
        "pcen": pcen,
        "log_mel_mean": round(float(np.mean(log_mel)), 4),
        "pcen_mean": round(float(np.mean(pcen)), 4) if pcen is not None else None,
        "png_path": png_path,
        "spectrogram_url": spectrogram_url,
    }
