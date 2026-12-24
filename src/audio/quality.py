"""Pre-processing acoustic quality checks & SNR-gated conditional denoising (Kong 2017)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import butter, sosfilt

from src.config_loader import AppConfig


@dataclass
class WindowQuality:
    """Quality diagnostics measured BEFORE any filtering or denoising."""

    rms: float
    peak: float
    snr_db: float
    is_silent: bool
    is_clipped: bool
    clipping_ratio: float
    wind_burst_score: float
    is_wind_transient: bool
    broadband_noise_score: float
    bio_band_energy_ratio: float
    quality_score: float
    denoise_applied: bool = False
    denoise_note: str = "not_applied"

    def to_dict(self) -> dict:
        return asdict(self)


def _stft_power(y: np.ndarray, n_fft: int = 1024, hop_length: int = 256) -> np.ndarray:
    """Fast Hann-windowed STFT power matrix (freq_bins, n_frames) via numpy."""
    if len(y) == 0:
        return np.zeros((n_fft // 2 + 1, 1), dtype=np.float32)
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)), mode="constant")
    n_frames = 1 + max(0, (len(y) - n_fft) // hop_length)
    win = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::hop_length][:n_frames]
    spec = np.fft.rfft(frames * win[None, :], axis=1)
    return (np.abs(spec) ** 2).T.astype(np.float32)


def analyze_window_quality(signal: np.ndarray, sr: int, cfg: AppConfig) -> WindowQuality:
    """Measure SNR, silence, clipping, wind bursts, broadband noise, and bio-band energy BEFORE denoising."""
    pre = cfg.audio.preprocessing
    y = np.asarray(signal, dtype=np.float32)
    if len(y) == 0:
        return WindowQuality(
            rms=0.0,
            peak=0.0,
            snr_db=-10.0,
            is_silent=True,
            is_clipped=False,
            clipping_ratio=0.0,
            wind_burst_score=0.0,
            is_wind_transient=False,
            broadband_noise_score=0.0,
            bio_band_energy_ratio=0.0,
            quality_score=0.0,
        )

    rms = float(np.sqrt(np.mean(y**2)))
    peak = float(np.max(np.abs(y)))
    is_silent = bool(rms < float(pre.empty_rms_threshold))

    clip_thresh = float(pre.clipping_threshold)
    clipping_ratio = float(np.mean(np.abs(y) >= clip_thresh))
    is_clipped = bool(clipping_ratio >= float(pre.clipping_ratio_warn))

    # Frame-level RMS for SNR estimation without needing an external noise profile.
    frame_len = max(256, int(0.05 * sr))
    hop = max(128, frame_len // 2)
    if len(y) >= frame_len:
        frames = np.lib.stride_tricks.sliding_window_view(y, frame_len)[::hop]
        frame_rms = np.sqrt(np.mean(frames**2, axis=1))
        sig_lvl = float(np.percentile(frame_rms, 90))
        noise_lvl = float(np.percentile(frame_rms, 10))
    else:
        sig_lvl = rms
        noise_lvl = rms

    if is_silent:
        snr_db = -10.0
    else:
        snr_db = float(np.clip(20.0 * np.log10((sig_lvl + 1e-6) / (noise_lvl + 1e-6)), -10.0, 60.0))

    n_fft = int(pre.n_fft)
    psd = _stft_power(y, n_fft=n_fft, hop_length=max(128, int(pre.hop_length)))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / max(1, sr))
    total_energy = float(np.sum(psd)) + 1e-9

    # Low-frequency wind / handling transient energy & burstiness.
    low_mask = freqs <= float(pre.wind_low_freq_hz)
    low_energy_ratio = float(np.sum(psd[low_mask]) / total_energy) if np.any(low_mask) else 0.0
    if np.any(low_mask) and psd.shape[1] > 1:
        low_frame_e = np.sum(psd[low_mask], axis=0)
        low_crest = float(np.max(low_frame_e) / (np.median(low_frame_e) + 1e-9))
        burst_bonus = float(np.clip((low_crest - 2.0) / 8.0, 0.0, 0.35))
    else:
        burst_bonus = 0.0
    wind_burst_score = float(np.clip(low_energy_ratio + burst_bonus * low_energy_ratio, 0.0, 1.0))
    is_wind_transient = bool((not is_silent) and (wind_burst_score >= float(pre.wind_burst_threshold)))

    # Biological band energy ratio ([bio_band_low_hz, bio_band_high_hz]).
    bio_mask = (freqs >= float(pre.bio_band_low_hz)) & (freqs <= float(pre.bio_band_high_hz))
    bio_band_energy_ratio = float(np.sum(psd[bio_mask]) / total_energy) if np.any(bio_mask) else 0.0

    # Broadband flatness (geometric mean / arithmetic mean of PSD above wind cutoff).
    flat_mask = freqs >= float(pre.wind_low_freq_hz)
    sub_psd = np.mean(psd[flat_mask], axis=1) + 1e-12 if np.any(flat_mask) else np.mean(psd, axis=1) + 1e-12
    geo_mean = float(np.exp(np.mean(np.log(sub_psd))))
    arith_mean = float(np.mean(sub_psd))
    broadband_noise_score = 0.0 if is_silent else float(np.clip(geo_mean / (arith_mean + 1e-12), 0.0, 1.0))

    # Combined quality score in [0, 1].
    if is_silent:
        quality_score = 0.05
    else:
        snr_term = float(np.clip((snr_db + 2.0) / 24.0, 0.0, 1.0))
        clip_penalty = float(np.clip(clipping_ratio * 8.0, 0.0, 0.45))
        wind_penalty = float(np.clip(wind_burst_score * 0.45, 0.0, 0.35))
        flat_penalty = float(np.clip((broadband_noise_score - 0.35) * 0.5, 0.0, 0.3))
        quality_score = float(np.clip(snr_term - clip_penalty - wind_penalty - flat_penalty, 0.05, 1.0))

    return WindowQuality(
        rms=round(rms, 6),
        peak=round(peak, 6),
        snr_db=round(snr_db, 3),
        is_silent=is_silent,
        is_clipped=is_clipped,
        clipping_ratio=round(clipping_ratio, 6),
        wind_burst_score=round(wind_burst_score, 4),
        is_wind_transient=is_wind_transient,
        broadband_noise_score=round(broadband_noise_score, 4),
        bio_band_energy_ratio=round(bio_band_energy_ratio, 4),
        quality_score=round(quality_score, 4),
    )


def maybe_denoise_window(
    signal: np.ndarray,
    sr: int,
    quality: WindowQuality,
    cfg: AppConfig,
) -> tuple[np.ndarray, WindowQuality]:
    """Never denoise by default; apply conservative spectral-gating highpass ONLY if enabled and SNR < threshold."""
    pre = cfg.audio.preprocessing
    if not bool(pre.denoise_enabled):
        return signal, quality
    if quality.is_silent or quality.snr_db >= float(pre.denoise_snr_threshold_db):
        return signal, quality

    # High-pass above wind rumble + mild stationary Wiener spectral suppression.
    cutoff = min(float(pre.highpass_hz), 0.45 * sr)
    sos = butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    hp = sosfilt(sos, signal.astype(np.float32)).astype(np.float32)

    n_fft = int(pre.n_fft)
    hop = max(128, int(pre.hop_length))
    if len(hp) >= n_fft:
        win = np.hanning(n_fft).astype(np.float32)
        pad_tail = (hop - (len(hp) - n_fft) % hop) % hop
        y_pad = np.pad(hp, (0, pad_tail))
        frames = np.lib.stride_tricks.sliding_window_view(y_pad, n_fft)[::hop]
        spec = np.fft.rfft(frames * win[None, :], axis=1)
        mag = np.abs(spec)
        noise_floor = np.percentile(mag, 15, axis=0, keepdims=True)
        gain = np.clip((mag - 1.2 * noise_floor) / (mag + 1e-8), 0.15, 1.0)
        clean_frames = np.fft.irfft(spec * gain, n=n_fft, axis=1).astype(np.float32)
        out = np.zeros(len(y_pad), dtype=np.float32)
        norm = np.zeros(len(y_pad), dtype=np.float32)
        for i, f in enumerate(clean_frames):
            s = i * hop
            out[s : s + n_fft] += f * win
            norm[s : s + n_fft] += win**2
        denoised = (out / np.maximum(norm, 1e-6))[: len(signal)].astype(np.float32)
    else:
        denoised = hp

    updated = WindowQuality(
        **{
            **quality.to_dict(),
            "denoise_applied": True,
            "denoise_note": f"applied_highpass_spectral_gate_snr_{quality.snr_db:.2f}dB_below_{pre.denoise_snr_threshold_db}dB",
        }
    )
    return denoised, updated
