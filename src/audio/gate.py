"""Biological acoustic gate combining BirdNET animal/non-animal probs, quality flags, and calib-tuned threshold."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from src.audio.quality import WindowQuality
from src.config_loader import AppConfig
from src.openset.scores import assert_splits_allowed


@dataclass
class BioGateResult:
    p_biological: float
    p_noise: float
    bio_gate_passed: bool
    is_noise: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def compute_biological_score(
    *,
    is_silent: bool,
    is_clipped: bool,
    quality_score: float,
    wind_burst_score: float,
    is_wind_transient: bool,
    broadband_noise_score: float,
    bio_band_energy_ratio: float,
    birdnet_animal_prob: float,
    birdnet_non_animal_prob: float,
) -> tuple[float, list[str]]:
    """Compute window-level p_biological without blindly discarding quiet calls or low-freq mammals."""
    # Quiet/distant calls with BirdNET animal evidence (>= 0.20) are NOT empty silence.
    if is_silent and birdnet_animal_prob < 0.20:
        return 0.02, ["silent_window"]

    bn_net = float(np.clip(birdnet_animal_prob * (1.0 - 0.85 * birdnet_non_animal_prob), 0.0, 1.0))
    q_eff = max(float(quality_score), 0.35 if birdnet_animal_prob >= 0.45 else float(quality_score))
    raw_score = 0.62 * bn_net + 0.25 * q_eff + 0.13 * max(0.0, 1.0 - float(broadband_noise_score))

    # Only apply low-freq wind penalty when BirdNET does NOT hear a biological signal (protects pig/cow/frog calls).
    reasons: list[str] = []
    if (is_wind_transient or wind_burst_score >= 0.45) and birdnet_animal_prob < 0.30:
        raw_score -= 0.20 * float(wind_burst_score)
        reasons.append("wind_transient")
    if broadband_noise_score > 0.55 and birdnet_animal_prob < 0.35:
        raw_score -= 0.25 * float(broadband_noise_score - 0.55) / 0.45
        reasons.append("broadband_noise")
    if birdnet_non_animal_prob >= 0.50 and birdnet_non_animal_prob > birdnet_animal_prob:
        raw_score -= 0.25 * float(birdnet_non_animal_prob)
        reasons.append("birdnet_non_animal")
    if is_clipped:
        raw_score -= 0.08
    if bio_band_energy_ratio < 0.10 and birdnet_animal_prob < 0.20:
        raw_score -= 0.08

    return float(np.clip(raw_score, 0.01, 0.99)), reasons


def score_window_biological(
    quality: WindowQuality,
    birdnet_animal_prob: float,
    birdnet_non_animal_prob: float,
    cfg: AppConfig,
) -> BioGateResult:
    """Combine BirdNET animal/non-animal probabilities, quality diagnostics, and bio-band energy."""
    p_bio, reasons = compute_biological_score(
        is_silent=quality.is_silent,
        is_clipped=quality.is_clipped,
        quality_score=quality.quality_score,
        wind_burst_score=quality.wind_burst_score,
        is_wind_transient=quality.is_wind_transient,
        broadband_noise_score=quality.broadband_noise_score,
        bio_band_energy_ratio=quality.bio_band_energy_ratio,
        birdnet_animal_prob=birdnet_animal_prob,
        birdnet_non_animal_prob=birdnet_non_animal_prob,
    )
    p_noise = float(np.clip(1.0 - p_bio, 0.01, 0.99))

    gate_th = float(cfg.gates.audio_bio_threshold)
    bio_passed = bool(p_bio >= gate_th)
    is_noise = bool(not bio_passed and p_bio < float(cfg.gates.audio_borderline_min))

    if not reasons:
        reasons.append("biological_activity" if bio_passed else "low_biological_energy")

    return BioGateResult(
        p_biological=round(p_bio, 4),
        p_noise=round(p_noise, 4),
        bio_gate_passed=bio_passed,
        is_noise=is_noise,
        reason=",".join(reasons),
    )


def aggregate_recording_gate(window_gates: list[BioGateResult], cfg: AppConfig) -> BioGateResult:
    """Pool window-level biological gate results using peak biological window + noise fraction."""
    if not window_gates:
        return BioGateResult(
            p_biological=0.0,
            p_noise=1.0,
            bio_gate_passed=False,
            is_noise=True,
            reason="no_windows",
        )

    p_bios = np.array([g.p_biological for g in window_gates], dtype=np.float32)
    p_bio_agg = float(0.65 * np.max(p_bios) + 0.35 * np.percentile(p_bios, 75))
    p_noise_agg = float(np.clip(1.0 - p_bio_agg, 0.0, 1.0))

    gate_th = float(cfg.gates.audio_bio_threshold)
    border_th = float(cfg.gates.audio_borderline_min)
    bio_passed = bool(p_bio_agg >= gate_th)
    is_noise = bool(p_bio_agg < border_th)
    best_reason = window_gates[int(np.argmax(p_bios))].reason

    return BioGateResult(
        p_biological=round(p_bio_agg, 4),
        p_noise=round(p_noise_agg, 4),
        bio_gate_passed=bio_passed,
        is_noise=is_noise,
        reason=best_reason,
    )


def calibrate_audio_gate_threshold(
    calib_p_bio: np.ndarray,
    calib_is_noise: np.ndarray,
    calib_splits: list[str],
    min_noise_spec: float = 0.88,
) -> float:
    """Tune audio biological gate threshold strictly on calib split (never touches test splits)."""
    assert_splits_allowed(calib_splits, {"calib"}, context="calibrate_audio_gate_threshold")
    scores = np.asarray(calib_p_bio, dtype=np.float32)
    noise_mask = np.asarray(calib_is_noise, dtype=bool)
    bio_mask = ~noise_mask
    if not np.any(noise_mask) or not np.any(bio_mask):
        return 0.35

    best_th = 0.35
    best_bal = -1.0
    for th in np.linspace(0.20, 0.65, 46):
        bio_rec = float(np.mean(scores[bio_mask] >= th))
        noi_spec = float(np.mean(scores[noise_mask] < th))
        if noi_spec >= min_noise_spec:
            bal = 0.5 * bio_rec + 0.5 * noi_spec
            if bal > best_bal:
                best_bal = bal
                best_th = float(th)
    return round(best_th, 3)
