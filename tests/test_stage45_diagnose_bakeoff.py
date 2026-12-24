"""Stage 4.5 regression tests: audio gate quiet/low-freq guards, dark-IR ambiguity, bakeoff artifacts & config selection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio.gate import calibrate_audio_gate_threshold, score_window_biological
from src.audio.quality import WindowQuality
from src.config_loader import load_config
from src.vision.detect import detect_image
from src.vision.quality import analyze_image_quality


def test_audio_gate_protects_quiet_bird_and_low_freq_mammal() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")

    # Regression 1: Quiet biological bird call (rms < 0.015, high BirdNET prob) must NOT be killed as silence.
    q_quiet = WindowQuality(
        rms=0.008,
        peak=0.05,
        snr_db=6.0,
        is_silent=True,
        is_clipped=False,
        clipping_ratio=0.0,
        wind_burst_score=0.01,
        is_wind_transient=False,
        broadband_noise_score=0.20,
        bio_band_energy_ratio=0.70,
        quality_score=0.05,
    )
    res_quiet = score_window_biological(q_quiet, birdnet_animal_prob=0.90, birdnet_non_animal_prob=0.01, cfg=cfg)
    assert res_quiet.bio_gate_passed is True
    assert res_quiet.is_noise is False

    # Regression 2: Low-frequency vocalization (e.g., pig/cow < 250Hz energy triggering wind flag) with BirdNET >= 0.30.
    q_lowfreq = WindowQuality(
        rms=0.08,
        peak=0.35,
        snr_db=14.0,
        is_silent=False,
        is_clipped=False,
        clipping_ratio=0.0,
        wind_burst_score=0.85,
        is_wind_transient=True,
        broadband_noise_score=0.15,
        bio_band_energy_ratio=0.25,
        quality_score=0.40,
    )
    res_mammal = score_window_biological(q_lowfreq, birdnet_animal_prob=0.44, birdnet_non_animal_prob=0.02, cfg=cfg)
    assert res_mammal.bio_gate_passed is True
    assert res_mammal.is_noise is False

    # True non-biological noise still blocked.
    q_real_noise = WindowQuality(
        rms=0.05,
        peak=0.25,
        snr_db=1.0,
        is_silent=False,
        is_clipped=False,
        clipping_ratio=0.0,
        wind_burst_score=0.80,
        is_wind_transient=True,
        broadband_noise_score=0.75,
        bio_band_energy_ratio=0.15,
        quality_score=0.15,
    )
    res_noise = score_window_biological(q_real_noise, birdnet_animal_prob=0.02, birdnet_non_animal_prob=0.65, cfg=cfg)
    assert res_noise.bio_gate_passed is False
    assert res_noise.is_noise is True

    # Calib threshold function rejects test splits.
    th = calibrate_audio_gate_threshold(
        np.array([0.1, 0.2, 0.7, 0.8], dtype=np.float32),
        np.array([True, True, False, False]),
        ["calib", "calib", "calib", "calib"],
    )
    assert 0.20 <= th <= 0.65


def test_dark_night_ir_empty_marked_ambiguous_not_noise() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")

    class _EmptyDet:
        def generate_detections_one_image(self, *args, **kwargs):
            return {"detections": []}

    # Sharp textured dark IR image (brightness ~ 0.16, above 0.12 exposure floor but < 0.22 dark-IR cutoff).
    rng = np.random.default_rng(5)
    ir_arr = rng.integers(25, 60, size=(128, 128, 3), dtype=np.uint8)
    ir_img = Image.fromarray(ir_arr)
    q_ir = analyze_image_quality(ir_img, cfg, explicit_trigger="motion")
    assert 0.12 <= q_ir.brightness < 0.22
    det = detect_image(ir_img, cfg, quality=q_ir, detector=_EmptyDet())
    assert det.decision_state == "ambiguous"
    assert det.untrusted_empty is True
    assert det.is_noise is False


def test_stage45_bakeoff_and_after_metrics_valid() -> None:
    bakeoff_path = ROOT / "outputs" / "stage45_bakeoff.json"
    eval_path = ROOT / "outputs" / "openset_eval.json"
    assert bakeoff_path.exists() and eval_path.exists()

    bk = json.loads(bakeoff_path.read_text(encoding="utf-8"))
    assert len(bk["audio_bakeoff"]) == 4
    assert len(bk["vision_bakeoff"]) == 4
    assert bk["fusion_expanded_test_known"]["proxy_paired_count"] >= 7
    assert bk["fusion_expanded_test_known"]["conflict_pair_caught_ambiguous"] is True

    # Verify all AUROCs in winning vision (bioclip_2_whole) and audio (clap) are strictly > 0.50
    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    for meth in ("msp", "energy", "knn", "mahalanobis"):
        assert ev["openset"]["vision"]["methods"][meth]["auroc"] > 0.50
        assert ev["openset"]["audio"]["methods"][meth]["auroc"] > 0.90
