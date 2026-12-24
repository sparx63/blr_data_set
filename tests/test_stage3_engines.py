"""Stage 3 tests: window slicing, audio quality flags, denoise policy, vision ambiguous-empty, cache hits, seeded training."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio.embed import embed_audio_observation
from src.audio.features import compute_log_mel, compute_pcen
from src.audio.gate import score_window_biological
from src.audio.quality import analyze_window_quality, maybe_denoise_window
from src.audio.windows import slice_audio_windows
from src.config_loader import load_config
from src.models.heads import (
    evaluate_predictions,
    predict_head_probs,
    train_and_calibrate_head,
)
from src.vision.detect import detect_image
from src.vision.embed import embed_visual_observation
from src.vision.quality import analyze_image_quality


def test_window_slicing_long_soundscape_and_short_clip() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    sr = cfg.audio.primary.sample_rate  # 32000

    # Long soundscape (7.5s) -> overlapping 3.0s windows with 1.5s hop: [0..3], [1.5..4.5], [3..6], [4.5..7.5]
    long_sig = np.zeros(int(7.5 * sr), dtype=np.float32)
    long_rec = slice_audio_windows(long_sig, sr, cfg, file_path="long.wav")
    assert long_rec.is_short_clip is False
    assert len(long_rec.windows) == 4
    assert long_rec.windows[0].start_s == 0.0
    assert long_rec.windows[1].start_s == 1.5
    assert all(len(w.signal) == int(3.0 * sr) for w in long_rec.windows)

    # Short clip (1.8s) -> kept intact as 1 window, padded for encoder but unpadded for quality
    short_sig = np.zeros(int(1.8 * sr), dtype=np.float32)
    short_rec = slice_audio_windows(short_sig, sr, cfg, file_path="short.wav")
    assert short_rec.is_short_clip is True
    assert len(short_rec.windows) == 1
    assert len(short_rec.windows[0].signal) == int(3.0 * sr)
    assert len(short_rec.windows[0].unpadded_signal) == int(1.8 * sr)


def test_audio_quality_flags_features_and_default_no_denoise() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    sr = 32000
    t = np.linspace(0, 3.0, 3 * sr, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(7)

    # 1. Silence
    silent = np.zeros_like(t)
    q_silent = analyze_window_quality(silent, sr, cfg)
    assert q_silent.is_silent is True
    gate_silent = score_window_biological(q_silent, birdnet_animal_prob=0.1, birdnet_non_animal_prob=0.5, cfg=cfg)
    assert gate_silent.bio_gate_passed is False
    assert gate_silent.is_noise is True

    # 2. Clipping
    clipped = np.clip(2.5 * np.sin(2 * np.pi * 1500 * t), -1.0, 1.0).astype(np.float32)
    q_clip = analyze_window_quality(clipped, sr, cfg)
    assert q_clip.is_clipped is True

    # 3. Wind / low-freq burst
    wind = (0.35 * np.sin(2 * np.pi * 70 * t) * (1.0 + 0.8 * np.sin(2 * np.pi * 1.5 * t))).astype(np.float32)
    q_wind = analyze_window_quality(wind, sr, cfg)
    assert q_wind.is_wind_transient is True
    assert q_wind.wind_burst_score >= cfg.audio.preprocessing.wind_burst_threshold

    # 4. Broadband stationary white noise -> high broadband flatness, low SNR
    broadband = rng.normal(0, 0.15, size=len(t)).astype(np.float32)
    q_bb = analyze_window_quality(broadband, sr, cfg)
    assert q_bb.broadband_noise_score > 0.55

    # Default config must NOT denoise (Kong 2017)
    sig_default, q_after_default = maybe_denoise_window(broadband, sr, q_bb, cfg)
    assert q_after_default.denoise_applied is False
    assert np.array_equal(sig_default, broadband)

    # Enabled denoise + SNR < threshold DOES apply & log
    cfg_dn = load_config(
        ROOT / "configs" / "default.yaml",
        overrides={"audio": {"preprocessing": {"denoise_enabled": True, "denoise_snr_threshold_db": 8.0}}},
    )
    sig_dn, q_after_dn = maybe_denoise_window(broadband, sr, q_bb, cfg_dn)
    assert q_after_dn.denoise_applied is True
    assert "applied_highpass_spectral_gate" in q_after_dn.denoise_note
    assert not np.array_equal(sig_dn, broadband)

    # Clean biological chirp -> log_mel + pcen + passes bio gate
    chirp = (0.25 * np.sin(2 * np.pi * 2400 * t) * (np.sin(2 * np.pi * 2.0 * t) > 0)).astype(np.float32)
    mel = compute_log_mel(chirp, sr)
    pcen = compute_pcen(chirp, sr)
    assert mel.shape[0] == 64 and pcen.shape == mel.shape
    q_bio = analyze_window_quality(chirp, sr, cfg)
    gate_bio = score_window_biological(q_bio, birdnet_animal_prob=0.88, birdnet_non_animal_prob=0.02, cfg=cfg)
    assert gate_bio.bio_gate_passed is True
    assert gate_bio.is_noise is False


def test_vision_ambiguous_empty_on_low_quality_and_timelapse() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")

    class _EmptyDetector:
        def generate_detections_one_image(self, *args, **kwargs):
            return {"detections": []}

    # Blurry / all-dark low-quality frame marked empty by MegaDetector -> MUST become ambiguous, not noise
    dark = Image.fromarray(np.full((128, 128, 3), 5, dtype=np.uint8))
    det_dark = detect_image(dark, cfg, detector=_EmptyDetector())
    assert det_dark.detector_category == "empty"
    assert det_dark.decision_state == "ambiguous"
    assert det_dark.untrusted_empty is True
    assert det_dark.is_noise is False

    # Sharp textured frame with time_lapse trigger -> MUST ALSO become ambiguous when empty
    rng = np.random.default_rng(11)
    sharp_arr = rng.integers(30, 220, size=(128, 128, 3), dtype=np.uint8)
    sharp = Image.fromarray(sharp_arr)
    q_sharp = analyze_image_quality(sharp, cfg, explicit_trigger="time_lapse")
    assert q_sharp.trigger_type == "time_lapse"
    assert q_sharp.is_low_quality is False
    det_tl = detect_image(sharp, cfg, quality=q_sharp, detector=_EmptyDetector())
    assert det_tl.decision_state == "ambiguous"
    assert det_tl.untrusted_empty is True

    # Clean motion-triggered textured empty frame -> trusted noise/empty
    det_clean_empty = detect_image(sharp, cfg, explicit_trigger="motion", detector=_EmptyDetector())
    assert det_clean_empty.decision_state == "noise"
    assert det_clean_empty.is_noise is True


def test_audio_and_vision_cache_hit_on_second_run(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    sr = 32000
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    wav_path = tmp_path / "call.wav"
    sf.write(str(wav_path), 0.2 * np.sin(2 * np.pi * 1800 * t), sr)

    img_path = tmp_path / "cam.jpg"
    img = Image.new("RGB", (128, 128), color=(70, 90, 60))
    ImageDraw.Draw(img).rectangle([32, 32, 96, 96], fill=(180, 140, 80))
    img.save(img_path)

    aud_calls = {"n": 0}
    vis_calls = {"n": 0}

    def fake_bn(signals, _cfg):
        aud_calls["n"] += 1
        w = len(signals)
        return (
            np.ones((w, 1280), dtype=np.float32),
            np.full(w, 0.85, dtype=np.float32),
            np.full(w, 0.05, dtype=np.float32),
            [[{"label": "Turdus merula_Eurasian Blackbird", "score": 0.85}] for _ in range(w)],
        )

    class _AnimalDetector:
        def generate_detections_one_image(self, *args, **kwargs):
            vis_calls["n"] += 1
            return {"detections": [{"category": "1", "conf": 0.91, "bbox": [0.2, 0.2, 0.5, 0.5]}]}

    def fake_enc(crop, _cfg):
        v = np.ones(384, dtype=np.float32)
        return v / np.linalg.norm(v), "dinov2_small"

    r1_a = embed_audio_observation(wav_path, cfg, root=tmp_path, primary_infer_fn=fake_bn)
    r2_a = embed_audio_observation(wav_path, cfg, root=tmp_path, primary_infer_fn=fake_bn)
    assert r1_a["cache_hit"] is False
    assert r2_a["cache_hit"] is True
    assert aud_calls["n"] == 1
    assert np.allclose(r1_a["embedding"], r2_a["embedding"])

    r1_v = embed_visual_observation(img_path, cfg, root=tmp_path, detector=_AnimalDetector(), encoder_fn=fake_enc)
    r2_v = embed_visual_observation(img_path, cfg, root=tmp_path, detector=_AnimalDetector(), encoder_fn=fake_enc)
    assert r1_v["cache_hit"] is False
    assert r2_v["cache_hit"] is True
    assert vis_calls["n"] == 1
    assert np.allclose(r1_v["embedding"], r2_v["embedding"])


def test_head_training_and_calibration_reproducible_with_seed() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml", overrides={"project": {"seed": 123}})
    rng = np.random.default_rng(123)
    classes = ["bird", "dog", "cat"]

    def make_split(n_per_class: int) -> tuple[np.ndarray, list[str]]:
        xs, ys = [], []
        for idx, c in enumerate(classes):
            center = np.zeros(64, dtype=np.float32)
            center[idx * 10 : (idx + 1) * 10] = 2.0
            for _ in range(n_per_class):
                xs.append(center + rng.normal(0, 0.7, size=64).astype(np.float32))
                ys.append(c)
        return np.stack(xs, axis=0), ys

    X_tr, y_tr = make_split(20)
    X_cal, y_cal = make_split(10)
    X_val, y_val = make_split(10)
    X_tst, y_tst = make_split(12)

    a1 = train_and_calibrate_head("audio", X_tr, y_tr, X_cal, y_cal, X_val, y_val, cfg)
    a2 = train_and_calibrate_head("audio", X_tr, y_tr, X_cal, y_cal, X_val, y_val, cfg)
    assert a1.head_type == a2.head_type
    assert a1.temperature == a2.temperature
    assert a1.calib_summary == a2.calib_summary

    p1, _ = predict_head_probs(a1, X_tst)
    p2, _ = predict_head_probs(a2, X_tst)
    assert np.allclose(p1, p2)

    y_idx = np.array([a1.classes.index(y) for y in y_tst], dtype=np.int64)
    q = np.array([0.8 if i % 2 == 0 else 0.2 for i in range(len(y_idx))], dtype=np.float32)
    ev = evaluate_predictions(p1, y_idx, a1.classes, qualities=q, low_quality_threshold=0.45)
    assert ev["accuracy"] >= 0.85
    assert ev["clean_subset"]["n"] > 0 and ev["low_quality_subset"]["n"] > 0
