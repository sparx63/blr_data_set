"""Stage U2 tests: multi-label overlapping-window acoustic event detection and interval evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import app
from src.audio.events import (
    detect_audio_events,
    merge_window_hits_into_intervals,
)
from src.config_loader import load_config
from src.schemas import AudioEventInterval, ObservationPrediction

ROOT = Path(__file__).resolve().parents[1]


def test_merge_adjacent_windows_into_timed_intervals() -> None:
    cfg = load_config(ROOT / "configs/default.yaml")
    window_rows = [
        {
            "window_idx": 0,
            "start_s": 0.0,
            "end_s": 3.0,
            "quality": 0.85,
            "p_biological": 0.90,
            "bio_gate_passed": True,
            "is_noise": False,
            "hits": [{"label": "Psilopogon viridis_White-cheeked Barbet", "score": 0.91}],
        },
        {
            "window_idx": 1,
            "start_s": 1.5,
            "end_s": 4.5,
            "quality": 0.86,
            "p_biological": 0.92,
            "bio_gate_passed": True,
            "is_noise": False,
            "hits": [
                {"label": "Psilopogon viridis_White-cheeked Barbet", "score": 0.88},
                {"label": "Pycnonotus jocosus_Red-whiskered Bulbul", "score": 0.42},
            ],
        },
        {
            "window_idx": 2,
            "start_s": 3.0,
            "end_s": 6.0,
            "quality": 0.80,
            "p_biological": 0.88,
            "bio_gate_passed": True,
            "is_noise": False,
            "hits": [{"label": "Pycnonotus jocosus_Red-whiskered Bulbul", "score": 0.93}],
        },
        {
            "window_idx": 3,
            "start_s": 4.5,
            "end_s": 7.5,
            "quality": 0.25,
            "p_biological": 0.12,
            "bio_gate_passed": False,
            "is_noise": True,
            "hits": [{"label": "Homo sapiens_Human vocal", "score": 0.81}],
        },
    ]

    events = merge_window_hits_into_intervals(window_rows, cfg, obs_id="TEST_OVL")
    assert len(events) == 2
    by_canon = {e.canonical_label: e for e in events}
    assert set(by_canon.keys()) == {"white_cheeked_barbet", "red_whiskered_bulbul"}
    assert by_canon["white_cheeked_barbet"].start_s == 0.0
    assert by_canon["white_cheeked_barbet"].end_s == 4.5
    assert by_canon["white_cheeked_barbet"].window_count == 2
    assert by_canon["red_whiskered_bulbul"].start_s == 1.5
    assert by_canon["red_whiskered_bulbul"].end_s == 6.0
    assert by_canon["red_whiskered_bulbul"].waveform_separation_claimed is False


def test_detect_audio_events_with_mock_infer_fn(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs/default.yaml")
    sr = int(cfg.audio.primary.sample_rate)
    t = np.linspace(0, 9.0, sr * 9, endpoint=False, dtype=np.float32)
    # 1.2 kHz pure biological whistle in [0..9s]
    wav = (0.3 * np.sin(2.0 * np.pi * 1200.0 * t)).astype(np.float32)
    wav_p = tmp_path / "long_call.wav"
    sf.write(str(wav_p), wav, sr)

    def _fake_infer(signals, _cfg):
        n = len(signals)
        embs = np.ones((n, 1280), dtype=np.float32)
        ap = np.full(n, 0.88, dtype=np.float32)
        nap = np.full(n, 0.04, dtype=np.float32)
        hints = [
            [{"label": "Corvus splendens_House Crow", "score": 0.78}]
            if i in (0, 1, 2)
            else [{"label": "Psilopogon haemacephalus_Coppersmith Barbet", "score": 0.74}]
            for i in range(n)
        ]
        return embs, ap, nap, hints

    out = detect_audio_events(wav_p, cfg, obs_id="SYNTH_LONG", primary_infer_fn=_fake_infer)
    assert out["windows_analyzed"] >= 4
    assert out["waveform_separation_claimed"] is False
    assert out["overlap_detected"] is True
    assert len(out["events"]) == 2
    for ev in out["events"]:
        AudioEventInterval.model_validate(ev.model_dump())


def test_events_eval_and_api_contract() -> None:
    eval_path = ROOT / "outputs" / "events_eval.json"
    if eval_path.exists():
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
        assert ev["available"] is True
        assert ev["waveform_separation_claimed"] is False
        assert ev["n_files"] == 6
        assert ev["n_gt_intervals"] == 12
        assert ev["low_n_indicative"] is True
        assert 0.0 <= ev["interval_precision"] <= 1.0
        assert 0.0 <= ev["interval_recall"] <= 1.0

    client = TestClient(app)
    r = client.get("/api/events")
    assert r.status_code == 200
    body = r.json()
    assert body["waveform_separation_claimed"] is False
    assert "overlap_eval" in body

    preds_p = ROOT / "outputs" / "predictions.json"
    if preds_p.exists():
        preds = json.loads(preds_p.read_text(encoding="utf-8"))
        first_aud = next((x for x in preds if x.get("audio")), None)
        assert first_aud is not None
        ObservationPrediction.model_validate(first_aud)
        r_obs = client.get(f"/api/events?obs_id={first_aud['obs_id']}")
        assert r_obs.status_code == 200
        assert r_obs.json()["obs_id"] == first_aud["obs_id"]
