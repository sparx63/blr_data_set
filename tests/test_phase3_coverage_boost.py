"""Phase 3 coverage tests: mock_server, API router branches, audio/vision features, synthetic stage 3->5 pipeline."""

from __future__ import annotations

import sys
import wave
from pathlib import Path
from typing import Any
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.mock_server as mock_srv
import app.server as srv
from src.adaption.twist_batch import run_twist_adaption
from src.audio.embed import audio_cache_path, compute_content_hash
from src.audio.features import (
    compute_log_mel,
    compute_pcen,
    extract_spectrogram_payload,
    mel_spectrogram,
    save_spectrogram_image,
)
from src.config_loader import load_config
from src.discovery.run import run_stage5
from src.incremental.engine import _per_species_eval, _predict_single, _run_recording_disjoint_3split_eval
from src.openset.run import run_stage4
from src.pipeline.run_all import run_all
from src.vision.detect import detect_image
from src.vision.embed import vision_cache_path
from src.vision.quality import analyze_image_quality


def _write_test_wav(path: Path, sr: int = 32000, dur_s: float = 3.2, freq: float = 660.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False)
    sig = (0.3 * np.sin(2.0 * np.pi * freq * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())


def test_mock_server_routes_and_filters() -> None:
    mc = TestClient(mock_srv.app)
    assert mc.get("/").status_code in (200, 404)
    assert mc.get("/api/health").json()["mock_mode"] is True
    assert mc.get("/api/pipeline/status").status_code == 200
    assert mc.post("/api/pipeline/run", json={}).status_code == 202

    preds = mc.get("/api/predictions?limit=5&sort_by=confidence").json()
    assert preds["total"] >= 1
    oid = preds["items"][0]["obs_id"]
    assert mc.get("/api/predictions?state=potential_unknown&modality=audio&search=a").status_code == 200
    assert mc.get("/api/predictions?modality=both&sort_by=timestamp").status_code == 200
    assert mc.get(f"/api/predictions/{oid}").status_code == 200
    assert mc.get("/api/predictions/DOES_NOT_EXIST_999").status_code == 404

    assert mc.get("/api/metrics").status_code == 200
    assert mc.get("/api/clusters").status_code == 200
    assert isinstance(mc.get("/api/umap").json(), list)
    assert isinstance(mc.get("/api/umap?modality_space=audio").json(), list)
    assert mc.get("/api/audit").status_code == 200
    assert mc.get("/api/habitat/sites").json()["can_detect_animals"] is False

    paired = mc.get("/api/predictions?modality=both&limit=1").json()["items"]
    pid = paired[0]["obs_id"] if paired else oid
    assert mc.get(f"/api/whatif/{pid}?drop=audio").status_code == 200
    assert mc.get(f"/api/whatif/{pid}?drop=image").status_code == 200
    assert mc.get("/api/whatif/NOPE_404").status_code == 404
    assert mc.post("/api/speak", json={"obs_id": oid}).status_code == 200
    assert (
        mc.post(f"/api/observations/{oid}/review", json={"status": "confirmed", "reviewer": "tester"}).status_code
        == 200
    )


def test_real_api_router_branches_and_filters(tmp_path: Path, monkeypatch) -> None:
    srv.reset_rate_limits()
    client = TestClient(srv.app)

    preds = client.get("/api/predictions?limit=5&sort_by=confidence").json()
    assert len(preds["items"]) >= 1
    first = preds["items"][0]
    oid = first["obs_id"]

    # Predictions query filter branches
    assert (
        client.get(f"/api/predictions?state={first['state']}&site={first['site']}&sort_by=timestamp").status_code == 200
    )
    assert client.get("/api/predictions?modality=audio&min_priority=0.1&search=sigur").status_code == 200
    assert client.get("/api/predictions?modality=both").status_code == 200
    assert client.get("/api/predictions/NO_SUCH_OBS_123").status_code == 404

    # Job status missing + pipeline run
    assert client.get("/api/run/status?job_id=missing_job").status_code == 404
    assert client.post("/api/pipeline/run", json={}).status_code == 202

    # Events, report html, umap spaces, whatif missing/image/404
    assert client.get("/api/events?include_simulated=false").status_code == 200
    assert client.get(f"/api/events?obs_id={oid}").status_code == 200
    assert client.get("/api/events?obs_id=NO_SUCH_OBS_123").status_code == 404
    assert client.get("/api/report?format=html").status_code == 200
    assert client.get("/api/umap").status_code == 200
    assert client.get(f"/api/whatif/{oid}?drop=image").status_code == 200
    assert client.get("/api/whatif/NO_SUCH_OBS_123?drop=audio").status_code == 404

    # Ghost filter query branches
    assert client.get("/api/ghost/sites?split=CAL&wave=W0&min_psi=0.1&limit=5").status_code == 200
    assert client.get("/api/ghost/trends?split=BLIND&masked_only=false&limit=5").status_code == 200
    assert client.get("/api/media/status/NOT_BUNDLED_999").json()["media_included"] is False
    assert client.get(f"/api/media/status/{oid}").status_code == 200

    # /api/speak mocked ElevenLabs synthesis + cache + error fallback
    monkeypatch.setenv("ELEVENLABS_API_KEY", "dummy-test-key")
    monkeypatch.setattr(srv.cfg.integrations.elevenlabs, "enabled", True)
    monkeypatch.setattr(srv, "OUTPUTS_DIR", tmp_path)
    srv.reset_rate_limits()

    class _FakeResp:
        status_code = 200
        content = b"OggS-fake-audio"

    with patch("app.server.requests.post", return_value=_FakeResp()):
        r_synth = client.post("/api/speak", json={"obs_id": oid})
        assert r_synth.status_code == 200
        assert r_synth.json()["status"] == "synthesized"

    r_cached = client.post("/api/speak", json={"obs_id": oid})
    assert r_cached.status_code == 200
    assert r_cached.json()["status"] == "cached"

    # /api/analyze invalid extension when ENABLE_LIVE_ANALYZE=1 + temp bundle
    bundle_p = tmp_path / "bundle.joblib"
    joblib.dump({"artifacts": {}}, bundle_p)
    monkeypatch.setenv("ENABLE_LIVE_ANALYZE", "1")
    monkeypatch.setattr(srv.cfg.models, "bundle_path", str(bundle_p))
    r_bad_ext = client.post("/api/analyze", files={"file": ("bad.txt", b"hello", "text/plain")})
    assert r_bad_ext.status_code == 400
    srv.reset_rate_limits()


def test_audio_features_and_vision_quality_on_synthetic_inputs(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    wav_p = tmp_path / "synth.wav"
    _write_test_wav(wav_p)

    y = np.sin(2.0 * np.pi * 440.0 * np.linspace(0, 1.0, 32000)).astype(np.float32)
    lm = compute_log_mel(y, 32000, n_mels=64)
    pc = compute_pcen(y, 32000, n_mels=64)
    assert lm.shape[0] == 64 and pc.shape[0] == 64
    assert compute_log_mel(np.array([], dtype=np.float32), 32000).shape == (64, 1)
    assert compute_pcen(np.array([], dtype=np.float32), 32000).shape == (64, 1)

    m2 = mel_spectrogram(wav_p)
    assert m2.shape[0] == 64
    png_out = save_spectrogram_image(lm, tmp_path / "spec.png")
    assert png_out.exists()

    payload = extract_spectrogram_payload(wav_p, cfg, obs_id="SYNTH_WAV", save_png=True, outputs_dir=tmp_path)
    assert payload["n_mels"] == 64 and payload["spectrogram_url"] is not None

    img = Image.new("RGB", (224, 224), color=(110, 140, 90))
    img_p = tmp_path / "frame.jpg"
    img.save(img_p)
    q = analyze_image_quality(img, cfg, file_path=img_p)
    assert 0.0 <= q.quality_score <= 1.0

    class _DummyMD:
        def generate_detections_one_image(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"detections": [{"category": "1", "conf": 0.91, "bbox": [0.1, 0.1, 0.5, 0.5]}]}

    det = detect_image(img, cfg, quality=q, file_path=img_p, detector=_DummyMD(), save_crop=True, outputs_dir=tmp_path)
    assert det.detector_category == "animal" and det.animal_found is True
    assert isinstance(det.bbox_xywh_norm, list)

    class _EmptyMD:
        def generate_detections_one_image(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"detections": []}

    det_e = detect_image(img, cfg, quality=q, file_path=img_p, detector=_EmptyMD())
    assert det_e.detector_category == "empty"


def test_synthetic_stage3_to_stage5_incremental_and_pipeline_e2e(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml").model_copy(deep=True)
    cfg.audio.secondary.enabled = False
    cfg.audio.events.enabled = False
    cfg.vision.detector.enabled = False
    cfg.models.mlp_enabled = False
    cfg.clustering.hdbscan_min_cluster_size = 3
    cfg.clustering.pca_n_components = 8
    cfg.paths.clean_dir = "data/clean"
    cfg.paths.cache_dir = "cache"
    cfg.paths.outputs_dir = "outputs"
    cfg.paths.manifest_parquet = "data/clean/observations_manifest.parquet"
    cfg.paths.splits_json = "data/clean/splits.json"
    cfg.paths.predictions_json = "outputs/predictions.json"
    cfg.paths.metrics_json = "outputs/metrics.json"
    cfg.paths.clusters_json = "outputs/clusters.json"
    cfg.models.bundle_path = "outputs/models_bundle.joblib"
    cfg.models.experiments_md = "docs/EXPERIMENTS.md"
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "catalog").mkdir(parents=True, exist_ok=True)
    (tmp_path / "outputs").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    aud_dir = tmp_path / "data" / "aud"
    img_dir = tmp_path / "data" / "img"
    aud_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    # Build balanced audio + image rows across train, calib, val_known, test_known, test_unknown, test_noise
    plan = [
        ("train", "dog", False, True, 4),
        ("train", "cat", False, True, 4),
        ("train", "noise", True, False, 3),
        ("calib", "dog", False, True, 3),
        ("calib", "cat", False, True, 3),
        ("calib", "noise", True, False, 3),
        ("val_known", "dog", False, True, 3),
        ("val_known", "cat", False, True, 3),
        ("test_known", "dog", False, True, 3),
        ("test_known", "cat", False, True, 3),
        ("test_unknown", "frog", False, True, 4),
        ("test_noise", "noise", True, False, 3),
    ]
    base_audio = {"dog": 0, "cat": 32, "frog": 64, "noise": 96}
    base_vis = {"dog": 0, "cat": 32, "frog": 64, "noise": 96}

    for sp_split, sp_lbl, is_n, is_lbl, count in plan:
        for k in range(count):
            oid_a = f"AUD_{sp_split}_{sp_lbl}_{k}"
            ap = aud_dir / f"{oid_a}.wav"
            _write_test_wav(ap, dur_s=3.0, freq=400.0 + k * 5.0)
            ch_a = compute_content_hash(ap)
            vec_a = np.zeros(1280, dtype=np.float32)
            vec_a[base_audio[sp_lbl] : base_audio[sp_lbl] + 16] = 1.0
            vec_a += rng.normal(0, 0.05, size=1280).astype(np.float32)
            vec_a /= np.linalg.norm(vec_a)
            np.savez_compressed(
                audio_cache_path(cfg, ch_a, root=tmp_path),
                embedding=vec_a,
                window_embeddings=vec_a.reshape(1, -1),
                secondary_embedding=np.array([], dtype=np.float32),
                sample_rate_hz=32000,
                duration_s=3.0,
                windows=1,
                p_biological=0.08 if is_n else 0.92,
                p_noise=0.92 if is_n else 0.08,
                bio_gate_passed=not is_n,
                is_noise=is_n,
                quality=0.25 if is_n else 0.90,
                snr_db=2.0 if is_n else 18.0,
                wind_burst_score=0.4 if is_n else 0.05,
                broadband_noise_score=0.5 if is_n else 0.1,
                is_clipped=False,
                is_silent=False,
                denoise_applied=False,
                noise_ratio=0.9 if is_n else 0.05,
                birdnet_animal_prob=0.1 if is_n else 0.9,
                birdnet_non_animal_prob=0.9 if is_n else 0.1,
                birdnet_top_labels=np.array([sp_lbl]),
                birdnet_top_scores=np.array([0.8]),
                spectrogram_url="",
                latency_ms=1.0,
            )
            rows.append(
                {
                    "obs_id": oid_a,
                    "modality": "audio",
                    "file_path": str(ap),
                    "content_hash": ch_a,
                    "species_label": sp_lbl,
                    "is_labelled": is_lbl,
                    "is_noise": is_n,
                    "split": sp_split,
                    "group_id": oid_a,
                    "site": "Sigur",
                    "device": "DEV_A",
                    "habitat": "shola",
                    "elevation_m": 1800.0,
                    "timestamp": "2026-12-20T06:00:00",
                    "lat": 11.4,
                    "lon": 76.7,
                    "link_id": None,
                    "quality_flags": "ok",
                }
            )

            oid_i = f"IMG_{sp_split}_{sp_lbl}_{k}"
            ip = img_dir / f"{oid_i}.jpg"
            Image.new("RGB", (64, 64), color=(80, 120, 80)).save(ip)
            ch_i = compute_content_hash(ip)
            vec_i = np.zeros(768, dtype=np.float32)
            vec_i[base_vis[sp_lbl] : base_vis[sp_lbl] + 16] = 1.0
            vec_i += rng.normal(0, 0.05, size=768).astype(np.float32)
            vec_i /= np.linalg.norm(vec_i)
            np.savez_compressed(
                vision_cache_path(cfg, ch_i, root=tmp_path),
                embedding=vec_i,
                backend="bioclip_2",
                quality_score=0.3 if is_n else 0.88,
                blur_var=300.0,
                brightness=0.5,
                is_low_quality=is_n,
                trigger_type="motion",
                detector_category="empty" if is_n else "animal",
                detector_confidence=0.1 if is_n else 0.9,
                bbox_xywh_norm=np.array([0.1, 0.1, 0.8, 0.8], dtype=np.float32),
                decision_state="empty" if is_n else "animal",
                animal_found=not is_n,
                bio_gate_passed=not is_n,
                is_noise=is_n,
                untrusted_empty=False,
                crop_path="",
                latency_ms=1.0,
            )
            rows.append(
                {
                    "obs_id": oid_i,
                    "modality": "image",
                    "file_path": str(ip),
                    "content_hash": ch_i,
                    "species_label": sp_lbl,
                    "is_labelled": is_lbl,
                    "is_noise": is_n,
                    "split": sp_split,
                    "group_id": oid_i,
                    "site": "Sigur",
                    "device": "DEV_V",
                    "habitat": "shola",
                    "elevation_m": 1800.0,
                    "timestamp": "2026-12-20T06:00:00",
                    "lat": 11.4,
                    "lon": 76.7,
                    "link_id": None,
                    "quality_flags": "ok",
                }
            )

    man_p = tmp_path / "data" / "clean" / "observations_manifest.parquet"
    man_p.parent.mkdir(parents=True, exist_ok=True)
    df_man = pd.DataFrame(rows)
    df_man.to_parquet(man_p, index=False)

    # Save cfg into tmp_path so run_all can load it cleanly
    cfg_yml = tmp_path / "cfg.yaml"
    import yaml

    cfg_yml.write_text(yaml.safe_dump(cfg.model_dump()), encoding="utf-8")

    out_all = run_all(
        config_path=cfg_yml,
        project_root=tmp_path,
        skip_data_build=True,
        skip_media_bundle=True,
    )
    assert "models_train" in out_all["stages"]
    assert "openset_fusion" in out_all["stages"]
    assert "discovery_priority_explain" in out_all["stages"]
    assert (tmp_path / "outputs" / "predictions.json").exists()
    assert (tmp_path / "outputs" / "clusters.json").exists()

    # Exercise run_stage4 + run_stage5 + incremental helpers on generated bundle
    bundle = joblib.load(tmp_path / "outputs" / "models_bundle.joblib")
    s4_out = run_stage4(cfg, project_root=tmp_path, command_str="test")
    assert "openset" in s4_out
    s5_out = run_stage5(cfg, project_root=tmp_path, command_str="test")
    assert "spaces" in s5_out

    # Test incremental helper functions directly
    from src.openset.scores import fit_openset_scorer

    aud_head = bundle["artifacts"]["audio"]
    X_aud = np.stack(
        [
            np.load(audio_cache_path(cfg, r["content_hash"], root=tmp_path))["embedding"]
            for r in rows
            if r["modality"] == "audio" and r["split"] == "train" and not r["is_noise"]
        ]
    )
    y_aud = [
        r["species_label"] for r in rows if r["modality"] == "audio" and r["split"] == "train" and not r["is_noise"]
    ]
    id_aud = [r["obs_id"] for r in rows if r["modality"] == "audio" and r["split"] == "train" and not r["is_noise"]]
    sc_aud = fit_openset_scorer("audio", aud_head, X_aud, y_aud, id_aud, ["train"] * len(y_aud), cfg)
    sc_aud.threshold = 0.5
    sc_aud.selected_methods = ["knn"]

    unk_vec = np.zeros(1280, dtype=np.float32)
    unk_vec[64:80] = 1.0
    unk_vec /= np.linalg.norm(unk_vec)
    pred_one = _predict_single(
        mod_norm="audio",
        emb=unk_vec,
        meta={
            "p_biological": 0.95,
            "bio_gate_passed": True,
            "is_noise": False,
            "quality": 0.9,
            "untrusted_empty": False,
            "borderline_detector": False,
        },
        head=aud_head,
        scorer=sc_aud,
        cfg=cfg,
        promoted_protos=[
            {"unknown_id": "UNKNOWN-001", "modality": "audio", "support_p10_cosine": 0.85, "centroid": unk_vec.tolist()}
        ],
        known_centroids={},
    )
    assert pred_one["state"] in {"known", "potential_unknown", "ambiguous"}

    pool_items = []
    for i, r in enumerate(rows):
        if r["modality"] != "audio":
            continue
        emb_v = np.load(audio_cache_path(cfg, r["content_hash"], root=tmp_path))["embedding"]
        pool_items.append(
            {
                "obs_id": r["obs_id"],
                "modality": "audio",
                "content_hash": r["content_hash"],
                "recording_id": f"rec_{r['species_label']}_{i % 3}",
                "true_label": r["species_label"],
                "is_animal": not r["is_noise"],
                "is_nilgiris_extension": False,
                "embedding": emb_v,
                "meta": {
                    "p_biological": 0.1 if r["is_noise"] else 0.95,
                    "bio_gate_passed": not r["is_noise"],
                    "is_noise": r["is_noise"],
                    "quality": 0.9,
                    "untrusted_empty": False,
                    "borderline_detector": False,
                },
            }
        )
    split3 = _run_recording_disjoint_3split_eval(
        promoted_proxy_species={"UNKNOWN-001": "frog"},
        all_target_items=pool_items,
        audio_head=aud_head,
        audio_scorer=sc_aud,
        audio_known_centroids={},
        cfg=cfg,
    )
    assert split3["n_splits"] == 3
    assert (
        _per_species_eval([{"true_label": "dog", "strict_label": "dog", "state": "known"}], ["dog"])["accuracy"] == 1.0
    )

    # Offline Adaption twist batch fallback test
    adapt_out = run_twist_adaption(df_man.head(5), cfg, root=tmp_path, live_if_key_present=False)
    assert adapt_out["local_manifest_completeness"] >= 0.0
