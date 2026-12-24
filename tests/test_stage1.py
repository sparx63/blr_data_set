"""Stage 1 tests: config loader, v2 Pydantic contract schemas, prefetch CLI, and FastAPI mock server."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.mock_fixtures import build_mock_predictions
from app.mock_server import app
from src.config_loader import load_config
from src.schemas import HabitatContext, ObservationInput, ObservationPrediction

client = TestClient(app)


def test_config_loader_defaults_and_overrides() -> None:
    cfg = load_config()
    assert cfg.project.version == "2.0.0"
    assert cfg.audio.primary.backend == "clap"
    assert cfg.audio.secondary.enabled is False
    assert cfg.vision.detector.backend == "megadetector"
    assert cfg.vision.encoder.backend == "bioclip_2"
    assert cfg.vision.encoder.crop_mode == "whole_frame"
    assert cfg.integrations.adaption.enabled is False
    assert cfg.integrations.elevenlabs.enabled is False
    assert set(cfg.openset.methods) == {"msp", "energy", "knn", "mahalanobis"}

    overridden = load_config(
        overrides={
            "audio": {"primary": {"backend": "birdnet_3_0"}, "secondary": {"enabled": True}},
            "server": {"port": 9000},
        }
    )
    assert overridden.audio.primary.backend == "birdnet_3_0"
    assert overridden.audio.secondary.enabled is True
    assert overridden.server.port == 9000


def test_pydantic_contract_models_and_negative_cases() -> None:
    preds = build_mock_predictions()
    states = {p.state for p in preds}
    assert states == {"known", "potential_unknown", "noise", "ambiguous"}

    obs_in = ObservationInput(
        obs_id="OBS_TEST_01",
        timestamp="2026-12-19T10:00:00",
        site="Ooty_Shola",
        device="REC_01",
        lat=11.41,
        lon=76.69,
        video_file="data/raw/sample.mp4",
        link_id="GRP_01",
        modality="video",
    )
    assert obs_in.video_file.endswith(".mp4")

    # Uppercase legacy states must be rejected under v2 contract.
    bad = preds[0].model_dump()
    bad["state"] = "KNOWN"
    with pytest.raises(ValidationError):
        ObservationPrediction.model_validate(bad)

    # Habitat thermal guardrail cannot claim animal detection.
    with pytest.raises(ValidationError):
        HabitatContext(
            habitat="shola_forest",
            elevation_m=2200,
            lst_c=15.0,
            ndvi=0.7,
            plausibility=0.9,
            eco_anomaly=0.0,
            source="test",
            can_detect_animals=True,  # type: ignore[arg-type]
            note="invalid",
        )


def test_prefetch_dry_run() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "prefetch_models.py"), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "birdnet 3.0" in proc.stdout
    assert "Total reported size" in proc.stdout


def test_mock_server_all_endpoints_and_cors() -> None:
    health = client.get("/api/health", headers={"Origin": "http://localhost:3000"})
    assert health.status_code == 200
    assert health.headers.get("access-control-allow-origin") in {"*", "http://localhost:3000"}
    assert health.json()["mock_mode"] is True

    page = client.get("/api/predictions")
    assert page.status_code == 200
    body = page.json()
    assert body["total"] == 9
    assert set(body["counts_by_state"].keys()) == {"known", "potential_unknown", "noise", "ambiguous"}

    for state in ("known", "potential_unknown", "noise", "ambiguous"):
        res = client.get(f"/api/predictions?state={state}")
        assert res.status_code == 200
        assert len(res.json()["items"]) >= 1
        assert all(it["state"] == state for it in res.json()["items"])

    detail = client.get("/api/predictions/MOCK_UNK_FROG_01")
    assert detail.status_code == 200
    assert detail.json()["cluster_id"] == "aud_0"
    assert detail.json()["missing_modality_flags"]["image_missing"] is True
    assert client.get("/api/predictions/DOES_NOT_EXIST").status_code == 404

    assert client.get("/api/metrics").status_code == 200
    assert "energy" in client.get("/api/metrics").json()["openset_auroc_by_method"]

    umap_all = client.get("/api/umap")
    assert umap_all.status_code == 200
    assert len(umap_all.json()) == 5
    umap_audio = client.get("/api/umap?modality_space=audio")
    assert all(p["modality_space"] == "audio" for p in umap_audio.json())

    clusters = client.get("/api/clusters")
    assert clusters.status_code == 200
    assert len(clusters.json()["clusters"]) == 2

    assert client.get("/api/audit").status_code == 200
    sites = client.get("/api/habitat/sites")
    assert sites.status_code == 200
    assert sites.json()["can_detect_animals"] is False

    whatif = client.get("/api/whatif/MOCK_AMB_CONFLICT_01?drop=audio")
    assert whatif.status_code == 200
    assert whatif.json()["state"] == "known"
    assert whatif.json()["species"] == "cat"

    speak = client.post("/api/speak", json={"obs_id": "MOCK_KNOWN_PAIR_01"})
    assert speak.status_code == 200
    assert speak.json()["mode"] == "browser"

    rev = client.post(
        "/api/observations/MOCK_UNK_FROG_02/review",
        json={"status": "novel_candidate", "notes": "Confirmed distinct call"},
    )
    assert rev.status_code == 200
    assert rev.json()["review_status"]["status"] == "novel_candidate"

    run_res = client.post("/api/pipeline/run", json={"config_path": "configs/default.yaml"})
    assert run_res.status_code == 202
    job_id = run_res.json()["job_id"]
    status_res = client.get(f"/api/pipeline/status?job_id={job_id}")
    assert status_res.status_code == 200
    assert status_res.json()["status"] == "succeeded"

    # Media endpoints: spectrogram PNG, crop JPG, raw WAV audio, raw JPG image
    assert client.get("/media/spectrogram/MOCK_UNK_FROG_01.png").status_code == 200
    assert client.get("/media/crop/MOCK_KNOWN_PAIR_01.jpg").status_code == 200
    assert client.get("/media/audio/data/raw/working/audio/1-100038-A-14.wav").status_code == 200
    assert (
        client.get("/media/image/data/raw/working/images/5858bf5b-23d2-11e8-a6a3-ec086b02610b.jpg").status_code == 200
    )
