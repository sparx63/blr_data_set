"""Stage 6 tests: real v2 FastAPI server, curated <=40MB media bundle, graceful unbundled media, and clean export."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.server import app
from scripts.export_clean_repo import export_clean_repo


def test_real_api_all_contract_endpoints_and_cors() -> None:
    client = TestClient(app)

    # CORS header check
    r_health = client.get("/api/health", headers={"Origin": "http://localhost:3000"})
    assert r_health.status_code == 200
    assert r_health.headers.get("access-control-allow-origin") in {"*", "http://localhost:3000"}
    h_js = r_health.json()
    assert h_js["status"] == "ok"
    assert h_js["mock_mode"] is False
    assert h_js["record_count"] > 0
    assert h_js.get("git_commit") and h_js.get("data_run_id")
    assert h_js.get("ghost_run_id")
    assert not str(h_js.get("last_run_at", "")).startswith("2026-12-19")

    # Run status aliases
    for ep in ("/api/run/status", "/api/pipeline/status"):
        r = client.get(ep)
        assert r.status_code == 200
        assert "status" in r.json() and "stage" in r.json()

    # Predictions, Metrics, Unknown Proof, Clusters, UMAP, Audit, Habitat
    preds = client.get("/api/predictions?limit=5").json()
    assert preds["total"] == h_js["record_count"]
    assert sum(preds["counts_by_state"].values()) == preds["total"]
    assert preds["items"][0].get("site_is_proxy") is True
    assert preds["items"][0].get("site_label_note")
    obs_id = preds["items"][0]["obs_id"]

    assert client.get(f"/api/predictions/{obs_id}").status_code == 200
    metrics = client.get("/api/metrics").json()
    assert metrics["n_records"] == preds["total"]
    assert metrics["known_accuracy"] is not None

    proof = client.get("/api/unknown-proof").json()
    assert "runs" in proof and len(proof["runs"]) >= 8

    adapt = client.get("/api/adaption").json()
    assert "quality" in adapt and "usage_log" in adapt and "usage_log_count" in adapt

    clusters = client.get("/api/clusters").json()
    assert len(clusters["clusters"]) > 0

    ua = client.get("/api/umap?modality_space=audio").json()
    ui = client.get("/api/umap?modality_space=image").json()
    assert all(p["modality_space"] == "audio" for p in ua)
    assert all(p["modality_space"] == "image" for p in ui)

    assert client.get("/api/audit").status_code == 200
    hab = client.get("/api/habitat/sites").json()
    assert hab["can_detect_animals"] is False and len(hab["sites"]) > 0

    # What-if & Speak
    both = client.get("/api/predictions?modality=both&limit=1").json()["items"]
    pair_id = both[0]["obs_id"] if both else obs_id
    assert client.get(f"/api/whatif/{pair_id}?drop=audio").status_code == 200
    sp = client.post("/api/speak", json={"obs_id": obs_id})
    assert sp.status_code == 200
    assert sp.json()["mode"] in {"browser", "elevenlabs"}

    # POST /api/analyze graceful precomputed unavailability check
    an = client.post(
        "/api/analyze",
        files={"file": ("clip.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
    )
    assert an.status_code == 200
    assert an.json()["available"] is False
    assert "not available" in an.json()["status"].lower()


def test_curated_media_bundle_under_40mb_and_graceful_unbundled() -> None:
    media_dir = ROOT / "media"
    attr_csv = media_dir / "ATTRIBUTION.csv"
    assert attr_csv.exists(), "Run `python -m scripts.build_media_bundle` first"

    df = pd.read_csv(attr_csv)
    assert len(df) > 0
    assert df["source"].notna().all() and df["licence"].notna().all()
    assert set(df["state"]) == {"known", "potential_unknown", "noise", "ambiguous"}

    total_bytes = sum(p.stat().st_size for p in media_dir.rglob("*") if p.is_file())
    assert total_bytes <= 40 * 1024 * 1024, f"Media bundle exceeded 40 MB: {total_bytes}"

    client = TestClient(app)
    attr_api = client.get("/api/media/attribution").json()
    assert attr_api["count"] == len(df)

    # Bundled media serves 200 binary
    sample = df.iloc[0]
    kind = str(sample["media_kind"])
    fname = str(sample["bundle_path"]).split("/", 1)[-1]
    r_ok = client.get(f"/api/media/{kind}/{fname}")
    assert r_ok.status_code == 200 and len(r_ok.content) > 50

    # Unbundled observation returns graceful 'media not included' flag without error
    r_miss = client.get("/api/media/audio/NON_EXISTENT_UNBUNDLED_OBS_999.ogg")
    assert r_miss.status_code == 200
    assert r_miss.json()["media_included"] is False
    assert "not included" in r_miss.json()["status"].lower()

    # Traversal attempt stays blocked
    r_trav = client.get("/api/media/audio/../../.env")
    assert r_trav.status_code in {403, 404}


def test_run_all_cli_help_and_dockerfile() -> None:
    r = subprocess.run(
        [sys.executable, "-m", "src.pipeline.run_all", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--config" in r.stdout and "--root" in r.stdout
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "7860" in dockerfile and "uvicorn app.server:app" in dockerfile


def test_clean_repo_export_has_zero_heavy_or_secret_files(tmp_path: Path) -> None:
    target = tmp_path / "clean_export"
    res = export_clean_repo(source_root=ROOT, target_dir=target, push=False)
    assert res["oversized_over_50mb"] == []
    assert res["max_file_mb"] < 50.0
    assert not (target / ".env").exists()
    assert not (target / "data" / "raw").exists()
    assert not (target / "data" / "eval_pack").exists()
    assert not (target / "cache").exists()
    assert (target / "media" / "ATTRIBUTION.csv").exists()
    assert (target / "Dockerfile").exists()
