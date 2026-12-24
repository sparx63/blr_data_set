"""Twist Stage R2 tests: incremental promotion, forgetting tolerance, append-only history, report & API."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.server import app
from src.config_loader import load_config
from src.incremental.registry import build_or_update_registry
from src.report.build import build_investigation_report


def test_registry_promotion_respects_thresholds_and_keeps_candidates() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    clusters = json.loads((ROOT / "outputs" / "clusters.json").read_text(encoding="utf-8"))
    preds = {p["obs_id"]: p for p in json.loads((ROOT / "outputs" / "predictions.json").read_text(encoding="utf-8"))}

    # Synthetic embeddings per sample to verify pure threshold logic without touching disk caches
    import numpy as np

    rng = np.random.default_rng(7)
    embs = {}
    for cid_idx, cl in enumerate(clusters["clusters"]):
        mod = cl["modality_space"]
        base = np.eye(1, 16, cid_idx % 16, dtype=np.float32)[0]
        for oid in cl["sample_obs_ids"]:
            embs[(oid, mod)] = base + rng.normal(0, 0.02, size=16).astype(np.float32)

    reg = build_or_update_registry(
        clusters_json=clusters,
        predictions_by_id=preds,
        emb_by_obs_and_mod=embs,
        cfg=cfg,
    )
    statuses = {e["cluster_id"]: e["status"] for e in reg["entries"]}
    # Low-coherence aud_2 (<0.74) & small vision clusters (<8) must stay candidates
    assert statuses["aud_1"] == "promoted"
    assert statuses["aud_0"] == "promoted"
    assert statuses["aud_2"] == "candidate"
    assert statuses["img_0"] == "candidate"
    assert statuses["img_1"] == "candidate"
    assert all(e["is_confirmed_species"] is False for e in reg["entries"])


def test_forgetting_within_tolerance_and_append_only_history(tmp_path: Path) -> None:
    ba_path = ROOT / "outputs" / "before_after.json"
    hist_path = ROOT / "outputs" / "reassessment_history.jsonl"
    assert ba_path.exists(), "Run `python -m src.incremental.engine --config configs/default.yaml` first"
    ba = json.loads(ba_path.read_text(encoding="utf-8"))

    old_sec = ba["old_test_known"]
    tol = float(old_sec["max_forgetting_tolerance"])
    assert old_sec["forgetting_accuracy_drop"] <= tol
    assert old_sec["forgetting_macro_f1_drop"] <= tol
    assert old_sec["forgetting_within_tolerance"] is True
    assert ba["new_class_intrusion"]["old_known_intruded_into_unknown_count"] == 0
    assert ba["held_out_recording_eval"]["n_splits"] == 3
    assert all(r["zero_recording_leakage_verified"] for r in ba["held_out_recording_eval"]["runs"])
    assert ba["runtime"]["incremental_prototype_fit_measured_s"] < ba["runtime"]["full_heads_retrain_measured_s"]
    assert ba["runtime"]["is_backbone_time_estimate"] is True

    # Append-only history invariant: each JSONL row preserves before_state/after_state/reason/evidence_changed
    lines = [ln for ln in hist_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= ba["reassessment"]["total_history_events_appended"]
    for ln in lines[:20]:
        ev = json.loads(ln)
        assert {"run_id", "timestamp", "obs_id", "before_state", "after_state", "reason", "evidence_changed"} <= set(
            ev.keys()
        )


def test_report_grounded_in_data_and_api_endpoints(tmp_path: Path) -> None:
    ba = json.loads((ROOT / "outputs" / "before_after.json").read_text(encoding="utf-8"))
    reg = json.loads((ROOT / "outputs" / "unknown_registry.json").read_text(encoding="utf-8"))
    rep = build_investigation_report(config_path=ROOT / "configs" / "default.yaml", project_root=ROOT)

    md_txt = rep["markdown"]
    html_txt = Path(rep["html_path"]).read_text(encoding="utf-8")

    # Every report contains potential-discovery framing, provenance/simulated tags, and real data IDs
    assert "not a confirmed species" in md_txt.lower()
    assert "not confirmed species" in html_txt.lower()
    assert "xeno-canto" in md_txt.lower()
    assert "simulated" in md_txt.lower() and "simulated" in html_txt.lower()
    for e in reg["entries"]:
        assert e["unknown_id"] in md_txt
        assert e["unknown_id"] in html_txt
    assert str(ba["old_test_known"]["before"]["accuracy"]) in md_txt

    client = TestClient(app)
    r_ba = client.get("/api/before-after")
    assert r_ba.status_code == 200 and r_ba.json()["run_id"] == ba["run_id"]

    r_rep = client.get("/api/report")
    assert r_rep.status_code == 200 and r_rep.json()["available"] is True
    assert client.get("/api/report?format=html").status_code == 200
    assert client.get("/api/registry").json()["promoted_count"] == reg["promoted_count"]
