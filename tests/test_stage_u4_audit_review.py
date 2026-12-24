"""Stage U4 tests: Immutable AI prediction audit trail & separate append-only human review store."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from app.server import app
from src.config_loader import load_config
from src.review.store import (
    AUDIT_TRAIL_REL,
    REVIEWS_STORE_REL,
    append_audit_trail,
    append_review_action,
    load_review_actions,
)
from src.schemas import EventIntervalAnnotation, ObservationPrediction, ReviewRequest

ROOT = Path(__file__).resolve().parents[1]


def test_audit_trail_contains_all_required_fields_and_is_append_only(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs/default.yaml")
    preds_src = ROOT / "outputs" / "predictions.json"
    sample_preds = json.loads(preds_src.read_text(encoding="utf-8"))[:3]

    (tmp_path / "outputs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "outputs" / "predictions.json").write_text(json.dumps(sample_preds), encoding="utf-8")
    shutil.copy2(ROOT / "outputs" / "openset_eval.json", tmp_path / "outputs" / "openset_eval.json")

    res1 = append_audit_trail(cfg, root=tmp_path, run_id="run_test_1")
    assert res1["appended"] == 3
    # Same predictions do not duplicate identical run snapshots
    res2 = append_audit_trail(cfg, root=tmp_path, run_id="run_test_1")
    assert res2["appended"] == 0

    lines = (tmp_path / AUDIT_TRAIL_REL).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    row = json.loads(lines[0])
    for key in (
        "file_hashes",
        "sources",
        "models_and_versions",
        "preprocessing_params",
        "scores_and_thresholds",
        "gate_result",
        "openset_scores",
        "modalities",
        "final_decision",
        "cluster_membership",
        "registry_id",
        "priority_breakdown",
    ):
        assert key in row, f"Missing required audit key: {key}"


def test_separate_human_review_actions_never_overwrite_ai_output(tmp_path: Path) -> None:
    sample_preds = json.loads((ROOT / "outputs" / "predictions.json").read_text(encoding="utf-8"))
    obs = ObservationPrediction.model_validate(sample_preds[0])
    orig_state = obs.state
    orig_species = obs.species

    (tmp_path / "outputs").mkdir(parents=True, exist_ok=True)
    actions = [
        ReviewRequest(action="confirm", reviewer="alice", reason="Clear match"),
        ReviewRequest(action="reject", reviewer="bob", reason="Rain artifact"),
        ReviewRequest(
            action="correct_species", reviewer="carol", corrected_species="white_cheeked_barbet", reason="Verified call"
        ),
        ReviewRequest(action="mark_uncertain", reviewer="dave", reason="Faint syllable"),
        ReviewRequest(
            action="annotate_event_interval",
            reviewer="eve",
            reason="Two-bird overlap",
            event_interval=EventIntervalAnnotation(start_s=1.5, end_s=4.5, label="barbet"),
        ),
        ReviewRequest(
            action="review_cluster",
            reviewer="frank",
            reason="Distinct acoustic pattern",
            cluster_id="aud_0",
            cluster_verdict="confirm_candidate",
        ),
    ]
    for req in actions:
        append_review_action(obs=obs, req=req, root=tmp_path)

    loaded = load_review_actions(tmp_path, obs_id=obs.obs_id)
    assert len(loaded) == 6
    assert [x.action for x in loaded] == [
        "confirm",
        "reject",
        "correct_species",
        "mark_uncertain",
        "annotate_event_interval",
        "review_cluster",
    ]
    assert loaded[0].ai_state_snapshot == orig_state
    assert loaded[0].ai_species_snapshot == orig_species
    assert obs.state == orig_state


def test_review_queue_history_post_and_export_endpoints() -> None:
    store_p = ROOT / REVIEWS_STORE_REL
    had_store = store_p.exists()
    prior_bytes = store_p.read_bytes() if had_store else None
    client = TestClient(app)

    try:
        preds_before = (ROOT / "outputs" / "predictions.json").read_text(encoding="utf-8")

        q_resp = client.get("/api/review/queue?limit=5")
        assert q_resp.status_code == 200
        q_js = q_resp.json()
        assert q_js["total_candidates"] >= 1
        assert "ephemeral" in q_js["ephemeral_storage_note"].lower()
        target_id = q_js["items"][0]["obs_id"]

        post_resp = client.post(
            f"/api/observations/{target_id}/review",
            json={
                "action": "review_cluster",
                "reviewer": "pytest_verifier",
                "reason": "Testing immutable separation",
                "cluster_verdict": "confirm_candidate",
            },
        )
        assert post_resp.status_code == 200
        assert post_resp.json()["action_record"]["action"] == "review_cluster"

        hist_resp = client.get(f"/api/observations/{target_id}/history")
        assert hist_resp.status_code == 200
        hist = hist_resp.json()
        assert hist["ai_output_mutated"] is False
        assert len(hist["audit_trail"]) >= 1
        assert any(r["reviewer"] == "pytest_verifier" for r in hist["human_reviews"])

        exp_json = client.get("/api/reviews/export?format=json")
        assert exp_json.status_code == 200
        assert exp_json.json()["count"] >= 1

        exp_csv = client.get("/api/reviews/export?format=csv")
        assert exp_csv.status_code == 200
        assert "review_id,obs_id,action" in exp_csv.text

        # Ensure predictions.json on disk was NEVER modified
        preds_after = (ROOT / "outputs" / "predictions.json").read_text(encoding="utf-8")
        assert preds_after == preds_before
    finally:
        if had_store and prior_bytes is not None:
            store_p.write_bytes(prior_bytes)
        elif store_p.exists():
            store_p.unlink()
