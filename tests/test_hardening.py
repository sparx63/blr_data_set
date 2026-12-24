"""Hardening regression tests: cache isolation, JSONL concurrency locking, metrics reconciliation, and calib gate rule."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.server as srv
from src.config_loader import load_config
from src.openset.decide import two_stage_decision
from src.review.store import (
    REVIEWS_STORE_REL,
    append_review_action,
    load_latest_review_statuses,
    load_review_actions,
)
from src.schemas import ObservationPrediction, ReviewRequest

client = TestClient(srv.app)


def test_metrics_reconciliation_fields_preserved() -> None:
    res = client.get("/api/metrics")
    assert res.status_code == 200
    body = res.json()
    for legacy_key in (
        "n_records",
        "known_accuracy",
        "known_macro_f1",
        "candidate_accuracy",
        "openset_auroc",
        "openset_auroc_by_method",
        "unknown_recall",
        "noise_f1",
        "state_counts",
        "thresholds",
        "artefact",
        "dataset",
    ):
        assert legacy_key in body

    assert isinstance(body.get("strict_end_to_end"), float)
    assert isinstance(body.get("candidate_including_ambiguous"), float)
    assert isinstance(body.get("ungated_closed_set"), float)
    assert body["strict_end_to_end"] <= body["candidate_including_ambiguous"] <= body["ungated_closed_set"]
    assert isinstance(body.get("accuracy_reconciliation"), dict)


def test_predictions_cache_is_not_mutated_and_clears_absent_reviews(tmp_path: Path, monkeypatch) -> None:
    preds_page = client.get("/api/predictions?limit=5")
    assert preds_page.status_code == 200
    items = preds_page.json()["items"]
    assert len(items) == 5
    first_obs_id = items[0]["obs_id"]

    # Base cache items must never retain review_status mutations.
    base_cache = srv._PREDICTIONS_CACHE
    assert base_cache is not None
    assert all(obj.review_status is None for obj in base_cache)

    # Point reviews lookup to an isolated tmp root first with a review, then clear it.
    monkeypatch.setattr(srv, "ROOT", tmp_path)
    (tmp_path / "outputs").mkdir(parents=True, exist_ok=True)
    obs = next(o for o in base_cache if o.obs_id == first_obs_id)
    append_review_action(
        obs=obs,
        req=ReviewRequest(action="confirm", reviewer="tester", reason="isolated check"),
        root=tmp_path,
    )

    loaded_with_review = srv._load_predictions()
    rec_with = next(r for r in loaded_with_review if r.obs_id == first_obs_id)
    assert rec_with.review_status is not None
    assert rec_with.review_status.status == "confirmed"
    # Base cache must STILL remain unmutated!
    assert all(obj.review_status is None for obj in srv._PREDICTIONS_CACHE)

    # Delete the review file and verify _load_predictions clears review_status on warm cache.
    (tmp_path / REVIEWS_STORE_REL).unlink()
    loaded_cleared = srv._load_predictions()
    rec_cleared = next(r for r in loaded_cleared if r.obs_id == first_obs_id)
    assert rec_cleared.review_status is None


def test_review_store_concurrent_append_thread_safety(tmp_path: Path) -> None:
    preds_page = client.get("/api/predictions?limit=1")
    obs = ObservationPrediction.model_validate(preds_page.json()["items"][0])

    n_writes = 24

    def _worker(idx: int) -> str:
        act, _ = append_review_action(
            obs=obs,
            req=ReviewRequest(
                action="mark_uncertain",
                reviewer=f"worker_{idx}",
                reason=f"concurrent write {idx}",
            ),
            root=tmp_path,
        )
        _ = load_latest_review_statuses(tmp_path)
        return act.review_id

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(_worker, range(n_writes)))

    assert len(set(ids)) == n_writes
    loaded = load_review_actions(tmp_path, obs_id=obs.obs_id)
    assert len(loaded) == n_writes


def test_concurrent_api_reads_with_cache_isolation() -> None:
    def _hit(i: int) -> tuple[int, str]:
        r = client.get("/api/predictions?limit=10")
        return r.status_code, r.json()["items"][0]["obs_id"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        out = list(pool.map(_hit, range(16)))
    assert all(code == 200 for code, _ in out)
    assert len({oid for _, oid in out}) == 1


def test_audio_quality_floor_calib_rule_keeps_vision_protected() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    # Sparse BirdNET-confirmed call (pb=0.70, q=0.05) recovers as known audio under audio_min_quality_floor=0.04
    d_aud = two_stage_decision(
        modality="audio",
        p_biological=0.70,
        bio_gate_passed=True,
        is_noise_flag=False,
        quality=0.05,
        top_species="cat",
        top_prob=0.95,
        novelty_fused=-0.25,
        threshold=1.20,
        cfg=cfg,
    )
    assert d_aud.state == "known"

    # Low-quality camera-trap frame (q=0.05 < min_quality_floor=0.15) stays ambiguous
    d_img = two_stage_decision(
        modality="image",
        p_biological=0.70,
        bio_gate_passed=True,
        is_noise_flag=False,
        quality=0.05,
        top_species="cat",
        top_prob=0.95,
        novelty_fused=-0.25,
        threshold=1.34,
        cfg=cfg,
    )
    assert d_img.state == "ambiguous"


def test_requirements_txt_has_no_local_workspace_paths() -> None:
    txt = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    for forbidden in ("C:/Users", "C:\\Users", ".gemini", "scratch/requirements.in"):
        assert forbidden not in txt
