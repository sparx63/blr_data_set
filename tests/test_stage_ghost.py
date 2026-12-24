"""Tests for Bonus Mission: The Ghost Population (leakage, cleaning, MILP, offline & rules)."""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.server import app
from src.config_loader import load_config
from src.ghost.clean import clean_ghost_data
from src.ghost.detection import fit_cal_detection_models, prepare_detection_frame
from src.ghost.optimizer import solve_verification_milp
from src.ghost.run import run_ghost_pipeline
from src.ghost.split import BlindLeakageError, assert_cal_only, load_frozen_params
from src.ghost.trends import classify_trend_rule

ROOT = Path(__file__).resolve().parents[1]


def test_leakage_guard_blocks_blind_sites_from_cal_fit() -> None:
    if not (ROOT / "data" / "ghost_raw").exists():
        pytest.skip("Raw data/ghost_raw omitted from clean deploy export")
    cfg = load_config(ROOT / "configs/default.yaml")
    cleaned = clean_ghost_data(cfg, project_root=ROOT)
    blind_id = cleaned.blind_sites[0]

    with pytest.raises(BlindLeakageError):
        assert_cal_only([cleaned.cal_sites[0], blind_id], cleaned.cal_sites, context="unit_test")

    det_joined = prepare_detection_frame(cleaned.surveys, cleaned.detector_outputs, cleaned.species)
    poisoned_ref = pd.concat(
        [
            cleaned.reference_occupancy,
            pd.DataFrame([{"site_id": blind_id, "species_id": "SP01", "wave": "W0", "occupied": 1}]),
        ],
        ignore_index=True,
    )
    with pytest.raises(BlindLeakageError):
        fit_cal_detection_models(det_joined, poisoned_ref, cleaned.cal_sites, cfg)


def test_cleaning_idempotent_and_effort_missing_rules() -> None:
    if not (ROOT / "data" / "ghost_raw").exists():
        pytest.skip("Raw data/ghost_raw omitted from clean deploy export")
    cfg = load_config(ROOT / "configs/default.yaml")
    c1 = clean_ghost_data(cfg, project_root=ROOT)
    c2 = clean_ghost_data(cfg, project_root=ROOT)

    assert c1.cleaning_log == c2.cleaning_log
    assert c1.cleaning_log["join_checks"]["joins_zero_loss_verified"] is True
    assert c1.cleaning_log["deduplication"]["habitat_exact_dropped"] == 12
    assert c1.cleaning_log["parsing_and_missing"]["model_score"]["percent_strings_converted"] > 0
    assert c1.cleaning_log["parsing_and_missing"]["model_score"]["out_of_range_set_missing"] > 0
    assert c1.cleaning_log["parsing_and_missing"]["event_count"]["negative_set_missing"] > 0

    # Blanks remain NaN post-dedupe (never silently turned into 0)
    post_dedupe_na = int(c1.detector_outputs["reported_detection"].isna().sum())
    assert 0 < post_dedupe_na <= c1.cleaning_log["parsing_and_missing"]["reported_detection"]["blanks_or_na_to_missing"]
    # Every active_minutes <= 0 survey has usable_survey == False
    unrun = c1.surveys[c1.surveys["active_minutes"] <= 0]
    assert bool((~unrun["usable_survey"]).all())
    assert c1.cleaning_log["effort_and_suspect"]["suspect_detections_on_unrun_surveys"] >= 1


def test_trend_classification_rules_all_classes() -> None:
    cfg = load_config(ROOT / "configs/default.yaml")

    assert classify_trend_rule(
        naive_delta=-0.20,
        delta_psi=-0.50,
        delta_psi_low=-0.70,
        delta_psi_high=-0.30,
        n_usable_early=5,
        n_usable_late=5,
        cfg=cfg,
    ) == ("GENUINE_LOSS", [])

    cls_masked, flags_masked = classify_trend_rule(
        naive_delta=0.12,
        delta_psi=-0.45,
        delta_psi_low=-0.65,
        delta_psi_high=-0.20,
        n_usable_early=5,
        n_usable_late=5,
        cfg=cfg,
    )
    assert cls_masked == "GENUINE_LOSS" and "masked_by_false_positives" in flags_masked

    assert (
        classify_trend_rule(
            naive_delta=-0.18,
            delta_psi=-0.02,
            delta_psi_low=-0.15,
            delta_psi_high=0.10,
            n_usable_early=5,
            n_usable_late=5,
            cfg=cfg,
        )[0]
        == "GHOST_DECLINE"
    )

    assert (
        classify_trend_rule(
            naive_delta=0.14,
            delta_psi=0.01,
            delta_psi_low=-0.10,
            delta_psi_high=0.12,
            n_usable_early=5,
            n_usable_late=5,
            cfg=cfg,
        )[0]
        == "FALSE_INCREASE"
    )

    assert (
        classify_trend_rule(
            naive_delta=0.01,
            delta_psi=0.00,
            delta_psi_low=-0.08,
            delta_psi_high=0.09,
            n_usable_early=5,
            n_usable_late=5,
            cfg=cfg,
        )[0]
        == "STABLE"
    )

    assert (
        classify_trend_rule(
            naive_delta=0.25,
            delta_psi=0.45,
            delta_psi_low=0.20,
            delta_psi_high=0.70,
            n_usable_early=5,
            n_usable_late=5,
            cfg=cfg,
        )[0]
        == "GENUINE_GAIN"
    )

    assert (
        classify_trend_rule(
            naive_delta=-0.50,
            delta_psi=-0.60,
            delta_psi_low=-0.80,
            delta_psi_high=-0.40,
            n_usable_early=2,
            n_usable_late=5,
            cfg=cfg,
        )[0]
        == "insufficient_data"
    )


def test_milp_constraints_and_determinism() -> None:
    load_config(ROOT / "configs/default.yaml")
    synthetic_sites = pd.DataFrame(
        [
            {"site_id": "S1", "region": "NORTH", "audit_cost": 4, "expected_value": 9.0},
            {"site_id": "S2", "region": "NORTH", "audit_cost": 3, "expected_value": 6.5},
            {"site_id": "S3", "region": "NORTH", "audit_cost": 5, "expected_value": 7.0},
            {"site_id": "S4", "region": "SOUTH", "audit_cost": 3, "expected_value": 8.0},
            {"site_id": "S5", "region": "SOUTH", "audit_cost": 2, "expected_value": 5.5},
            {"site_id": "S6", "region": "CENTRAL", "audit_cost": 4, "expected_value": 7.5},
            {"site_id": "S7", "region": "CENTRAL", "audit_cost": 3, "expected_value": 6.0},
            {"site_id": "S8", "region": "CENTRAL", "audit_cost": 1, "expected_value": 3.0},
        ]
    )
    res1 = solve_verification_milp(synthetic_sites, budget=22, min_per_region=2)
    res2 = solve_verification_milp(synthetic_sites, budget=22, min_per_region=2)
    assert res1["selected_site_ids"] == res2["selected_site_ids"]
    assert res1["constraints_check"]["budget_ok"] is True
    assert res1["constraints_check"]["all_regions_ok"] is True
    assert res1["total_cost"] <= 22
    assert all(cnt >= 2 for cnt in res1["region_counts"].values())


def test_full_pipeline_runs_100pct_offline_and_api_serves(monkeypatch: pytest.MonkeyPatch) -> None:
    if (ROOT / "data" / "ghost_raw").exists():
        # Block every network socket attempt; pipeline must still succeed completely offline
        def _no_network(*_args, **_kwargs):
            raise RuntimeError("Offline enforcement: network calls are forbidden in Ghost pipeline")

        monkeypatch.setattr(socket, "socket", _no_network)
        summary = run_ghost_pipeline(config_path="configs/default.yaml", project_root=ROOT)

        assert summary["offline_only"] is True
        assert summary["cleaning_highlights"]["joins_zero_loss_verified"] is True
        assert summary["cal_validation"]["bayesian_oof_cv"]["auroc"] > 0.90
        assert summary["blind_results"]["selected_total_cost"] <= 30
        assert all(v >= 2 for v in summary["blind_results"]["selected_region_counts"].values())

        # SHA-256 tamper detection test on frozen_params.json
        fp = ROOT / "outputs" / "ghost" / "frozen_params.json"
        verified = load_frozen_params(fp, verify_hash=True)
        assert verified["sha256_hash"] == summary["frozen_params_sha256"]
        assert len(json.loads(fp.read_text(encoding="utf-8"))["cal_sites"]) == 60
        monkeypatch.undo()

    # Check FastAPI precomputed endpoints work cleanly offline
    client = TestClient(app)
    for ep in (
        "/api/ghost/summary",
        "/api/ghost/audit",
        "/api/ghost/cal-validation",
        "/api/ghost/detection-model",
        "/api/ghost/sites?split=BLIND&limit=10",
        "/api/ghost/trends?split=BLIND&limit=10",
        "/api/ghost/optimizer",
    ):
        r = client.get(ep)
        assert r.status_code == 200, f"{ep} failed: {r.status_code}"
