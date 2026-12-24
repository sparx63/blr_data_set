"""Stage 4 tests: zero test-split leakage, open-set scoring, support-masked fusion, conflicts, bounded prior."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import load_config
from src.ecology.prior import MAX_ALLOWED_PRIOR_WEIGHT, fit_ecological_prior
from src.fusion.fuse import (
    fuse_observation_group,
    link_observations,
    support_masked_late_fusion,
)
from src.models.heads import train_and_calibrate_head
from src.openset.decide import two_stage_decision
from src.openset.evaluate import binary_openset_metrics
from src.openset.scores import (
    ALL_OPENSET_METHODS,
    calibrate_openset_thresholds,
    fit_openset_scorer,
)
from src.schemas import ObservationPrediction


def _make_synthetic_head_and_data(n_per_class: int = 8):
    cfg = load_config(ROOT / "configs" / "default.yaml")
    rng = np.random.default_rng(7)
    classes = ["bird", "cat", "dog"]
    X_tr, y_tr, id_tr = [], [], []
    X_cal, y_cal = [], []
    for idx, c in enumerate(classes):
        mu = np.zeros(32, dtype=np.float32)
        mu[idx * 6 : (idx + 1) * 6] = 2.5
        for j in range(n_per_class):
            X_tr.append(mu + rng.normal(0, 0.35, size=32).astype(np.float32))
            y_tr.append(c)
            id_tr.append(f"TR_{c}_{j}")
        for _ in range(4):
            X_cal.append(mu + rng.normal(0, 0.35, size=32).astype(np.float32))
            y_cal.append(c)
    X_tr_a = np.stack(X_tr)
    X_cal_a = np.stack(X_cal)
    head = train_and_calibrate_head("audio", X_tr_a, y_tr, X_cal_a, y_cal, X_cal_a, y_cal, cfg)
    return cfg, head, X_tr_a, y_tr, id_tr, X_cal_a


def test_thresholds_and_fit_never_read_test_splits() -> None:
    cfg, head, X_tr, y_tr, id_tr, X_cal = _make_synthetic_head_and_data(n_per_class=6)

    for forbidden in ("test_known", "test_unknown", "test_noise"):
        with pytest.raises(AssertionError, match="Split leakage blocked"):
            fit_openset_scorer(
                "audio",
                head,
                X_tr,
                y_tr,
                id_tr,
                ["train"] * (len(X_tr) - 1) + [forbidden],
                cfg,
            )

    scorer = fit_openset_scorer("audio", head, X_tr, y_tr, id_tr, ["train"] * len(X_tr), cfg)
    assert scorer.mahalanobis_mode == "ledoit_wolf"

    for forbidden in ("test_known", "test_unknown", "test_noise"):
        with pytest.raises(AssertionError, match="Split leakage blocked"):
            calibrate_openset_thresholds(
                scorer,
                X_cal,
                ["calib"] * (len(X_cal) - 1) + [forbidden],
                cfg,
            )

    # Diagonal fallback triggers cleanly when min_samples_per_class is not met.
    cfg_small, head_s, X_tr_s, y_tr_s, id_tr_s, _ = _make_synthetic_head_and_data(n_per_class=3)
    scorer_small = fit_openset_scorer("audio", head_s, X_tr_s, y_tr_s, id_tr_s, ["train"] * len(X_tr_s), cfg_small)
    assert scorer_small.mahalanobis_mode == "diagonal_fallback"


def test_openset_auroc_and_two_stage_decisions() -> None:
    cfg, head, X_tr, y_tr, id_tr, X_cal = _make_synthetic_head_and_data(n_per_class=8)
    scorer = fit_openset_scorer("audio", head, X_tr, y_tr, id_tr, ["train"] * len(X_tr), cfg)
    th = calibrate_openset_thresholds(
        scorer, X_cal, ["calib"] * len(X_cal), cfg, selected_methods=["knn", "mahalanobis"]
    )
    assert np.isfinite(th) and th > -2.0

    # Far-away unknown points in orthogonal dims
    unk = np.zeros((10, 32), dtype=np.float32)
    unk[:, 24:] = 3.0
    X_ev = np.concatenate([X_cal, unk], axis=0)
    y_ev = np.array([0] * len(X_cal) + [1] * len(unk))
    raw = scorer.score_batch(X_ev)
    assert set(raw.keys()) == set(ALL_OPENSET_METHODS)
    fused = scorer.rank_average(raw, methods=["knn", "mahalanobis"])
    metrics = binary_openset_metrics(y_ev, fused)
    assert metrics["auroc"] is not None and metrics["auroc"] > 0.90

    # Two-stage never forces unfamiliar vector into a known class
    out_unk = two_stage_decision(
        modality="audio",
        p_biological=0.90,
        bio_gate_passed=True,
        is_noise_flag=False,
        quality=0.85,
        top_species="bird",
        top_prob=0.60,
        novelty_fused=0.99,
        threshold=0.70,
        cfg=cfg,
    )
    assert out_unk.state == "potential_unknown"
    assert out_unk.species is None

    # Untrusted empty on vision -> ambiguous (not noise)
    out_empty = two_stage_decision(
        modality="image",
        p_biological=0.10,
        bio_gate_passed=False,
        is_noise_flag=False,
        quality=0.15,
        top_species=None,
        top_prob=0.0,
        novelty_fused=0.50,
        threshold=0.70,
        cfg=cfg,
        untrusted_empty=True,
    )
    assert out_empty.state == "ambiguous"


def test_fusion_support_masking_dropped_modality_conflict_and_linking() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")

    # 1. Support masking & evidence-aware non-conflict: bird + deer at same habitat are independent co-occurrences
    a_probs = {"bird": 0.90, "crow": 0.05, "dog": 0.05}
    v_probs = {"bird": 0.05, "deer": 0.90, "dog": 0.05}
    fused, conflict, _ = support_masked_late_fusion(a_probs, v_probs, 0.9, 0.8, cfg)
    assert conflict is False
    assert fused["deer"] > 0.30

    # Same-guild disagreement on explicit link (dog vs cat) DOES trigger contradictory conflict
    a_dog_p = {"dog": 0.90, "cat": 0.05, "bird": 0.05}
    v_cat_p = {"dog": 0.05, "cat": 0.90, "bird": 0.05}
    _, conflict_dog_cat, _ = support_masked_late_fusion(a_dog_p, v_cat_p, 0.9, 0.9, cfg)
    assert conflict_dog_cat is True

    # 2. Drop audio -> relies purely on vision without failing
    v_only = {
        "probs_dict": {"bird": 0.10, "deer": 0.85, "cat": 0.05},
        "top_species_name": "deer",
        "top_species_prob": 0.85,
        "quality": 0.85,
        "bio_gate_passed": True,
        "is_noise": False,
        "p_biological": 0.92,
        "novelty_fused": 0.25,
        "threshold": 0.80,
    }
    res_drop_aud = fuse_observation_group(
        audio_obs=None,
        vision_obs=v_only,
        eco_prior=None,
        site="Ooty_Shola",
        habitat="shola_forest",
        elevation_m=2240.0,
        timestamp="2026-06-15T06:00:00",
        cfg=cfg,
    )
    assert res_drop_aud["outcome"].state == "known"
    assert res_drop_aud["outcome"].species == "deer"
    assert res_drop_aud["modalities_used"] == ["image"]

    # 3. Conflict case -> state=ambiguous with EvidenceItem(kind='conflict_alert')
    a_dog = {
        "probs_dict": {"dog": 0.88, "cat": 0.06, "bird": 0.06},
        "top_species_name": "dog",
        "top_species_prob": 0.88,
        "quality": 0.85,
        "bio_gate_passed": True,
        "is_noise": False,
        "p_biological": 0.90,
        "novelty_fused": 0.20,
        "threshold": 0.80,
    }
    v_cat = {
        "probs_dict": {"dog": 0.05, "cat": 0.89, "bird": 0.06},
        "top_species_name": "cat",
        "top_species_prob": 0.89,
        "quality": 0.86,
        "bio_gate_passed": True,
        "is_noise": False,
        "p_biological": 0.95,
        "novelty_fused": 0.22,
        "threshold": 0.80,
    }
    res_conf = fuse_observation_group(
        audio_obs=a_dog,
        vision_obs=v_cat,
        eco_prior=None,
        site="Mudumalai",
        habitat="moist_deciduous",
        elevation_m=920.0,
        timestamp="2026-06-25T10:49:00",
        cfg=cfg,
    )
    assert res_conf["conflict"] is True
    assert res_conf["outcome"].state == "ambiguous"
    assert any(ev.kind == "conflict_alert" for ev in res_conf["extra_evidence"])

    # 4. Strict linking: rows at different sites or outside time window stay unlinked
    df_link = pd.DataFrame(
        [
            {"obs_id": "A1", "modality": "audio", "link_id": "", "site": "Sigur", "timestamp": "2026-06-01T06:00:00"},
            {"obs_id": "V1", "modality": "image", "link_id": "", "site": "Coonoor", "timestamp": "2026-06-01T06:00:10"},
            {
                "obs_id": "A2",
                "modality": "audio",
                "link_id": "L1",
                "site": "Pykara",
                "timestamp": "2026-06-01T07:00:00",
            },
            {
                "obs_id": "V2",
                "modality": "image",
                "link_id": "L1",
                "site": "Pykara",
                "timestamp": "2026-06-01T07:00:00",
            },
        ]
    )
    groups = link_observations(df_link, cfg)
    assert len(groups) == 3  # L1 merged, A1 and V1 unlinked


def test_ecology_prior_boundedness_and_thermal_guardrail() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    manifest = pd.read_parquet(ROOT / "data" / "clean" / "observations_manifest.parquet")
    prior = fit_ecological_prior(manifest, ["bird", "cat", "dog", "deer"], cfg, project_root=ROOT)

    post = {"bird": 0.90, "cat": 0.05, "dog": 0.03, "deer": 0.02}
    # Passing an oversized weight must be clamped to MAX_ALLOWED_PRIOR_WEIGHT (0.25)
    adj, _ = prior.adjust_posteriors(post, site="Ooty_Shola", habitat="shola_forest", weight=0.95)
    assert prior.max_weight <= MAX_ALLOWED_PRIOR_WEIGHT
    assert adj["bird"] >= (1.0 - MAX_ALLOWED_PRIOR_WEIGHT) * post["bird"] - 1e-4
    assert all(v > 0.0 for v in adj.values())

    ctx, flag, msg = prior.score_context(
        species="bird",
        confidence=0.90,
        site="Ooty_Shola",
        habitat="shola_forest",
        timestamp="2026-06-15T06:00:00",
    )
    assert ctx.can_detect_animals is False
    assert "cannot detect individual animals" in ctx.note.lower()
    assert flag in {"ecologically_plausible", "habitat_or_elevation_anomaly"}
    assert len(msg) > 10


def test_stage4_outputs_exist_and_conform_to_contract() -> None:
    preds_path = ROOT / "outputs" / "predictions.json"
    eval_path = ROOT / "outputs" / "openset_eval.json"
    assert preds_path.exists() and eval_path.exists()

    preds = json.loads(preds_path.read_text(encoding="utf-8"))
    assert len(preds) > 500
    for sample in preds[:25]:
        ObservationPrediction.model_validate(sample)

    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    assert ev["state_counts"]["potential_unknown"] > 0
    assert len(ev["withheld_experiment"]["runs"]) >= 3
    for mod in ("audio", "vision"):
        assert ev["openset"][mod]["fused"]["auroc"] is not None
