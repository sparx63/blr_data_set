"""Stage 5 + Part 0 tests: test-safe bakeoff selection, deterministic clustering, artefacts, priority, explanations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_bakeoff import _inner_train_calib_openset_auroc, _low_n_tag
from src.config_loader import load_config
from src.discovery.cluster import cluster_modality_space, compute_cluster_artefacts
from src.explain.explain import (
    build_deterministic_evidence,
    build_plain_language_summary,
    export_for_adaption_audit,
)
from src.priority.score import compute_priority_with_breakdown
from src.schemas import ClustersResponse, ObservationPrediction


def test_part0_bakeoff_test_safe_and_low_n_warning() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    assert _low_n_tag(23) == "low-n, indicative (n=23 < 30)"
    assert _low_n_tag(35) is None

    rng = np.random.default_rng(1)
    X = rng.normal(size=(12, 16)).astype(np.float32)
    y = ["bird", "cat", "dog"] * 4
    ids = [f"O{i}" for i in range(12)]
    with pytest.raises(AssertionError, match="Split leakage blocked"):
        _inner_train_calib_openset_auroc(
            "audio",
            X,
            y,
            ids,
            X,
            y,
            X,
            y,
            ["train"] * 12,
            ["test_known"] * 12,
            ["val_known"] * 12,
            cfg,
        )


def test_clustering_deterministic_with_seed_and_separate_spaces() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml", overrides={"project": {"seed": 42}})
    rng = np.random.default_rng(42)

    c1 = np.eye(1, 32, 0, dtype=np.float32)[0]
    c2 = np.eye(1, 32, 12, dtype=np.float32)[0]
    rows, vecs = [], []
    for k in range(16):
        base = c1 if k < 8 else c2
        vecs.append(base + rng.normal(0, 0.05, size=32).astype(np.float32))
        rows.append(
            {
                "obs_id": f"UNK_{k}",
                "state": "potential_unknown",
                "true_species": "frog" if k < 8 else "sheep",
                "site": "Pykara" if k % 2 == 0 else "Ooty_Shola",
                "device": f"DEV_{k % 3}",
                "timestamp": f"2026-06-10T{(6 + k) % 24:02d}:00:00",
                "habitat": {"habitat": "shola_forest"},
                "audio": {"spectrogram_url": f"/media/spectrogram/UNK_{k}.png"},
            }
        )
    X = np.stack(vecs, axis=0)
    known_ref = np.stack([np.eye(1, 32, 24, dtype=np.float32)[0]], axis=0)

    r1 = cluster_modality_space(
        modality="audio", rows=rows, embeddings=X, cfg=cfg, known_ref_embs=known_ref, known_ref_labels=["bird"]
    )
    r2 = cluster_modality_space(
        modality="audio", rows=rows, embeddings=X, cfg=cfg, known_ref_embs=known_ref, known_ref_labels=["bird"]
    )
    assert r1["n_clusters"] == r2["n_clusters"] >= 2
    assert r1["assignments"] == r2["assignments"]
    assert r1["umap_points"] == r2["umap_points"]
    assert all(p["modality_space"] == "audio" for p in r1["umap_points"])
    assert r1["held_out_eval"]["purity"] >= 0.90
    assert r1["held_out_eval"]["ari"] >= 0.80
    assert r1["held_out_eval"]["nmi"] >= 0.80


def test_artefact_flag_triggers_on_synthetic_confounded_fixture() -> None:
    import pandas as pd

    cfg = load_config(ROOT / "configs" / "default.yaml")
    # Cluster 0: 8 samples all from BROKEN_MIC at Sigur hour 03
    # Cluster 1: 8 samples spread across 4 devices, 3 sites, 4 hours
    rows = []
    labels = []
    for i in range(8):
        rows.append({"obs_id": f"A{i}", "device": "BROKEN_MIC", "site": "Sigur", "hour": "03"})
        labels.append(0)
    for i in range(8):
        rows.append(
            {
                "obs_id": f"B{i}",
                "device": f"MIC_{i % 4}",
                "site": ["Pykara", "Ooty_Shola", "Avalanche"][i % 3],
                "hour": f"{(7 + i) % 12:02d}",
            }
        )
        labels.append(1)

    art = compute_cluster_artefacts(pd.DataFrame(rows), np.array(labels), cfg)
    assert art["clusters"][0]["artefact_flag"] is True
    assert len(art["clusters"][0]["reasons"]) >= 1
    assert art["clusters"][1]["artefact_flag"] is False


def test_priority_breakdown_sums_correctly_and_demotes_artefact() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    rec_base = {
        "obs_id": "UNK_P1",
        "state": "potential_unknown",
        "audio": {"quality": 0.90},
        "image": None,
        "habitat": {"eco_anomaly": 0.50},
        "fusion": {
            "species": None,
            "candidate": "frog",
            "modalities_used": ["audio"],
            "conflict": False,
            "openset_scores": {"novelty_fused": 1.80, "threshold_applied": 1.20},
        },
        "cluster": {"cluster_id": "aud_0", "size": 8, "coherence": 0.85, "artefact_flag": False},
    }
    p_clean, bd_clean = compute_priority_with_breakdown(rec_base, class_train_counts={"bird": 10}, cfg=cfg)

    w = cfg.priority.weights
    expected_sum = (
        w.novelty * bd_clean.novelty_term
        + w.cluster_support * bd_clean.cluster_support_term
        + w.quality * bd_clean.quality_term
        + w.eco_anomaly * bd_clean.eco_anomaly_term
        + w.agreement * bd_clean.agreement_term
        + w.rarity * bd_clean.rarity_term
    )
    assert abs(p_clean - expected_sum) < 1e-3
    assert bd_clean.penalties == []

    rec_art = dict(rec_base, cluster={"cluster_id": "aud_0", "size": 8, "coherence": 0.85, "artefact_flag": True})
    p_art, bd_art = compute_priority_with_breakdown(rec_art, class_train_counts={"bird": 10}, cfg=cfg)
    assert "artefact_cluster_demoted" in bd_art.penalties
    assert abs(p_art - round(p_clean * cfg.priority.penalties.artefact, 4)) <= 1e-3
    assert p_art > 0.0  # demoted, not hidden


def test_deterministic_explanations_cite_only_real_fields(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    rec = {
        "obs_id": "EXP_01",
        "site": "Ooty_Shola",
        "state": "potential_unknown",
        "confidence": 0.84,
        "investigation_priority": 0.77,
        "audio": {
            "p_noise": 0.08,
            "quality": 0.88,
            "wind_burst_score": 0.05,
            "duration_s": 5.0,
            "windows": 3,
            "bio_gate_passed": True,
            "top_species": [{"species": "bird", "prob": 0.42}],
            "birdnet_top_hints": [{"label": "Garrulax cachinnans", "score": 0.31}],
            "spectrogram_url": "/media/spectrogram/EXP_01.png",
        },
        "image": None,
        "habitat": {
            "habitat": "shola_forest",
            "elevation_m": 2240.0,
            "season": "winter",
            "plausibility": 0.79,
            "eco_anomaly": 0.0,
            "ndvi": 0.71,
            "lst_c": 15.5,
        },
        "fusion": {
            "species": None,
            "candidate": "bird",
            "confidence": 0.84,
            "modalities_used": ["audio"],
            "conflict": False,
            "openset_scores": {
                "novelty_fused": 1.65,
                "threshold_applied": 1.21,
                "band": 0.15,
                "scoring_methods_used": ["mahalanobis", "knn"],
            },
        },
        "cluster": {"cluster_id": "aud_0", "modality_space": "audio", "size": 7, "artefact_flag": False},
        "evidence": [
            {"kind": "nearest_reference", "modality": "audio", "label": "bird", "distance": 0.142, "ref_obs_id": "TR_1"}
        ],
    }
    ev = build_deterministic_evidence(rec)
    summary = build_plain_language_summary(rec, ev)
    assert "EXP_01" in summary
    assert "Ooty_Shola" in summary
    assert "does not detect animals" in summary
    assert "1.65" in summary and "1.21" in summary
    assert len(ev) >= 4
    assert all(e.summary and any(ch.isdigit() for ch in e.summary) for e in ev)

    rec["explanation"] = summary
    out_csv = export_for_adaption_audit([rec], cfg, root=tmp_path)
    assert out_csv.exists()


def test_stage5_outputs_and_contract_valid() -> None:
    clusters_path = ROOT / "outputs" / "clusters.json"
    umap_aud = ROOT / "outputs" / "umap_audio.csv"
    umap_img = ROOT / "outputs" / "umap_image.csv"
    preds_path = ROOT / "outputs" / "predictions.json"
    assert clusters_path.exists() and umap_aud.exists() and umap_img.exists() and preds_path.exists()

    ClustersResponse.model_validate(json.loads(clusters_path.read_text(encoding="utf-8")))
    preds = json.loads(preds_path.read_text(encoding="utf-8"))
    assert len(preds) > 500
    for p in preds[:25]:
        obj = ObservationPrediction.model_validate(p)
        assert obj.priority_breakdown is not None
        assert len(obj.evidence) >= 2
        assert len(obj.explanation) > 20
