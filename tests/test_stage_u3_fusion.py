"""Stage U3 tests: Evidence-aware fusion association layer & missing-modality preservation."""

from __future__ import annotations

from pathlib import Path

from src.config_loader import load_config
from src.fusion.fuse import classify_pair_association, fuse_observation_group

ROOT = Path(__file__).resolve().parents[1]


def _obs(species: str, prob: float, novelty: float = 0.25) -> dict:
    other = round(max(0.0, 1.0 - prob), 4)
    probs = {species: prob}
    if species != "dog":
        probs["dog"] = round(other * 0.5, 4)
    if species != "bird":
        probs["bird"] = round(other * 0.5, 4)
    return {
        "probs_dict": probs,
        "top_species_name": species,
        "top_species_prob": prob,
        "quality": 0.88,
        "bio_gate_passed": True,
        "is_noise": False,
        "p_biological": 0.92,
        "novelty_fused": novelty,
        "threshold": 0.80,
    }


def test_bird_and_deer_non_conflict_independent_same_habitat() -> None:
    cfg = load_config(ROOT / "configs/default.yaml")
    a_bird = _obs("bird", 0.88)
    v_deer = _obs("deer", 0.91)

    res = fuse_observation_group(
        audio_obs=a_bird,
        vision_obs=v_deer,
        eco_prior=None,
        site="Ooty_Shola",
        habitat="shola_forest",
        elevation_m=2200.0,
        timestamp="2026-06-15T06:00:00",
        cfg=cfg,
        link_reason="timestamp_site_window:18.0s",
        dt_s=18.0,
    )
    assert res["association_type"] == "independent_same_habitat"
    assert res["conflict"] is False
    assert res["outcome"].state == "known"
    assert res["outcome"].species == "deer"
    assert res["outcome"].confidence >= 0.88
    assert sorted(res["associated_taxa"]) == ["bird", "deer"]


def test_supporting_same_event_fuses_without_conflict() -> None:
    cfg = load_config(ROOT / "configs/default.yaml")
    a_crow = _obs("crow", 0.82)
    v_bird = _obs("bird", 0.78)
    res = fuse_observation_group(
        audio_obs=a_crow,
        vision_obs=v_bird,
        eco_prior=None,
        site="Coonoor",
        habitat="tea_forest_edge",
        elevation_m=1850.0,
        timestamp="2026-06-15T07:00:00",
        cfg=cfg,
        link_reason="explicit_link_id:L_SUP",
        dt_s=0.0,
    )
    assert res["association_type"] == "supporting_same_event"
    assert res["conflict"] is False
    assert res["outcome"].state == "known"


def test_contradictory_same_subject_lowers_confidence_and_flags_conflict() -> None:
    cfg = load_config(ROOT / "configs/default.yaml")
    a_dog = _obs("dog", 0.89)
    v_cat = _obs("cat", 0.90)
    res = fuse_observation_group(
        audio_obs=a_dog,
        vision_obs=v_cat,
        eco_prior=None,
        site="Mudumalai",
        habitat="moist_deciduous",
        elevation_m=950.0,
        timestamp="2026-06-15T10:30:00",
        cfg=cfg,
        link_reason="explicit_link_id:L_CONF",
        dt_s=0.0,
        same_subject=True,
    )
    assert res["association_type"] == "contradictory_same_subject"
    assert res["conflict"] is True
    assert res["outcome"].state == "ambiguous"
    assert res["outcome"].confidence <= 0.50
    assert any(ev.kind == "conflict_alert" for ev in res["extra_evidence"])


def test_missing_optional_modality_does_not_reduce_confidence() -> None:
    cfg = load_config(ROOT / "configs/default.yaml")
    a_rooster = _obs("rooster", 0.91)
    v_rooster = _obs("rooster", 0.91)

    res_single = fuse_observation_group(
        audio_obs=a_rooster,
        vision_obs=None,
        eco_prior=None,
        site="Kotagiri",
        habitat="shola_edge",
        elevation_m=1750.0,
        timestamp="2026-06-15T06:30:00",
        cfg=cfg,
        link_reason="single_modality_unlinked",
    )
    res_both = fuse_observation_group(
        audio_obs=a_rooster,
        vision_obs=v_rooster,
        eco_prior=None,
        site="Kotagiri",
        habitat="shola_edge",
        elevation_m=1750.0,
        timestamp="2026-06-15T06:30:00",
        cfg=cfg,
        link_reason="explicit_link_id:L_SAME",
    )
    assert res_single["association_type"] == "single_modality"
    assert res_single["missing_optional_modality_note"] is not None
    assert "not penalized" in res_single["missing_optional_modality_note"].lower()
    assert res_single["outcome"].confidence >= res_both["outcome"].confidence - 1e-4

    # Direct association classifier check for explicit non-same-subject flag
    assoc_ind = classify_pair_association(
        a_rooster["probs_dict"],
        _obs("dog", 0.85)["probs_dict"],
        cfg=cfg,
        link_reason="timestamp_site_window:90.0s",
        dt_s=90.0,
        same_subject=False,
    )
    assert assoc_ind["association_type"] == "independent_same_habitat"
    assert assoc_ind["conflict"] is False
