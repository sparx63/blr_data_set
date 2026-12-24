"""Phase 3 property-based tests (Hypothesis) and OpenAPI contract conformance suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.server import app
from src.config_loader import load_config
from src.data.splits import EVAL_SPLITS, assign_splits
from src.ghost.clean import clean_ghost_data
from src.schemas import (
    AuditResponse,
    ClustersResponse,
    GhostPsiPage,
    GhostTrendsResponse,
    HabitatSitesResponse,
    HealthResponse,
    MetricsResponse,
    ObservationPrediction,
    PipelineStatusResponse,
    PredictionsPage,
    ReviewQueueResponse,
    UmapPoint,
)

_CFG = load_config(ROOT / "configs" / "default.yaml")


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    active_vals=st.lists(st.integers(min_value=-5, max_value=120), min_size=4, max_size=8),
    scores=st.lists(
        st.sampled_from(["0.82", "75%", "1.45", "-0.2", "", "NA", "0.05", "bad"]),
        min_size=4,
        max_size=8,
    ),
    det_strs=st.lists(st.sampled_from(["1", "0", "true", "FALSE", "", "NA", "yes"]), min_size=4, max_size=8),
    ev_counts=st.lists(st.sampled_from(["-3", "0", "4", "", "99%"]), min_size=4, max_size=8),
)
def test_hypothesis_ghost_clean_invariants(
    tmp_path: Path,
    active_vals: list[int],
    scores: list[str],
    det_strs: list[str],
    ev_counts: list[str],
) -> None:
    raw = tmp_path / f"ghost_{abs(hash(tuple(active_vals)))}"
    raw.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "site_id": " cal_01 ",
                "region": " north ",
                "elevation_m": 1800,
                "initial_canopy": 0.7,
                "initial_isolation": 0.2,
                "audit_cost": 4,
            },
            {
                "site_id": "BLIND_01",
                "region": "south",
                "elevation_m": 1600,
                "initial_canopy": 0.6,
                "initial_isolation": 0.4,
                "audit_cost": 5,
            },
        ]
    ).to_csv(raw / "sites.csv", index=False)
    pd.DataFrame(
        [
            {
                "species_id": " sp_a ",
                "guild": " Bird ",
                "audio_suitability": 0.9,
                "camera_suitability": 0.2,
                "conservation_weight": 1.5,
            }
        ]
    ).to_csv(raw / "species.csv", index=False)
    pd.DataFrame(
        [
            {
                "site_id": "CAL_01",
                "wave": "w0",
                "canopy_fraction": 0.7,
                "fragmentation": 0.2,
                "disturbance_index": 0.1,
                "water_availability": 0.6,
            },
            {
                "site_id": "CAL_01",
                "wave": "W0",
                "canopy_fraction": 0.7,
                "fragmentation": 0.2,
                "disturbance_index": 0.1,
                "water_availability": 0.6,
            },
            {
                "site_id": "BLIND_01",
                "wave": "w0",
                "canopy_fraction": "",
                "fragmentation": 0.3,
                "disturbance_index": 0.2,
                "water_availability": 0.5,
            },
        ]
    ).to_csv(raw / "habitat_by_wave.csv", index=False)

    n = len(active_vals)
    srv_rows = []
    det_rows = []
    for i in range(n):
        sid = f"CAL_01-W0-V{i + 1:02d}"
        srv_rows.append(
            {
                "survey_id": f" {sid.lower()} ",
                "site_id": " cal_01 ",
                "wave": "w0",
                "replicate": i + 1,
                "modality": "AUDIO",
                "firmware": " v1 ",
                "time_of_day": " Dawn ",
                "scheduled_minutes": 60,
                "active_minutes": active_vals[i],
                "noise_index": 0.2,
                "obstruction_index": 0.1,
                "rain_index": 0.0,
            }
        )
        det_rows.append(
            {
                "survey_id": sid,
                "species_id": "SP_A",
                "reported_detection": det_strs[i % len(det_strs)],
                "model_score": scores[i % len(scores)],
                "event_count": ev_counts[i % len(ev_counts)],
            }
        )
    pd.DataFrame(srv_rows).to_csv(raw / "surveys.csv", index=False)
    pd.DataFrame(det_rows).to_csv(raw / "detector_outputs.csv", index=False)
    pd.DataFrame([{"site_id": "CAL_01", "species_id": "SP_A", "wave": "W0", "occupied": 1}]).to_csv(
        raw / "reference_occupancy.csv", index=False
    )

    cfg = _CFG.model_copy(deep=True)
    cfg.ghost.raw_dir = str(raw)
    ds = clean_ghost_data(cfg, project_root=ROOT)

    assert (ds.surveys["effort"] >= 0.0).all() and (ds.surveys["effort"] <= 1.0).all()
    assert ds.surveys.loc[ds.surveys["active_minutes"] <= 0, "usable_survey"].eq(False).all()
    valid_ms = ds.detector_outputs["model_score"].dropna()
    assert ((valid_ms >= 0.0) & (valid_ms <= 1.0)).all()
    valid_ec = ds.detector_outputs["event_count"].dropna()
    assert (valid_ec >= 0.0).all()
    assert ds.cal_sites == ["CAL_01"] and ds.blind_sites == ["BLIND_01"]
    assert ds.habitat_by_wave.duplicated(subset=["site_id", "wave"]).sum() == 0


@settings(max_examples=12, deadline=None)
@given(seed=st.integers(min_value=1, max_value=9999))
def test_hypothesis_assign_splits_zero_leakage_and_deterministic(seed: int) -> None:
    rows: list[dict[str, Any]] = []
    for sp in ("dog", "cat", "bird", "frog"):
        for g in range(6):
            gid = f"{sp}_g{g}"
            ch = f"hash_{sp}_{g}"
            for k in range(2):
                rows.append(
                    {
                        "obs_id": f"{gid}_{k}",
                        "modality": "audio",
                        "file_path": f"data/{gid}_{k}.wav",
                        "content_hash": ch,
                        "species_label": sp,
                        "is_labelled": True,
                        "is_noise": False,
                        "group_id": gid,
                        "quality_flags": "ok",
                    }
                )
    for g in range(5):
        rows.append(
            {
                "obs_id": f"noise_{g}",
                "modality": "audio",
                "file_path": f"data/noise_{g}.wav",
                "content_hash": f"hash_noise_{g}",
                "species_label": "noise",
                "is_labelled": False,
                "is_noise": True,
                "group_id": f"noise_g{g}",
                "quality_flags": "ok",
            }
        )
    df = pd.DataFrame(rows)
    cfg = _CFG.model_copy(deep=True)
    cfg.project.seed = seed
    cfg.data.splits.held_out_unknown_species = ["frog"]

    s1, d1 = assign_splits(df, cfg)
    _s2, d2 = assign_splits(df, cfg)
    assert d1 == d2
    assert set(s1.loc[s1["species_label"] == "frog", "split"]) == {"test_unknown"}

    eval_df = s1[s1["split"].isin(EVAL_SPLITS)]
    assert eval_df.groupby("content_hash")["split"].nunique().max() == 1
    assert eval_df.groupby("group_id")["split"].nunique().max() == 1


def test_openapi_get_endpoints_match_saved_schema_and_models() -> None:
    oa = json.loads((ROOT / "docs" / "openapi.json").read_text(encoding="utf-8"))
    live_oa = app.openapi()
    assert set(oa["paths"].keys()) == set(live_oa["paths"].keys())

    client = TestClient(app)
    typed_checks = [
        ("/api/health", HealthResponse),
        ("/api/run/status", PipelineStatusResponse),
        ("/api/pipeline/status", PipelineStatusResponse),
        ("/api/predictions?limit=5", PredictionsPage),
        ("/api/metrics", MetricsResponse),
        ("/api/clusters", ClustersResponse),
        ("/api/audit", AuditResponse),
        ("/api/habitat/sites", HabitatSitesResponse),
        ("/api/review/queue?limit=5", ReviewQueueResponse),
        ("/api/ghost/sites?limit=5", GhostPsiPage),
        ("/api/ghost/trends?limit=5", GhostTrendsResponse),
    ]
    for url, model_cls in typed_checks:
        r = client.get(url)
        assert r.status_code == 200, f"{url} returned {r.status_code}"
        model_cls.model_validate(r.json())

    r_umap = client.get("/api/umap")
    assert r_umap.status_code == 200
    for pt in r_umap.json()[:5]:
        UmapPoint.model_validate(pt)

    first_id = client.get("/api/predictions?limit=1").json()["items"][0]["obs_id"]
    ObservationPrediction.model_validate(client.get(f"/api/predictions/{first_id}").json())

    for url in (
        "/api/unknown-proof",
        "/api/adaption",
        "/api/before-after",
        "/api/twist-u1",
        "/api/xc-openset",
        "/api/events",
        "/api/registry",
        "/api/report",
        "/api/reviews/export",
        "/api/ghost/summary",
        "/api/ghost/audit",
        "/api/ghost/cal-validation",
        "/api/ghost/detection-model",
        "/api/ghost/optimizer",
        "/api/media/attribution",
    ):
        r = client.get(url)
        assert r.status_code == 200, f"{url} failed with {r.status_code}"
        assert isinstance(r.json(), (dict, list))
