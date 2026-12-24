"""FastAPI v2.0 legacy mock server (fixture subset only).

IMPORTANT FOR FRONTEND CONSUMERS:
  This mock server only implements the baseline v2.0 fixture routes and does NOT serve
  the full v2.1/v2.2 API (events timeline, immutable audit/review endpoints, twist-u1,
  xc-openset, automated report, or Ghost Population endpoints).
  Frontend development and demos MUST use the live API (`uvicorn app.server:app --port 7860`
  or `https://beyond-the-canopy.onrender.com`).
"""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.mock_fixtures import (
    MOCK_AUDIT,
    MOCK_CLUSTERS,
    MOCK_HABITAT_SITES,
    MOCK_METRICS,
    MOCK_UMAP,
    build_mock_predictions,
    ensure_mock_media,
)
from src.config_loader import load_config
from src.schemas import (
    AuditResponse,
    ClustersResponse,
    HabitatSitesResponse,
    HealthResponse,
    MetricsResponse,
    ModalityLiteral,
    ObservationPrediction,
    OpenSetScores,
    PipelineRunRequest,
    PipelineRunResponse,
    PipelineStatusResponse,
    PredictionsPage,
    ReviewRequest,
    ReviewResponse,
    ReviewStatus,
    SpeakRequest,
    SpeakResponse,
    StateLiteral,
    UmapPoint,
    WhatIfResponse,
)

cfg = load_config()
OUTPUTS_DIR = cfg.paths.resolve(cfg.paths.outputs_dir, ROOT)
ensure_mock_media(OUTPUTS_DIR)

_PREDICTIONS: list[ObservationPrediction] = build_mock_predictions()
_REVIEWS: dict[str, ReviewStatus] = {}
_JOBS: dict[str, PipelineStatusResponse] = {
    "mock_run_init": PipelineStatusResponse(
        job_id="mock_run_init",
        status="succeeded",
        stage="complete",
        progress=1.0,
        error=None,
    )
}

app = FastAPI(title="Beyond the Canopy v2 (Mock Contract Server)", version=cfg.project.version)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.server.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _state_counts(items: list[ObservationPrediction]) -> dict[StateLiteral, int]:
    counts: dict[StateLiteral, int] = {
        "known": 0,
        "potential_unknown": 0,
        "noise": 0,
        "ambiguous": 0,
    }
    for rec in items:
        counts[rec.state] += 1
    return counts


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version="2.0.0-mock-legacy",
        data_mode=cfg.project.data_mode,
        mock_mode=True,
        models={
            "audio_primary": f"{cfg.audio.primary.backend}-{cfg.audio.primary.runtime}",
            "audio_secondary": cfg.audio.secondary.backend if cfg.audio.secondary.enabled else "disabled",
            "vision_detector": cfg.vision.detector.backend,
            "vision_encoder": cfg.vision.encoder.backend,
            "mock_notice": "Legacy v2.0 mock fixtures only; use live app.server:app for v2.1/v2.2 routes.",
        },
        last_run_at="2026-12-19T14:55:00Z",
        record_count=len(_PREDICTIONS),
    )


@app.get("/api/predictions", response_model=PredictionsPage)
def list_predictions(
    state: StateLiteral | None = None,
    site: str | None = None,
    modality: str | None = None,
    cluster_id: str | None = None,
    min_priority: float | None = Query(default=None, ge=0.0, le=1.0),
    search: str | None = None,
    sort_by: str = "priority",
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> PredictionsPage:
    filtered = list(_PREDICTIONS)
    if state is not None:
        filtered = [r for r in filtered if r.state == state]
    if site is not None:
        filtered = [r for r in filtered if r.site == site]
    if modality is not None:
        if modality == "both":
            filtered = [r for r in filtered if len(r.fusion.modalities_used) == 2]
        else:
            filtered = [r for r in filtered if modality in r.fusion.modalities_used]
    if cluster_id is not None:
        filtered = [r for r in filtered if r.cluster_id == cluster_id]
    if min_priority is not None:
        filtered = [r for r in filtered if r.investigation_priority >= min_priority]
    if search:
        q = search.lower()
        filtered = [
            r
            for r in filtered
            if q in r.obs_id.lower()
            or (r.species and q in r.species.lower())
            or q in r.site.lower()
            or q in r.explanation.lower()
        ]

    if sort_by == "confidence":
        filtered.sort(key=lambda r: r.confidence, reverse=True)
    elif sort_by == "timestamp":
        filtered.sort(key=lambda r: r.timestamp, reverse=True)
    else:
        filtered.sort(key=lambda r: r.investigation_priority, reverse=True)

    counts = _state_counts(_PREDICTIONS)
    page_items = filtered[offset : offset + limit]
    return PredictionsPage(total=len(filtered), counts_by_state=counts, items=page_items)


@app.get("/api/predictions/{obs_id}", response_model=ObservationPrediction)
def get_prediction(obs_id: str) -> ObservationPrediction:
    rec = next((r for r in _PREDICTIONS if r.obs_id == obs_id), None)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Observation {obs_id} not found")
    return rec


@app.get("/api/metrics", response_model=MetricsResponse)
def get_metrics() -> MetricsResponse:
    m = MOCK_METRICS.model_copy(deep=True)
    m.n_records = len(_PREDICTIONS)
    m.state_counts = _state_counts(_PREDICTIONS)
    return m


@app.get("/api/umap", response_model=list[UmapPoint])
def get_umap(modality_space: ModalityLiteral | None = None) -> list[UmapPoint]:
    if modality_space is None:
        return MOCK_UMAP
    return [p for p in MOCK_UMAP if p.modality_space == modality_space]


@app.get("/api/clusters", response_model=ClustersResponse)
def get_clusters() -> ClustersResponse:
    return MOCK_CLUSTERS


@app.get("/api/audit", response_model=AuditResponse)
def get_audit() -> AuditResponse:
    return MOCK_AUDIT


@app.get("/api/habitat/sites", response_model=HabitatSitesResponse)
def get_habitat_sites() -> HabitatSitesResponse:
    return MOCK_HABITAT_SITES


@app.get("/api/whatif/{obs_id}", response_model=WhatIfResponse)
def whatif(obs_id: str, drop: ModalityLiteral = "audio") -> WhatIfResponse:
    rec = next((r for r in _PREDICTIONS if r.obs_id == obs_id), None)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Observation {obs_id} not found")

    remaining = rec.image if drop == "audio" else rec.audio
    kept_modality: ModalityLiteral = "image" if drop == "audio" else "audio"

    if remaining is None:
        return WhatIfResponse(
            obs_id=obs_id,
            dropped=drop,
            state="ambiguous",
            species=None,
            confidence=0.0,
            modalities_used=[],
            conflict=False,
            openset_scores=OpenSetScores(
                novelty_fused=0.0,
                threshold_applied=cfg.openset.fallback_novelty_threshold,
                band=cfg.openset.novelty_band,
                scoring_methods_used=[],
            ),
            note=f"No modality remains after dropping {drop}.",
        )

    th = MOCK_METRICS.thresholds.get(f"{kept_modality}_novelty") or cfg.openset.fallback_novelty_threshold
    band = cfg.openset.novelty_band
    top = remaining.top_species[0] if remaining.top_species else None

    if remaining.is_noise or not remaining.bio_gate_passed:
        new_state: StateLiteral = "noise"
        species = None
        conf = remaining.p_noise
    elif remaining.novelty > th + band:
        new_state = "potential_unknown"
        species = None
        conf = 1.0 - (top.prob if top else 0.0)
    elif remaining.novelty >= th - band or (top is None):
        new_state = "ambiguous"
        species = top.species if top else None
        conf = (top.prob if top else 0.0) * cfg.fusion.single_modality_conf_scale
    else:
        new_state = "known"
        species = top.species
        conf = min(1.0, top.prob * cfg.fusion.single_modality_conf_scale)

    return WhatIfResponse(
        obs_id=obs_id,
        dropped=drop,
        state=new_state,
        species=species,
        confidence=round(float(conf), 4),
        modalities_used=[kept_modality],
        conflict=False,
        openset_scores=OpenSetScores(
            novelty_fused=remaining.novelty,
            threshold_applied=float(th),
            band=band,
            scoring_methods_used=rec.fusion.openset_scores.scoring_methods_used,
        ),
        note=f"Mock recompute after dropping {drop}; single-modality confidence scaled by {cfg.fusion.single_modality_conf_scale}.",
    )


@app.post("/api/speak", response_model=SpeakResponse)
def speak(req: SpeakRequest) -> SpeakResponse:
    rec = next((r for r in _PREDICTIONS if r.obs_id == req.obs_id), None)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Observation {req.obs_id} not found")
    text = req.text or rec.explanation
    return SpeakResponse(
        mode="browser",
        url=None,
        text=text,
        reason="Mock server offline mode (ElevenLabs disabled or key unset).",
    )


@app.post("/api/observations/{obs_id}/review", response_model=ReviewResponse)
def review_observation(obs_id: str, req: ReviewRequest) -> ReviewResponse:
    rec = next((r for r in _PREDICTIONS if r.obs_id == obs_id), None)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Observation {obs_id} not found")
    status_obj = ReviewStatus(
        status=req.status or "unreviewed",
        reviewer_species=req.reviewer_species,
        notes=req.notes,
        updated_at=datetime.now(UTC).isoformat(),
    )
    _REVIEWS[obs_id] = status_obj
    rec.review_status = status_obj
    return ReviewResponse(obs_id=obs_id, review_status=status_obj)


@app.post("/api/pipeline/run", response_model=PipelineRunResponse, status_code=202)
def trigger_pipeline(req: PipelineRunRequest) -> PipelineRunResponse:
    job_id = f"mock_run_{len(_JOBS) + 1}"
    _JOBS[job_id] = PipelineStatusResponse(
        job_id=job_id,
        status="succeeded",
        stage="complete",
        progress=1.0,
        error=None,
    )
    return PipelineRunResponse(job_id=job_id, status="succeeded")


@app.get("/api/pipeline/status", response_model=PipelineStatusResponse)
def pipeline_status(job_id: str | None = None) -> PipelineStatusResponse:
    if job_id is None:
        last_key = list(_JOBS.keys())[-1]
        return _JOBS[last_key]
    if job_id not in _JOBS:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return _JOBS[job_id]


@app.get("/media/{kind}/{name:path}")
def serve_media(kind: str, name: str):
    if kind in {"audio", "image"}:
        path = ROOT / name
    elif kind == "spectrogram":
        path = OUTPUTS_DIR / "spectrograms" / Path(name).name
    elif kind == "crop":
        path = OUTPUTS_DIR / "crops" / Path(name).name
    elif kind == "narration":
        path = OUTPUTS_DIR / "narration" / Path(name).name
    else:
        raise HTTPException(status_code=404, detail="Unknown media kind")

    resolved = path.resolve()
    allowed = (ROOT.resolve(), OUTPUTS_DIR.resolve())
    if not any(resolved.is_relative_to(base) for base in allowed) or not resolved.is_file():
        raise HTTPException(status_code=404, detail="Media file not found")
    return FileResponse(resolved)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.mock_server:app",
        host=cfg.server.host,
        port=int(os.getenv("PORT", str(cfg.server.port))),
        reload=False,
    )
