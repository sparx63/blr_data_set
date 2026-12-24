"""Ghost Population occupancy, validation, trends, and verification-plan API routes."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query

from src.schemas import GhostPsiPage, GhostTrendsResponse


def create_ghost_router(ghost_dir: Path, read_json_fn: Callable[[Path, Any], Any]) -> APIRouter:
    """Create APIRouter for Ghost Population endpoints."""
    router = APIRouter()

    @router.get("/api/ghost/summary")
    def ghost_summary() -> dict[str, Any]:
        p = ghost_dir / "summary.json"
        if not p.exists():
            return {"available": False, "detail": "Run python -m src.ghost.run --config configs/default.yaml"}
        return read_json_fn(p, {"available": False})

    @router.get("/api/ghost/audit")
    def ghost_audit() -> dict[str, Any]:
        p = ghost_dir / "cleaning_log.json"
        if not p.exists():
            return {"available": False}
        return read_json_fn(p, {"available": False})

    @router.get("/api/ghost/cal-validation")
    def ghost_cal_validation() -> dict[str, Any]:
        p = ghost_dir / "cal_validation.json"
        if not p.exists():
            return {"available": False}
        return read_json_fn(p, {"available": False})

    @router.get("/api/ghost/detection-model")
    def ghost_detection_model() -> dict[str, Any]:
        p = ghost_dir / "detection_model.json"
        if not p.exists():
            return {"available": False}
        return read_json_fn(p, {"available": False})

    @router.get("/api/ghost/sites", response_model=GhostPsiPage)
    def ghost_sites(
        split: str | None = None,
        region: str | None = None,
        site_id: str | None = None,
        species_id: str | None = None,
        wave: str | None = None,
        min_psi: float | None = Query(default=None, ge=0.0, le=1.0),
        limit: int = Query(default=200, ge=1, le=5000),
        offset: int = Query(default=0, ge=0, le=100000),
    ) -> GhostPsiPage:
        raw = read_json_fn(
            ghost_dir / "sites_psi.json",
            {"epistemic_note": "", "cal_count": 0, "blind_count": 0, "items": []},
        )
        items = list(raw.get("items") or [])
        if split:
            items = [r for r in items if str(r.get("split")).upper() == split.strip().upper()]
        if region:
            items = [r for r in items if str(r.get("region")).upper() == region.strip().upper()]
        if site_id:
            items = [r for r in items if str(r.get("site_id")).upper() == site_id.strip().upper()]
        if species_id:
            items = [r for r in items if str(r.get("species_id")).upper() == species_id.strip().upper()]
        if wave:
            items = [r for r in items if str(r.get("wave")).upper() == wave.strip().upper()]
        if min_psi is not None:
            items = [r for r in items if float(r.get("psi", 0.0)) >= float(min_psi)]
        return GhostPsiPage(
            generated_at=raw.get("generated_at"),
            frozen_params_sha256=raw.get("frozen_params_sha256"),
            epistemic_note=str(raw.get("epistemic_note") or ""),
            cal_count=int(raw.get("cal_count", 0)),
            blind_count=int(raw.get("blind_count", 0)),
            total=len(items),
            items=items[offset : offset + limit],
        )

    @router.get("/api/ghost/trends", response_model=GhostTrendsResponse)
    def ghost_trends(
        split: str | None = None,
        region: str | None = None,
        species_id: str | None = None,
        guild: str | None = None,
        trend_class: str | None = None,
        masked_only: bool = False,
        limit: int = Query(default=200, ge=1, le=2000),
        offset: int = Query(default=0, ge=0, le=100000),
    ) -> GhostTrendsResponse:
        raw = read_json_fn(ghost_dir / "trends.json", {"epistemic_note": "", "items": []})
        items = list(raw.get("items") or [])
        if split:
            items = [r for r in items if str(r.get("split")).upper() == split.strip().upper()]
        if region:
            items = [r for r in items if str(r.get("region")).upper() == region.strip().upper()]
        if species_id:
            items = [r for r in items if str(r.get("species_id")).upper() == species_id.strip().upper()]
        if guild:
            items = [r for r in items if str(r.get("guild")).lower() == guild.strip().lower()]
        if trend_class:
            items = [r for r in items if str(r.get("trend_class")) == trend_class.strip()]
        if masked_only:
            items = [r for r in items if bool(r.get("masked_by_false_positives"))]
        return GhostTrendsResponse(
            generated_at=raw.get("generated_at"),
            epistemic_note=str(raw.get("epistemic_note") or ""),
            cal_validation_summary=raw.get("cal_validation_summary") or {},
            cal_aggregates=raw.get("cal_aggregates") or {},
            blind_aggregates=raw.get("blind_aggregates") or {},
            total=len(items),
            items=items[offset : offset + limit],
        )

    @router.get("/api/ghost/optimizer")
    def ghost_optimizer() -> dict[str, Any]:
        p = ghost_dir / "optimizer.json"
        if not p.exists():
            return {"available": False}
        return read_json_fn(p, {"available": False})

    return router
