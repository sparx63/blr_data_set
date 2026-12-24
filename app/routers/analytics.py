"""Analytics, open-set benchmarks, Adaption, clusters/UMAP, ecology, and counterfactual routers."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi import Path as PathParam
from fastapi.responses import FileResponse

from src.config_loader import AppConfig
from src.schemas import (
    ID_REGEX,
    AuditResponse,
    ClustersResponse,
    HabitatSiteInfo,
    HabitatSitesResponse,
    MetricsResponse,
    ModalityLiteral,
    ObservationPrediction,
    OpenSetScores,
    StateLiteral,
    UmapPoint,
    WhatIfResponse,
)


def create_analytics_router(
    cfg: AppConfig,
    root: Path,
    outputs_dir: Path,
    read_json_fn: Callable[[Path, Any], Any],
    load_predictions_fn: Callable[[], list[ObservationPrediction]],
    state_counts_fn: Callable[[list[ObservationPrediction]], dict[StateLiteral, int]],
    load_telemetry_fn: Callable[[Path], dict[str, Any]],
) -> APIRouter:
    """Create APIRouter for metrics, benchmarks, clusters, UMAP, ecology, report, and whatif."""
    router = APIRouter()

    @router.get("/api/metrics", response_model=MetricsResponse)
    def get_metrics() -> MetricsResponse:
        preds = load_predictions_fn()
        m_raw = read_json_fn(cfg.paths.resolve(cfg.paths.metrics_json, root), {})
        os_raw = read_json_fn(outputs_dir / "openset_eval.json", {})
        cl_raw = read_json_fn(cfg.paths.resolve(cfg.paths.clusters_json, root), {})
        ba_raw = read_json_fn(cfg.paths.resolve(cfg.twist.paths.before_after_json, root), {})
        acc_rec = ba_raw.get("accuracy_reconciliation") or {}

        s4 = os_raw or (m_raw.get("stage_4") or {})
        s5 = m_raw.get("stage_5") or {}
        os_block = s4.get("openset") or {}
        aud_os = os_block.get("audio") or {}
        vis_os = os_block.get("vision") or {}
        drop_full = (s4.get("drop_modality") or {}).get("full") or {}
        aud_m = (m_raw.get("modalities") or {}).get("audio") or {}

        aud_fused = (aud_os.get("fused") or {}).get("auroc")
        vis_fused = (vis_os.get("fused") or {}).get("auroc")
        auroc_vals = [float(x) for x in (aud_fused, vis_fused) if x is not None]
        unk_vals = [
            float(x)
            for x in (aud_os.get("unknown_flagged_rate_strict"), vis_os.get("unknown_flagged_rate_strict"))
            if x is not None
        ]

        by_method: dict[str, float] = {}
        for k, v in (aud_os.get("methods") or {}).items():
            if isinstance(v, dict) and v.get("auroc") is not None:
                by_method[f"audio_{k}"] = float(v["auroc"])
        for k, v in (vis_os.get("methods") or {}).items():
            if isinstance(v, dict) and v.get("auroc") is not None:
                by_method[f"image_{k}"] = float(v["auroc"])

        strict_node = acc_rec.get("strict_end_to_end")
        cand_node = acc_rec.get("secondary_candidate_including_ambiguous")
        ungated_node = acc_rec.get("secondary_ungated_closed_set")

        return MetricsResponse(
            n_records=len(preds),
            known_accuracy=drop_full.get("accuracy"),
            known_macro_f1=drop_full.get("macro_f1"),
            candidate_accuracy=drop_full.get("paired_accuracy"),
            strict_end_to_end=strict_node.get("accuracy") if isinstance(strict_node, dict) else strict_node,
            candidate_including_ambiguous=(
                cand_node.get("accuracy")
                if isinstance(cand_node, dict)
                else acc_rec.get("secondary_candidate_including_ambiguous", drop_full.get("accuracy"))
            ),
            ungated_closed_set=ungated_node.get("accuracy") if isinstance(ungated_node, dict) else ungated_node,
            accuracy_reconciliation=acc_rec,
            openset_auroc=round(float(np.mean(auroc_vals)), 4) if auroc_vals else None,
            openset_auroc_by_method=by_method,
            unknown_recall=round(float(np.mean(unk_vals)), 4) if unk_vals else None,
            noise_f1=(aud_m.get("noise_gate") or {}).get("noise_catch_rate"),
            state_counts=state_counts_fn(preds),
            thresholds={
                "audio_novelty": aud_os.get("calib_threshold"),
                "image_novelty": vis_os.get("calib_threshold"),
                "audio_bio_gate": cfg.gates.audio_bio_threshold,
                "image_detector_min": cfg.vision.detector.animal_conf_min,
            },
            artefact=cl_raw.get("associations") or {},
            dataset={
                "is_proxy_data": bool(m_raw.get("is_proxy_data", True)),
                "manifest_rows": m_raw.get("manifest_rows", len(preds)),
                "stage_5_spaces": s5.get("spaces") or {},
            },
        )

    @router.get("/api/unknown-proof")
    def get_unknown_proof() -> dict[str, Any]:
        proof_path = outputs_dir / "unknown_proof.json"
        if not proof_path.exists():
            return {"available": False, "detail": "outputs/unknown_proof.json not generated yet."}
        return read_json_fn(proof_path, {"available": False})

    @router.get("/api/adaption")
    def get_adaption() -> dict[str, Any]:
        """Serve Adaption AI usage log, curation quality scores, and explanation audit summary."""
        log_path = cfg.paths.resolve(cfg.paths.adaption_usage_log_jsonl, root)
        quality_path = cfg.paths.resolve(cfg.paths.adaption_quality_json, root)
        audit_path = cfg.paths.resolve(cfg.paths.adaption_explanations_audit_json, root)

        events: list[dict[str, Any]] = []
        if log_path.exists():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                line_s = line.strip()
                if not line_s:
                    continue
                try:
                    events.append(json.loads(line_s))
                except json.JSONDecodeError:
                    continue

        return {
            "enabled": bool(cfg.integrations.adaption.enabled),
            "quality": read_json_fn(quality_path, {"mode": "not_run"}),
            "explanations_audit": read_json_fn(audit_path, {"mode": "not_run"}),
            "twist_audit": read_json_fn(
                cfg.paths.resolve(cfg.twist.paths.adaption_twist_json, root), {"status": "not_run"}
            ),
            "usage_log_count": len(events),
            "usage_log": events[-50:],
        }

    @router.get("/api/before-after")
    def get_before_after() -> dict[str, Any]:
        p = cfg.paths.resolve(cfg.twist.paths.before_after_json, root)
        if not p.exists():
            return {"available": False, "detail": "outputs/before_after.json not generated yet."}
        return read_json_fn(p, {"available": False})

    @router.get("/api/twist-u1")
    def get_twist_u1() -> dict[str, Any]:
        p = outputs_dir / "twist_u1_eval.json"
        if not p.exists():
            return {"available": False, "detail": "outputs/twist_u1_eval.json not generated yet."}
        return read_json_fn(p, {"available": False})

    @router.get("/api/xc-openset")
    def get_xc_openset() -> dict[str, Any]:
        p = outputs_dir / "xc_openset_eval.json"
        if not p.exists():
            return {"available": False, "detail": "outputs/xc_openset_eval.json not generated yet."}
        return read_json_fn(p, {"available": False})

    @router.get("/api/events")
    def get_events(
        obs_id: str | None = Query(default=None, max_length=128, pattern=ID_REGEX),
        include_simulated: bool = True,
    ) -> dict[str, Any]:
        idx = read_json_fn(outputs_dir / "events_index.json", None)
        ev_eval = read_json_fn(outputs_dir / "events_eval.json", {"available": False})
        if obs_id is not None:
            by_obs = (idx or {}).get("by_obs_id") or {}
            if obs_id in by_obs:
                return {"obs_id": obs_id, "waveform_separation_claimed": False, "events": by_obs[obs_id]}
            preds = load_predictions_fn()
            rec = next((r for r in preds if r.obs_id == obs_id), None)
            if rec is None:
                raise HTTPException(status_code=404, detail=f"Observation {obs_id} not found")
            return {
                "obs_id": obs_id,
                "waveform_separation_claimed": False,
                "events": [e.model_dump() for e in (rec.audio.events if rec.audio else [])],
            }
        return {
            "available": idx is not None or bool(ev_eval.get("available")),
            "waveform_separation_claimed": False,
            "audio_observations_processed": (idx or {}).get("audio_observations_processed", 0),
            "total_events_detected": (idx or {}).get("total_events_detected", 0),
            "overlap_eval": {k: v for k, v in ev_eval.items() if k != "files"} if ev_eval else {},
            "simulated_overlap_examples": (ev_eval.get("files") or []) if include_simulated else [],
            "by_obs_id": (idx or {}).get("by_obs_id") or {},
        }

    @router.get("/api/registry")
    def get_registry() -> dict[str, Any]:
        p = cfg.paths.resolve(cfg.twist.paths.registry_json, root)
        if not p.exists():
            return {"available": False, "entries": []}
        return read_json_fn(p, {"available": False, "entries": []})

    @router.get("/api/report")
    def get_investigation_report(format: Literal["json", "html"] = Query(default="json")):
        html_p = cfg.paths.resolve(cfg.twist.paths.investigation_report_html, root)
        md_p = cfg.paths.resolve(cfg.twist.paths.investigation_report_md, root)
        if format.lower() == "html" and html_p.exists():
            return FileResponse(html_p, media_type="text/html")
        return {
            "available": html_p.exists() or md_p.exists(),
            "html_url": "/api/report?format=html",
            "markdown": md_p.read_text(encoding="utf-8") if md_p.exists() else None,
            "html": html_p.read_text(encoding="utf-8") if html_p.exists() else None,
            "before_after": read_json_fn(cfg.paths.resolve(cfg.twist.paths.before_after_json, root), {}),
            "registry": read_json_fn(cfg.paths.resolve(cfg.twist.paths.registry_json, root), {}),
        }

    @router.get("/api/clusters", response_model=ClustersResponse)
    def get_clusters() -> ClustersResponse:
        raw = read_json_fn(cfg.paths.resolve(cfg.paths.clusters_json, root), {"associations": {}, "clusters": []})
        return ClustersResponse(associations=raw.get("associations") or {}, clusters=raw.get("clusters") or [])

    @router.get("/api/umap", response_model=list[UmapPoint])
    def get_umap(modality_space: ModalityLiteral | None = None) -> list[UmapPoint]:
        rows: list[UmapPoint] = []
        target_files: list[Path] = []
        if modality_space == "audio":
            target_files = [outputs_dir / "umap_audio.csv"]
        elif modality_space == "image":
            target_files = [outputs_dir / "umap_image.csv"]
        else:
            for p in (outputs_dir / "umap_audio.csv", outputs_dir / "umap_image.csv"):
                if p.exists():
                    target_files.append(p)
            if not target_files and (outputs_dir / "umap_novel.csv").exists():
                target_files = [outputs_dir / "umap_novel.csv"]

        for p in target_files:
            if not p.exists():
                continue
            df = pd.read_csv(p)
            for _, r in df.iterrows():
                cid = (
                    None
                    if pd.isna(r.get("cluster_id")) or str(r.get("cluster_id")).strip() == ""
                    else str(r["cluster_id"])
                )
                rows.append(
                    UmapPoint(
                        obs_id=str(r["obs_id"]),
                        modality_space=str(r["modality_space"]),  # type: ignore[arg-type]
                        x=float(r["x"]),
                        y=float(r["y"]),
                        cluster_id=cid,
                        artefact_flag=bool(r.get("artefact_flag", False)),
                        state=str(r["state"]),  # type: ignore[arg-type]
                        priority=float(np.clip(float(r.get("priority", 0.0)), 0.0, 1.0)),
                    )
                )
        return rows

    @router.get("/api/audit", response_model=AuditResponse)
    def get_audit() -> AuditResponse:
        legacy = read_json_fn(cfg.paths.resolve(cfg.paths.audit_json, root), None)
        if isinstance(legacy, dict) and "rows" in legacy:
            return AuditResponse.model_validate(legacy)
        rep = read_json_fn(cfg.paths.resolve(cfg.paths.audit_report_json, root), {})
        preds = load_predictions_fn()
        splits_cnt: dict[str, int] = {}
        for p in preds:
            splits_cnt[p.split] = splits_cnt.get(p.split, 0) + 1
        return AuditResponse(
            rows=int(rep.get("total_candidate_rows", len(preds))),
            dupe_rows=int(rep.get("exact_duplicates_count", 0)),
            missing_pct={k: float(v) for k, v in (rep.get("missing_metadata_pct") or {}).items()},
            splits=splits_cnt,
            species={str(k): int(v) for k, v in (rep.get("label_distribution") or {}).items()},
            missing_audio_files=0,
            missing_image_files=0,
        )

    @router.get("/api/habitat/sites", response_model=HabitatSitesResponse)
    def get_habitat_sites() -> HabitatSitesResponse:
        tele = load_telemetry_fn(cfg.paths.resolve(cfg.paths.catalog_dir, root))
        preds = load_predictions_fn()
        by_site: dict[str, dict[str, Any]] = {}
        for r in preds:
            if r.site not in by_site:
                by_site[r.site] = {
                    "site": r.site,
                    "site_is_proxy": r.site_is_proxy,
                    "site_label_note": r.site_label_note,
                    "lat": r.lat,
                    "lon": r.lon,
                    "elevation_m": r.habitat.elevation_m,
                    "habitat": r.habitat.habitat,
                    "lst_c": tele.get("lst_by_site", {}).get(r.site, r.habitat.lst_c),
                    "ndvi": tele.get("ndvi_by_site", {}).get(r.site, r.habitat.ndvi),
                    "evi": tele.get("evi_by_site", {}).get(r.site, r.habitat.evi),
                }
        return HabitatSitesResponse(
            can_detect_animals=False,
            sites=[HabitatSiteInfo(**v) for v in sorted(by_site.values(), key=lambda x: x["site"])],
        )

    @router.get("/api/whatif/{obs_id}", response_model=WhatIfResponse)
    def whatif(obs_id: Annotated[str, PathParam(pattern=ID_REGEX)], drop: ModalityLiteral = "audio") -> WhatIfResponse:
        items = load_predictions_fn()
        rec = next((r for r in items if r.obs_id == obs_id), None)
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

        os_raw = read_json_fn(outputs_dir / "openset_eval.json", {})
        os_blk = os_raw.get("openset") or {}
        th_key = "vision" if kept_modality == "image" else "audio"
        th = float((os_blk.get(th_key) or {}).get("calib_threshold") or cfg.openset.fallback_novelty_threshold)
        band = float(cfg.openset.novelty_band)
        top = remaining.top_species[0] if remaining.top_species else None

        new_state: StateLiteral
        if remaining.is_noise or not remaining.bio_gate_passed:
            new_state = "noise"
            species = None
            conf = remaining.p_noise
        elif remaining.novelty > th + band:
            new_state = "potential_unknown"
            species = None
            conf = min(0.99, max(0.50, 0.50 + 0.50 * (remaining.novelty - th)))
        elif remaining.novelty >= th - band or top is None:
            new_state = "ambiguous"
            species = top.species if top else None
            conf = (top.prob if top else 0.0) * cfg.fusion.single_modality_conf_scale
        else:
            new_state, species = "known", top.species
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
                threshold_applied=th,
                band=band,
                scoring_methods_used=rec.fusion.openset_scores.scoring_methods_used,
            ),
            note=f"Recomputed single-modality ({kept_modality}) fusion after dropping {drop}.",
        )

    return router
