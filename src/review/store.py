"""Immutable prediction audit trail (JSONL) and separate append-only human review log."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.config_loader import AppConfig
from src.schemas import (
    ObservationHistoryResponse,
    ObservationPrediction,
    ReviewActionLiteral,
    ReviewActionRecord,
    ReviewQueueItem,
    ReviewQueueResponse,
    ReviewRequest,
    ReviewStatus,
    ReviewStatusLiteral,
)

AUDIT_TRAIL_REL = "outputs/audit_trail.jsonl"
REVIEWS_STORE_REL = "outputs/reviews_store.jsonl"
_STORE_LOCK = threading.Lock()
EPHEMERAL_STORAGE_WARNING = (
    "Render free-tier disk storage is ephemeral and resets on restart/redeploy; "
    "use GET /api/reviews/export to download human reviews locally."
)

_ACTION_TO_STATUS: dict[ReviewActionLiteral, ReviewStatusLiteral] = {
    "confirm": "confirmed",
    "reject": "flagged_noise",
    "correct_species": "reassigned",
    "mark_uncertain": "unreviewed",
    "annotate_event_interval": "confirmed",
    "review_cluster": "novel_candidate",
}

_STATUS_TO_ACTION: dict[ReviewStatusLiteral, ReviewActionLiteral] = {
    "confirmed": "confirm",
    "flagged_noise": "reject",
    "reassigned": "correct_species",
    "unreviewed": "mark_uncertain",
    "novel_candidate": "review_cluster",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with _STORE_LOCK:
        if not path.exists():
            return []
        text = path.read_text(encoding="utf-8")
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    line = json.dumps(row) + "\n"
    with _STORE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


def _build_manifest_lookup(cfg: AppConfig, root: Path) -> dict[str, dict[str, Any]]:
    man_p = cfg.paths.resolve(cfg.paths.manifest_parquet, root=root)
    if not man_p.exists():
        return {}
    df = pd.read_parquet(man_p)
    out: dict[str, dict[str, Any]] = {}
    for _, r in df.iterrows():
        oid = str(r.get("obs_id") or "")
        if not oid:
            continue
        out[oid] = {
            "content_hash": str(r.get("content_hash") or ""),
            "source_dataset": str(r.get("source_dataset") or ""),
            "file_path": str(r.get("file_path") or ""),
        }
    return out


def _build_registry_lookup(cfg: AppConfig, root: Path) -> dict[str, str]:
    reg_p = cfg.paths.resolve(cfg.twist.paths.registry_json, root=root)
    if not reg_p.exists():
        return {}
    try:
        reg = json.loads(reg_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    out: dict[str, str] = {}
    for e in reg.get("entries") or []:
        uid = str(e.get("unknown_id") or "")
        for oid in e.get("member_obs_ids") or []:
            out[str(oid)] = uid
    return out


def append_audit_trail(
    cfg: AppConfig,
    root: Path,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Append immutable AI prediction audit entries to outputs/audit_trail.jsonl without overwriting history."""
    audit_path = root / AUDIT_TRAIL_REL
    preds_path = cfg.paths.resolve(cfg.paths.predictions_json, root=root)
    if not preds_path.exists():
        return {"appended": 0, "total_entries": len(_read_jsonl(audit_path)), "audit_path": str(audit_path)}

    preds = json.loads(preds_path.read_text(encoding="utf-8"))
    man_map = _build_manifest_lookup(cfg, root)
    reg_map = _build_registry_lookup(cfg, root)

    os_eval_p = cfg.paths.resolve(cfg.paths.outputs_dir, root=root) / "openset_eval.json"
    os_eval = json.loads(os_eval_p.read_text(encoding="utf-8")) if os_eval_p.exists() else {}
    os_blk = os_eval.get("openset") or {}
    aud_th = (os_blk.get("audio") or {}).get("calib_threshold")
    vis_th = (os_blk.get("vision") or {}).get("calib_threshold")

    existing_rows = _read_jsonl(audit_path)
    seen_sigs = {str(r.get("decision_sig") or "") for r in existing_rows}

    now_iso = datetime.now(UTC).isoformat(timespec="seconds")
    effective_run_id = run_id or f"audit_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"

    entries_to_append: list[dict[str, Any]] = []
    for rec in preds:
        oid = str(rec["obs_id"])
        aud = rec.get("audio") or {}
        img = rec.get("image") or {}
        fus = rec.get("fusion") or {}
        os_sc = fus.get("openset_scores") or {}
        cl = rec.get("cluster") or {}
        mm = rec.get("missing_modality_flags") or {}
        m_info = man_map.get(oid, {})

        avail = list(fus.get("modalities_used") or [])
        reg_id = reg_map.get(oid)

        sig_payload = {
            "obs_id": oid,
            "state": rec.get("state"),
            "species": rec.get("species"),
            "confidence": rec.get("confidence"),
            "novelty_fused": os_sc.get("novelty_fused"),
            "cluster_id": rec.get("cluster_id"),
            "registry_id": reg_id,
            "association_type": fus.get("association_type"),
            "n_events": len(aud.get("events") or []),
        }
        decision_sig = hashlib.sha256(json.dumps(sig_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        if decision_sig in seen_sigs:
            continue
        seen_sigs.add(decision_sig)

        entries_to_append.append(
            {
                "record_type": "ai_prediction",
                "event_id": f"aud_{decision_sig}",
                "decision_sig": decision_sig,
                "run_id": effective_run_id,
                "recorded_at": now_iso,
                "obs_id": oid,
                "file_hashes": {
                    "primary_content_hash": m_info.get("content_hash") or None,
                    "audio_file": aud.get("file"),
                    "image_file": img.get("file"),
                },
                "sources": {
                    "source_dataset": m_info.get("source_dataset") or None,
                    "manifest_file_path": m_info.get("file_path") or None,
                    "pair_note": rec.get("pair_note"),
                    "site": rec.get("site"),
                    "device": rec.get("device"),
                },
                "models_and_versions": {
                    "project_version": cfg.project.version,
                    "audio_primary": cfg.audio.primary.backend,
                    "audio_clap_model": cfg.audio.primary.clap_model_id,
                    "audio_gate": "birdnet_3_0_onnx",
                    "vision_detector": f"{cfg.vision.detector.backend}:{cfg.vision.detector.model_variant}",
                    "vision_encoder": f"{cfg.vision.encoder.backend}({cfg.vision.encoder.crop_mode})",
                },
                "preprocessing_params": {
                    "audio_sr_hz": cfg.audio.primary.sample_rate,
                    "audio_window_s": cfg.audio.primary.window_s,
                    "audio_hop_s": cfg.audio.primary.hop_s,
                    "highpass_hz": cfg.audio.preprocessing.highpass_hz,
                    "denoise_enabled": cfg.audio.preprocessing.denoise_enabled,
                    "vision_input_size": cfg.vision.encoder.input_size,
                    "vision_crop_mode": cfg.vision.encoder.crop_mode,
                },
                "scores_and_thresholds": {
                    "confidence": rec.get("confidence"),
                    "audio_top_species": aud.get("top_species") or [],
                    "vision_top_species": img.get("top_species") or [],
                    "audio_novelty_threshold": aud_th,
                    "vision_novelty_threshold": vis_th,
                    "novelty_band": cfg.openset.novelty_band,
                    "events_count": len(aud.get("events") or []),
                },
                "gate_result": {
                    "audio_bio_gate_passed": aud.get("bio_gate_passed"),
                    "audio_is_noise": aud.get("is_noise"),
                    "audio_quality": aud.get("quality"),
                    "vision_bio_gate_passed": img.get("bio_gate_passed"),
                    "vision_detector_category": img.get("detector_category"),
                    "vision_quality": img.get("quality"),
                },
                "openset_scores": os_sc,
                "modalities": {
                    "available": avail,
                    "missing_flags": mm,
                    "association_type": fus.get("association_type"),
                    "conflict": fus.get("conflict"),
                },
                "final_decision": {
                    "state": rec.get("state"),
                    "species": rec.get("species"),
                    "candidate": fus.get("candidate"),
                    "confidence": rec.get("confidence"),
                    "explanation": rec.get("explanation"),
                },
                "cluster_membership": {
                    "cluster_id": rec.get("cluster_id") or cl.get("cluster_id"),
                    "modality_space": cl.get("modality_space"),
                    "size": cl.get("size"),
                    "artefact_flag": cl.get("artefact_flag"),
                },
                "registry_id": reg_id,
                "priority_breakdown": {
                    "investigation_priority": rec.get("investigation_priority"),
                    **(rec.get("priority_breakdown") or {}),
                },
            }
        )

    appended = 0
    if entries_to_append:
        with _STORE_LOCK:
            existing_now = set()
            if audit_path.exists():
                for line in audit_path.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if s:
                        with contextlib.suppress(json.JSONDecodeError):
                            existing_now.add(str(json.loads(s).get("decision_sig") or ""))
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            with open(audit_path, "a", encoding="utf-8") as f:
                for entry in entries_to_append:
                    if entry["decision_sig"] in existing_now:
                        continue
                    existing_now.add(entry["decision_sig"])
                    f.write(json.dumps(entry) + "\n")
                    appended += 1
                f.flush()

    return {
        "appended": appended,
        "total_entries": len(existing_rows) + appended,
        "audit_path": str(audit_path),
    }


def _normalize_review_action(req: ReviewRequest) -> tuple[ReviewActionLiteral, ReviewStatusLiteral]:
    if req.action is not None:
        action = req.action
        status = req.status or _ACTION_TO_STATUS[action]
        return action, status
    status = req.status or "confirmed"
    return _STATUS_TO_ACTION[status], status


def append_review_action(
    *,
    obs: ObservationPrediction,
    req: ReviewRequest,
    root: Path,
) -> tuple[ReviewActionRecord, ReviewStatus]:
    """Append human review action separately without touching original AI outputs."""
    action, mapped_status = _normalize_review_action(req)
    corrected_sp = req.corrected_species or req.reviewer_species
    reason = req.reason if req.reason is not None else (req.notes or "")
    now_iso = datetime.now(UTC).isoformat(timespec="seconds")

    rec = ReviewActionRecord(
        review_id=f"rev_{uuid.uuid4().hex[:10]}",
        obs_id=obs.obs_id,
        action=action,
        mapped_status=mapped_status,
        reviewer=req.reviewer or "ecologist",
        timestamp=now_iso,
        reason=reason,
        corrected_species=corrected_sp,
        event_interval=req.event_interval,
        cluster_id=req.cluster_id or obs.cluster_id,
        cluster_verdict=req.cluster_verdict,
        ai_state_snapshot=obs.state,
        ai_species_snapshot=obs.species,
    )
    store_path = root / REVIEWS_STORE_REL
    _append_jsonl(store_path, rec.model_dump())

    status_obj = ReviewStatus(
        status=mapped_status,
        reviewer_species=corrected_sp,
        notes=reason or None,
        updated_at=now_iso,
    )
    return rec, status_obj


def load_review_actions(root: Path, obs_id: str | None = None) -> list[ReviewActionRecord]:
    rows = _read_jsonl(root / REVIEWS_STORE_REL)
    out: list[ReviewActionRecord] = []
    for r in rows:
        if obs_id is not None and str(r.get("obs_id")) != obs_id:
            continue
        try:
            out.append(ReviewActionRecord.model_validate(r))
        except ValueError:
            continue
    return out


def load_latest_review_statuses(root: Path, legacy_reviews_path: Path | None = None) -> dict[str, ReviewStatus]:
    statuses: dict[str, ReviewStatus] = {}
    if legacy_reviews_path is not None and legacy_reviews_path.exists():
        try:
            raw = json.loads(legacy_reviews_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for oid, val in raw.items():
                    statuses[str(oid)] = ReviewStatus.model_validate(val)
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    for act in load_review_actions(root):
        statuses[act.obs_id] = ReviewStatus(
            status=act.mapped_status,
            reviewer_species=act.corrected_species,
            notes=act.reason or None,
            updated_at=act.timestamp,
        )
    return statuses


def get_observation_history(
    *,
    obs: ObservationPrediction,
    cfg: AppConfig,
    root: Path,
) -> ObservationHistoryResponse:
    """Return original AI output alongside immutable audit trail, reassessments, and human reviews."""
    audit_rows = [r for r in _read_jsonl(root / AUDIT_TRAIL_REL) if str(r.get("obs_id")) == obs.obs_id]
    reassess_p = cfg.paths.resolve(cfg.twist.paths.reassessment_history_jsonl, root=root)
    reassess_rows = [r for r in _read_jsonl(reassess_p) if str(r.get("obs_id")) == obs.obs_id]
    reviews = load_review_actions(root, obs_id=obs.obs_id)

    orig_dict = obs.model_dump()
    orig_dict["review_status"] = None  # Pure un-overwritten AI output snapshot
    return ObservationHistoryResponse(
        obs_id=obs.obs_id,
        original_ai_output=orig_dict,
        audit_trail=audit_rows,
        reassessments=reassess_rows,
        human_reviews=reviews,
        ai_output_mutated=False,
    )


def get_review_queue(
    *,
    predictions: list[ObservationPrediction],
    cfg: AppConfig,
    root: Path,
    limit: int = 50,
    offset: int = 0,
    include_reviewed: bool = True,
    state: str | None = None,
    include_artefacts: bool = True,
) -> ReviewQueueResponse:
    reg_map = _build_registry_lookup(cfg, root)
    all_actions = load_review_actions(root)
    by_obs: dict[str, list[ReviewActionRecord]] = {}
    for a in all_actions:
        by_obs.setdefault(a.obs_id, []).append(a)

    if state is not None:
        candidates = [p for p in predictions if p.state == state]
    else:
        candidates = [p for p in predictions if p.state in {"potential_unknown", "ambiguous"}]

    if not include_artefacts:
        candidates = [p for p in candidates if not p.cluster.artefact_flag]

    candidates.sort(key=lambda r: float(r.investigation_priority), reverse=True)
    unreviewed_cnt = sum(1 for c in candidates if c.obs_id not in by_obs)

    if not include_reviewed:
        candidates = [c for c in candidates if c.obs_id not in by_obs]

    page = candidates[offset : offset + limit]
    items = [
        ReviewQueueItem(
            obs_id=p.obs_id,
            state=p.state,
            species=p.species,
            candidate=p.fusion.candidate,
            confidence=p.confidence,
            investigation_priority=p.investigation_priority,
            cluster_id=p.cluster_id,
            artefact_flag=bool(p.cluster.artefact_flag),
            registry_id=reg_map.get(p.obs_id),
            site=p.site,
            timestamp=p.timestamp,
            association_type=p.fusion.association_type,
            explanation=p.explanation,
            review_count=len(by_obs.get(p.obs_id, [])),
            latest_review=by_obs[p.obs_id][-1] if p.obs_id in by_obs else None,
        )
        for p in page
    ]
    return ReviewQueueResponse(
        total_candidates=len(candidates),
        unreviewed_count=unreviewed_cnt,
        ephemeral_storage_note=EPHEMERAL_STORAGE_WARNING,
        items=items,
    )


def export_reviews_payload(root: Path, fmt: str = "json") -> tuple[str, str, str]:
    """Serialize separate human reviews store as downloadable JSON, JSONL, or CSV."""
    actions = load_review_actions(root)
    f_norm = fmt.strip().lower()
    if f_norm == "jsonl":
        body = "\n".join(json.dumps(a.model_dump()) for a in actions) + ("\n" if actions else "")
        return body, "application/x-ndjson", "beyond_canopy_reviews.jsonl"
    if f_norm == "csv":
        buf = io.StringIO()
        cols = [
            "review_id",
            "obs_id",
            "action",
            "mapped_status",
            "reviewer",
            "timestamp",
            "reason",
            "corrected_species",
            "cluster_id",
            "cluster_verdict",
            "event_interval_json",
            "ai_state_snapshot",
            "ai_species_snapshot",
        ]
        writer = csv.DictWriter(buf, fieldnames=cols)
        writer.writeheader()
        for a in actions:
            writer.writerow(
                {
                    "review_id": a.review_id,
                    "obs_id": a.obs_id,
                    "action": a.action,
                    "mapped_status": a.mapped_status,
                    "reviewer": a.reviewer,
                    "timestamp": a.timestamp,
                    "reason": a.reason,
                    "corrected_species": a.corrected_species or "",
                    "cluster_id": a.cluster_id or "",
                    "cluster_verdict": a.cluster_verdict or "",
                    "event_interval_json": json.dumps(a.event_interval.model_dump()) if a.event_interval else "",
                    "ai_state_snapshot": a.ai_state_snapshot or "",
                    "ai_species_snapshot": a.ai_species_snapshot or "",
                }
            )
        return buf.getvalue(), "text/csv", "beyond_canopy_reviews.csv"

    payload = {
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "count": len(actions),
        "ephemeral_storage_warning": EPHEMERAL_STORAGE_WARNING,
        "reviews": [a.model_dump() for a in actions],
    }
    return json.dumps(payload, indent=2), "application/json", "beyond_canopy_reviews.json"


if __name__ == "__main__":
    import argparse

    from src.config_loader import load_config

    parser = argparse.ArgumentParser(description="Append current AI predictions into immutable audit_trail.jsonl")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    root_dir = Path(__file__).resolve().parents[2]
    res = append_audit_trail(load_config(root_dir / args.config), root=root_dir)
    print(json.dumps(res, indent=2))
