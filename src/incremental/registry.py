"""Persistent unknown-pattern registry built from discovery clusters with config-driven promotion."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.config_loader import AppConfig


def _l2(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return (arr / max(n, 1e-8)).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-8)).astype(np.float32)


def _registry_id(cluster_id: str, modality_space: str, idx: int) -> str:
    tag = "AUD" if modality_space == "audio" else "IMG"
    digits = "".join(ch for ch in str(cluster_id) if ch.isdigit())
    num = int(digits) + 1 if digits else idx
    return f"UNKNOWN-{tag}-{num:02d}"


def build_or_update_registry(
    *,
    clusters_json: dict[str, Any],
    predictions_by_id: dict[str, dict[str, Any]],
    emb_by_obs_and_mod: dict[tuple[str, str], np.ndarray],
    cfg: AppConfig,
    existing_registry_path: Path | None = None,
) -> dict[str, Any]:
    """Assemble and evaluate promotion eligibility for every discovered cluster candidate."""
    pcfg = cfg.twist.promotion
    prior_entries: dict[str, dict[str, Any]] = {}
    if existing_registry_path and existing_registry_path.exists():
        try:
            old = json.loads(existing_registry_path.read_text(encoding="utf-8"))
            for e in old.get("entries") or []:
                prior_entries[str(e.get("cluster_id") or e.get("unknown_id"))] = e
        except (OSError, json.JSONDecodeError):
            prior_entries = {}

    entries: list[dict[str, Any]] = []
    aud_idx, img_idx = 0, 0
    for cl in clusters_json.get("clusters") or []:
        cid = str(cl["cluster_id"])
        mod = str(cl.get("modality_space") or "audio")
        if mod == "audio":
            aud_idx += 1
            seq_idx = aud_idx
        else:
            img_idx += 1
            seq_idx = img_idx

        prev = prior_entries.get(cid)
        unk_id = str(prev["unknown_id"]) if prev else _registry_id(cid, mod, seq_idx)

        # Collect all member obs belonging to this cluster from predictions + cluster cards
        member_ids = [oid for oid, rec in predictions_by_id.items() if rec.get("cluster_id") == cid]
        for oid in cl.get("sample_obs_ids") or []:
            if oid not in member_ids:
                member_ids.append(oid)

        embs: list[np.ndarray] = []
        bio_flags: list[bool] = []
        qualities: list[float] = []
        for oid in member_ids:
            v = emb_by_obs_and_mod.get((oid, mod))
            if v is not None:
                embs.append(_l2(v))
            rec = predictions_by_id.get(oid)
            if rec:
                mblk = rec.get(mod) or {}
                if "bio_gate_passed" in mblk:
                    bio_flags.append(bool(mblk["bio_gate_passed"]))
                if mblk.get("quality") is not None:
                    qualities.append(float(mblk["quality"]))

        size = max(int(cl.get("size", 0) or 0), len(embs))
        coherence = float(cl.get("coherence") or 0.0)
        stability = float(cl.get("stability_ari") or 0.0)
        artefact = bool(cl.get("artefact_flag", False))
        bio_share = float(np.mean(bio_flags)) if bio_flags else 1.0
        mean_quality = float(np.mean(qualities)) if qualities else 0.5

        centroid: list[float] | None = None
        support_p10_cos = 0.0
        if embs:
            mat = np.stack(embs, axis=0)
            cvec = _l2(np.mean(mat, axis=0))
            centroid = [round(float(x), 6) for x in cvec.tolist()]
            sims = mat @ cvec
            support_p10_cos = float(np.quantile(sims, 0.10))

        reasons: list[str] = []
        if size < int(pcfg.min_recurrence):
            reasons.append(f"recurrence {size} < min_recurrence {pcfg.min_recurrence}")
        if coherence < float(pcfg.min_coherence):
            reasons.append(f"coherence {coherence:.3f} < min_coherence {pcfg.min_coherence:.3f}")
        if stability < float(pcfg.min_stability_ari):
            reasons.append(f"stability_ari {stability:.3f} < min_stability_ari {pcfg.min_stability_ari:.3f}")
        if bio_share < float(pcfg.min_bio_share):
            reasons.append(f"bio_share {bio_share:.2f} < min_bio_share {pcfg.min_bio_share:.2f}")
        if bool(pcfg.require_no_artefact) and artefact:
            reasons.append("artefact_flag=True")

        eligible = (len(reasons) == 0) and (centroid is not None)
        entries.append(
            {
                "unknown_id": unk_id,
                "cluster_id": cid,
                "modality": mod,
                "status": "candidate",  # updated to 'promoted' in promote step up to max_promoted_per_run
                "eligible_for_promotion": eligible,
                "eligibility_notes": reasons or ["meets all recurrence and reliability thresholds"],
                "recurrence": size,
                "coherence": round(coherence, 4),
                "stability_ari": round(stability, 4),
                "bio_share": round(bio_share, 4),
                "mean_quality": round(mean_quality, 4),
                "artefact_flag": artefact,
                "nearest_known_species": cl.get("nearest_known_species"),
                "nearest_known_distance": cl.get("nearest_known_distance"),
                "top_sites": list(cl.get("top_sites") or []),
                "habitats": list(cl.get("habitats") or []),
                "representative_obs_ids": list(cl.get("representative_obs_ids") or []),
                "member_obs_ids": member_ids,
                "support_p10_cosine": round(support_p10_cos, 4),
                "centroid": centroid,
                "is_confirmed_species": False,
                "discovery_note": "Potential discovery candidate pending expert verification; not a confirmed species.",
            }
        )

    # Sort highest reliability/recurrence first; promote top eligible up to config limit
    entries.sort(key=lambda e: (e["eligible_for_promotion"], e["recurrence"], e["coherence"]), reverse=True)
    promoted_cnt = 0
    for e in entries:
        if e["eligible_for_promotion"] and promoted_cnt < int(pcfg.max_promoted_per_run):
            e["status"] = "promoted"
            promoted_cnt += 1

    return {
        "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "promotion_thresholds": pcfg.model_dump(),
        "total_entries": len(entries),
        "promoted_count": promoted_cnt,
        "candidate_count": len(entries) - promoted_cnt,
        "entries": entries,
    }
