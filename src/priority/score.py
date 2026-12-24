"""Config-driven investigation priority scoring with full normalized breakdown and artefact demotion."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.config_loader import AppConfig
from src.schemas import PriorityBreakdown


def compute_priority_with_breakdown(
    rec: dict[str, Any],
    *,
    class_train_counts: dict[str, int] | None,
    cfg: AppConfig,
) -> tuple[float, PriorityBreakdown]:
    """Compute normalized [0, 1] investigation priority + full per-factor breakdown.

    Artefact-flagged items are demoted cleanly via penalties (never hidden).
    """
    state = str(rec.get("state") or "ambiguous")
    fusion = rec.get("fusion") or {}
    os_scores = fusion.get("openset_scores") or {}
    cluster = rec.get("cluster") or {}
    habitat = rec.get("habitat") or {}

    # 1. Novelty factor in [0, 1] relative to calibrated threshold
    nov = float(os_scores.get("novelty_fused", 0.0))
    th = float(os_scores.get("threshold_applied", cfg.openset.fallback_novelty_threshold))
    novelty_term = float(np.clip((nov - th + 1.0) / 2.2, 0.0, 1.0))

    # 2. Cluster support / coherence factor in [0, 1]
    c_size = int(cluster.get("size", 0) or 0)
    c_coh = float(cluster.get("coherence", 0.0) or 0.0)
    if state in {"potential_unknown", "ambiguous"} and c_size >= 2:
        size_norm = float(np.clip(c_size / 8.0, 0.0, 1.0))
        cluster_support_term = 0.6 * float(np.clip(c_coh, 0.0, 1.0)) + 0.4 * size_norm if c_coh > 0 else size_norm
    elif state in {"potential_unknown", "ambiguous"}:
        cluster_support_term = 0.25
    else:
        cluster_support_term = 0.10

    # 3. Recording / frame quality factor in [0, 1]
    q_vals: list[float] = []
    if rec.get("audio") and rec["audio"].get("quality") is not None:
        q_vals.append(float(rec["audio"]["quality"]))
    if rec.get("image") and rec["image"].get("quality") is not None:
        q_vals.append(float(rec["image"]["quality"]))
    quality_term = float(np.clip(np.mean(q_vals) if q_vals else 0.5, 0.0, 1.0))

    # 4. Ecological anomaly factor in [0, 1]
    eco_anomaly_term = float(np.clip(float(habitat.get("eco_anomaly", 0.0)), 0.0, 1.0))

    # 5. Modality agreement factor in [0, 1]
    used = fusion.get("modalities_used") or []
    if len(used) >= 2:
        agreement_term = 0.20 if fusion.get("conflict") else 1.0
    elif len(used) == 1:
        agreement_term = 0.60
    else:
        agreement_term = 0.25

    # 6. Rarity factor in [0, 1]
    cand = str(fusion.get("candidate") or fusion.get("species") or "").lower()
    if state == "potential_unknown":
        rarity_term = 1.0
    elif state == "noise":
        rarity_term = 0.05
    elif class_train_counts and cand in class_train_counts:
        max_cnt = max(1, max(class_train_counts.values()))
        rarity_term = float(np.clip(1.0 - (class_train_counts[cand] / float(max_cnt)) * 0.7, 0.2, 0.95))
    else:
        rarity_term = 0.50

    wcfg = cfg.priority.weights
    raw_weights = {
        "novelty": float(wcfg.novelty),
        "cluster_support": float(wcfg.cluster_support),
        "quality": float(wcfg.quality),
        "eco_anomaly": float(wcfg.eco_anomaly),
        "agreement": float(wcfg.agreement),
        "rarity": float(wcfg.rarity),
    }
    w_sum = max(1e-9, sum(raw_weights.values()))
    norm_w = {k: v / w_sum for k, v in raw_weights.items()}

    raw_score = (
        norm_w["novelty"] * novelty_term
        + norm_w["cluster_support"] * cluster_support_term
        + norm_w["quality"] * quality_term
        + norm_w["eco_anomaly"] * eco_anomaly_term
        + norm_w["agreement"] * agreement_term
        + norm_w["rarity"] * rarity_term
    )

    penalties_applied: list[str] = []
    pcfg = cfg.priority.penalties
    score = float(raw_score)
    if bool(cluster.get("artefact_flag")):
        score *= float(pcfg.artefact)
        penalties_applied.append("artefact_cluster_demoted")
    if state == "noise":
        score *= float(pcfg.noise)
        penalties_applied.append("noise_state_downweight")
    elif state == "known":
        score *= float(pcfg.known)
        penalties_applied.append("known_state_downweight")

    final_prio = round(float(np.clip(score, 0.0, 1.0)), 4)
    breakdown = PriorityBreakdown(
        novelty_term=round(novelty_term, 4),
        cluster_support_term=round(cluster_support_term, 4),
        quality_term=round(quality_term, 4),
        eco_anomaly_term=round(eco_anomaly_term, 4),
        agreement_term=round(agreement_term, 4),
        rarity_term=round(rarity_term, 4),
        penalties=penalties_applied,
    )
    return final_prio, breakdown
