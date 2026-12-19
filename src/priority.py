"""Transparent investigation priority score."""

from __future__ import annotations


def score(rec: dict, cluster_size: int = 1) -> float:
    state = rec["fusion"]["state"]
    novelty = float(rec.get("novelty", 0.0))
    novelty_norm = max(0.0, min(1.0, (novelty + 1.0) / 3.0))
    cluster_support = min(1.0, cluster_size / 8.0) if state in {"NOVEL", "AMBIGUOUS"} else 0.15
    quality = float(rec.get("quality", 0.5))
    eco = float(rec.get("eco_anomaly", 0.0))
    used = rec["fusion"].get("modalities_used") or []
    agreement = 1.0 if len(used) == 2 and not rec["fusion"].get("conflict") else 0.35
    rarity = 0.7 if state == "NOVEL" else 0.3
    value = (
        0.30 * novelty_norm
        + 0.20 * cluster_support
        + 0.15 * quality
        + 0.15 * eco
        + 0.10 * agreement
        + 0.10 * rarity
    )
    if rec.get("cluster", {}).get("artefact_flag"):
        value *= 0.3
    if state == "NOISE":
        value *= 0.15
    if state == "KNOWN":
        value *= 0.35
    return round(float(value), 4)
