"""Deterministic, template-based evidence lists and 2-3 sentence summaries grounded strictly in numbers."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from src.config_loader import AppConfig
from src.schemas import EvidenceItem


def build_deterministic_evidence(
    rec: dict[str, Any],
    *,
    nearest_known_ref: dict[str, Any] | None = None,
) -> list[EvidenceItem]:
    """Build structured for/against evidence entries where every claim cites an exact backing number."""
    evidence: list[EvidenceItem] = []
    fusion = rec.get("fusion") or {}
    os_scores = fusion.get("openset_scores") or {}
    audio = rec.get("audio")
    image = rec.get("image")
    habitat = rec.get("habitat") or {}
    cluster = rec.get("cluster") or {}

    nov = float(os_scores.get("novelty_fused", 0.0))
    th = float(os_scores.get("threshold_applied", 1.0))
    band = float(os_scores.get("band", 0.15))
    methods = ", ".join(os_scores.get("scoring_methods_used") or ["openset"])

    # 1. For/against open-set familiarity evidence
    if nov > th + band:
        stance = "FOR potential_unknown"
        cmp_word = "exceeds"
    elif nov >= th - band:
        stance = "BORDERLINE ambiguous"
        cmp_word = "sits within the +/-band of"
    else:
        stance = "AGAINST unknown (supports known)"
        cmp_word = "is below"

    ev_mod = "audio" if (audio and not image) else ("image" if (image and not audio) else "fusion")
    evidence.append(
        EvidenceItem(
            kind="acoustic_feature" if ev_mod == "audio" else "detector_crop",
            modality=ev_mod,  # type: ignore[arg-type]
            summary=f"[{stance}] Rank-averaged novelty ({methods}) = {nov:.3f} {cmp_word} calib threshold {th:.3f} (band +/-{band:.2f}).",
            label=fusion.get("candidate") or fusion.get("species"),
            score=round(nov, 4),
        )
    )

    # 2. Biological gate & quality evidence per modality
    if audio:
        a_top = (audio.get("top_species") or [{}])[0]
        bn_hints = audio.get("birdnet_top_hints") or []
        gate_word = "passed" if audio.get("bio_gate_passed") else "failed"
        stance_a = "FOR animal vocalization" if audio.get("bio_gate_passed") else "FOR noise/non-bio"
        evidence.append(
            EvidenceItem(
                kind="acoustic_feature",
                modality="audio",
                summary=f"[{stance_a}] Audio gate {gate_word}: p_noise={audio['p_noise']:.2f}, quality={audio['quality']:.2f}, wind_burst={audio['wind_burst_score']:.2f}, duration={audio['duration_s']:.1f}s ({audio['windows']} windows).",
                label=a_top.get("species"),
                score=float(a_top.get("prob", 0.0)),
                media_url=audio.get("spectrogram_url"),
            )
        )
        if bn_hints:
            evidence.append(
                EvidenceItem(
                    kind="foundation_hint",
                    modality="audio",
                    summary=f"[Context hint] BirdNET 3.0 top hit: {bn_hints[0]['label']} (score={bn_hints[0]['score']:.3f}).",
                    label=str(bn_hints[0]["label"]),
                    score=float(bn_hints[0]["score"]),
                    media_url=audio.get("spectrogram_url"),
                )
            )

    if image:
        v_top = (image.get("top_species") or [{}])[0]
        stance_v = "FOR animal frame" if image.get("animal_found") else "AGAINST animal detection"
        evidence.append(
            EvidenceItem(
                kind="detector_crop",
                modality="image",
                summary=f"[{stance_v}] MegaDetector='{image['detector_category']}' (conf={image['detector_confidence']:.2f}), blur_var={image['blur_var']:.1f}, brightness={image['brightness']:.2f}, quality={image['quality']:.2f}.",
                label=v_top.get("species"),
                score=float(v_top.get("prob", image["detector_confidence"])),
                media_url=image.get("crop_url"),
            )
        )

    # 3. Nearest known species reference
    ref = nearest_known_ref
    if ref is None:
        # Preserve nearest_reference already computed in Stage 4 if present
        for old_ev in rec.get("evidence") or []:
            if isinstance(old_ev, dict) and old_ev.get("kind") == "nearest_reference":
                ref = old_ev
                break
    if ref:
        evidence.append(
            EvidenceItem(
                kind="nearest_reference",
                modality="audio" if (audio and ref.get("modality") != "image") else "image",
                summary=f"[Nearest known neighbor] '{ref.get('label')}' cosine distance={float(ref.get('distance', 0.0)):.4f} (ref_obs_id={ref.get('ref_obs_id')}).",
                label=ref.get("label"),
                distance=float(ref.get("distance", 0.0)),
                ref_obs_id=ref.get("ref_obs_id"),
            )
        )

    # 4. Modality agreement / conflict evidence
    if fusion.get("conflict") and fusion.get("conflict_detail"):
        evidence.append(
            EvidenceItem(
                kind="conflict_alert",
                modality="fusion",
                summary=f"[AGAINST single known label] {fusion['conflict_detail']} confidence={float(fusion.get('confidence', 0.0)):.2f}.",
                label=fusion.get("candidate"),
                score=float(fusion.get("confidence", 0.0)),
            )
        )

    # 5. Ecological plausibility evidence (with thermal guardrail)
    if habitat:
        evidence.append(
            EvidenceItem(
                kind="habitat_prior",
                modality="habitat",
                summary=f"[Habitat context] {habitat.get('habitat')} ({float(habitat.get('elevation_m', 0)):.0f}m, {habitat.get('season')}): plausibility={float(habitat.get('plausibility', 0)):.2f}, eco_anomaly={float(habitat.get('eco_anomaly', 0)):.2f}, NDVI={float(habitat.get('ndvi', 0)):.2f}, temp={float(habitat.get('lst_c', 0)):.1f}C.",
                label=fusion.get("candidate") or fusion.get("species"),
                score=float(habitat.get("plausibility", 0.0)),
            )
        )

    # 6. Cluster & artefact evidence
    if cluster and cluster.get("cluster_id"):
        if cluster.get("artefact_flag"):
            reasons_txt = "; ".join(cluster.get("reasons") or [])
            evidence.append(
                EvidenceItem(
                    kind="artefact_alert",
                    modality=cluster.get("modality_space") or ev_mod,  # type: ignore[arg-type]
                    summary=f"[AGAINST biological novelty] Cluster {cluster['cluster_id']} (size={cluster.get('size', 0)}) flagged as setup artefact: {reasons_txt}.",
                    label=str(cluster["cluster_id"]),
                    score=float(cluster.get("size", 0)),
                )
            )
        else:
            evidence.append(
                EvidenceItem(
                    kind="nearest_reference",
                    modality=cluster.get("modality_space") or ev_mod,  # type: ignore[arg-type]
                    summary=f"[FOR recurring unknown pattern] Member of cluster {cluster['cluster_id']} (size={cluster.get('size', 0)}, space={cluster.get('modality_space')}).",
                    label=str(cluster["cluster_id"]),
                    score=float(cluster.get("size", 0)),
                )
            )

    return evidence


def build_plain_language_summary(
    rec: dict[str, Any],
    evidence: list[EvidenceItem],
) -> str:
    """Deterministic 2-3 sentence summary using strictly verified numeric fields from rec."""
    state = str(rec.get("state") or "ambiguous")
    fusion = rec.get("fusion") or {}
    os_scores = fusion.get("openset_scores") or {}
    habitat = rec.get("habitat") or {}
    cluster = rec.get("cluster") or {}
    used = fusion.get("modalities_used") or []
    conf = float(rec.get("confidence", 0.0))
    nov = float(os_scores.get("novelty_fused", 0.0))
    th = float(os_scores.get("threshold_applied", 1.0))

    # Sentence 1: Decision + numeric backing
    if state == "known":
        sp = fusion.get("species") or rec.get("species") or "known_class"
        s1 = (
            f"Observation {rec['obs_id']} is classified as known '{sp}' (confidence={conf:.2f}, "
            f"novelty={nov:.2f} < threshold {th:.2f}, modalities={','.join(used) or 'none'})."
        )
    elif state == "potential_unknown":
        cand = fusion.get("candidate") or "nearest_known"
        s1 = (
            f"Observation {rec['obs_id']} is flagged potential_unknown (novelty={nov:.2f} > threshold {th:.2f}, "
            f"closest known='{cand}', priority={float(rec.get('investigation_priority', 0)):.2f})."
        )
    elif state == "noise":
        s1 = (
            f"Observation {rec['obs_id']} is filtered as noise/non-biological "
            f"(confidence={conf:.2f}, biological gate not passed)."
        )
    else:
        reason = fusion.get("conflict_detail") or f"novelty={nov:.2f} near threshold {th:.2f} or weak detection"
        s1 = f"Observation {rec['obs_id']} is marked ambiguous for review ({reason}; confidence={conf:.2f})."

    # Sentence 2: Nearest neighbor / cluster / artefact
    nn_ev = next((e for e in evidence if e.kind == "nearest_reference" and e.distance is not None), None)
    nn_txt = f"Nearest training neighbor is '{nn_ev.label}' (cosine distance={nn_ev.distance:.3f})." if nn_ev else ""
    cl_txt = ""
    if cluster.get("cluster_id"):
        cl_txt = f"Assigned to cluster {cluster['cluster_id']} (n={cluster.get('size', 0)}, artefact_flag={cluster.get('artefact_flag')})."
    s2 = (
        " ".join(x for x in (nn_txt, cl_txt) if x)
        or f"Priority score is {float(rec.get('investigation_priority', 0)):.2f}."
    )

    # Sentence 3: Grounded habitat context + thermal guardrail
    s3 = (
        f"Site {rec.get('site')} ({habitat.get('habitat', 'unknown')}, {float(habitat.get('elevation_m', 0)):.0f}m) "
        f"has plausibility={float(habitat.get('plausibility', 0)):.2f}, NDVI={float(habitat.get('ndvi', 0)):.2f}, "
        f"temp={float(habitat.get('lst_c', 0)):.1f}C (habitat context only, does not detect animals)."
    )
    return f"{s1} {s2} {s3}"


def export_for_adaption_audit(
    predictions: list[dict[str, Any]],
    cfg: AppConfig,
    root: Path,
) -> Path:
    """Export deterministic explanation pairs to CSV so src.adaption.audit_explanations can score them."""
    out_csv = cfg.paths.resolve(cfg.paths.outputs_dir, root=root) / "explanations_audit_input.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["obs_id", "state", "site", "habitat", "species", "explanation"],
        )
        writer.writeheader()
        for r in predictions:
            writer.writerow(
                {
                    "obs_id": r["obs_id"],
                    "state": r["state"],
                    "site": r["site"],
                    "habitat": (r.get("habitat") or {}).get("habitat", ""),
                    "species": r.get("species") or "",
                    "explanation": r["explanation"],
                }
            )
    return out_csv
