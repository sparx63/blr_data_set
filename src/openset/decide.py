"""Two-stage open-set decision logic: Stage 1 biological gate -> Stage 2 known | potential_unknown | ambiguous."""

from __future__ import annotations

from dataclasses import dataclass

from src.config_loader import AppConfig
from src.schemas import StateLiteral


@dataclass
class DecisionOutcome:
    state: StateLiteral
    species: str | None
    candidate: str | None
    confidence: float
    reason: str


def two_stage_decision(
    *,
    modality: str,
    p_biological: float,
    bio_gate_passed: bool,
    is_noise_flag: bool,
    quality: float,
    top_species: str | None,
    top_prob: float,
    novelty_fused: float,
    threshold: float,
    cfg: AppConfig,
    untrusted_empty: bool = False,
    borderline_detector: bool = False,
    conflict: bool = False,
) -> DecisionOutcome:
    """Two-stage decision:
    1) Biological gate -> noise (or ambiguous if untrusted empty / borderline).
    2) Open-set score + quality/confidence/conflict -> known | potential_unknown | ambiguous.
    Never force an unfamiliar observation into a known species.
    """
    gcfg = cfg.gates
    fcfg = cfg.fusion
    band = float(cfg.openset.novelty_band)

    # Stage 1: Biological / detector gate
    if untrusted_empty or borderline_detector:
        return DecisionOutcome(
            state="ambiguous",
            species=None,
            candidate=top_species,
            confidence=round(min(0.49, float(top_prob)), 4),
            reason="untrusted_empty_or_borderline_detection",
        )

    if modality == "audio":
        if is_noise_flag or p_biological < float(gcfg.audio_borderline_min):
            return DecisionOutcome(
                state="noise",
                species=None,
                candidate=None,
                confidence=round(float(max(0.0, min(1.0, 1.0 - p_biological))), 4),
                reason="stage1_audio_non_biological_noise",
            )
        if not bio_gate_passed:
            return DecisionOutcome(
                state="ambiguous",
                species=None,
                candidate=top_species,
                confidence=round(float(min(0.55, p_biological)), 4),
                reason="stage1_audio_borderline_biological",
            )
    else:
        if is_noise_flag or not bio_gate_passed:
            return DecisionOutcome(
                state="noise",
                species=None,
                candidate=None,
                confidence=round(float(max(0.0, min(1.0, 1.0 - p_biological))), 4),
                reason="stage1_vision_non_biological_noise",
            )

    # Stage 2: Conflict / Quality / Open-Set decision
    if conflict:
        return DecisionOutcome(
            state="ambiguous",
            species=None,
            candidate=top_species,
            confidence=round(float(min(0.5, top_prob)), 4),
            reason="cross_modal_conflict",
        )

    if float(novelty_fused) > float(threshold) + band:
        unk_conf = min(0.99, max(0.50, 0.50 + 0.50 * (float(novelty_fused) - float(threshold))))
        return DecisionOutcome(
            state="potential_unknown",
            species=None,
            candidate=top_species,
            confidence=round(float(unk_conf), 4),
            reason="openset_novelty_above_threshold_plus_band",
        )

    q_floor = float(fcfg.audio_min_quality_floor) if modality == "audio" else float(fcfg.min_quality_floor)
    if (
        float(novelty_fused) >= float(threshold) - band
        or float(quality) < q_floor
        or float(top_prob) < float(fcfg.conflict_conf_threshold)
        or top_species is None
    ):
        return DecisionOutcome(
            state="ambiguous",
            species=None,
            candidate=top_species,
            confidence=round(float(max(0.0, min(1.0, top_prob))), 4),
            reason="boundary_low_quality_or_low_confidence",
        )

    return DecisionOutcome(
        state="known",
        species=top_species,
        candidate=top_species,
        confidence=round(float(max(0.0, min(1.0, top_prob))), 4),
        reason="known_confident_in_distribution",
    )
