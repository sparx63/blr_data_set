"""Pydantic v2 contract models for Beyond the Canopy v2 (API_CONTRACT.md)."""

from __future__ import annotations

import html
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ID_REGEX = r"^[A-Za-z0-9_.:-]{1,128}$"
_TAG_RE = re.compile(r"<[^>]+>")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_user_text(val: str | None) -> str | None:
    """Strip HTML tags and non-whitespace control characters from user-submitted strings."""
    if val is None:
        return None
    cleaned = _CTRL_RE.sub("", val)
    cleaned = _TAG_RE.sub("", cleaned)
    return html.unescape(cleaned).strip()


StateLiteral = Literal["known", "potential_unknown", "noise", "ambiguous"]
ModalityLiteral = Literal["audio", "image"]
InputModalityLiteral = Literal["audio", "image", "video", "both"]
EvidenceKindLiteral = Literal[
    "nearest_reference",
    "foundation_hint",
    "acoustic_feature",
    "detector_crop",
    "habitat_prior",
    "conflict_alert",
    "artefact_alert",
    "association_evidence",
]
AssociationTypeLiteral = Literal[
    "single_modality",
    "independent_same_habitat",
    "supporting_same_event",
    "contradictory_same_subject",
]
ReviewStatusLiteral = Literal[
    "unreviewed",
    "confirmed",
    "reassigned",
    "flagged_noise",
    "novel_candidate",
]
ReviewActionLiteral = Literal[
    "confirm",
    "reject",
    "correct_species",
    "mark_uncertain",
    "annotate_event_interval",
    "review_cluster",
]


class ObservationInput(BaseModel):
    obs_id: str
    timestamp: str
    site: str
    device: str
    lat: float
    lon: float
    elevation_m: float | None = None
    habitat: str | None = None
    month: int | None = Field(default=None, ge=1, le=12)
    audio_file: str = ""
    image_file: str = ""
    video_file: str = ""
    link_id: str | None = None
    modality: InputModalityLiteral | None = None
    split: Literal[
        "train",
        "cal_known",
        "val_known",
        "test_known",
        "test_unknown",
        "test_noise",
        "unlabeled",
    ] = "unlabeled"
    species: str | None = None
    is_noise: bool | None = None
    source: str | None = None
    pair_note: str | None = None


class MissingModalityFlags(BaseModel):
    audio_missing: bool
    image_missing: bool
    audio_unreadable: bool = False
    image_unreadable: bool = False
    video_missing: bool = True
    single_modality_fallback: bool


class SpeciesProb(BaseModel):
    species: str
    prob: float = Field(ge=0.0, le=1.0)


class FoundationHint(BaseModel):
    label: str
    score: float


class AudioEventInterval(BaseModel):
    event_id: str
    start_s: float = Field(ge=0.0)
    end_s: float = Field(ge=0.0)
    duration_s: float = Field(ge=0.0)
    label: str
    canonical_label: str
    confidence: float = Field(ge=0.0, le=1.0)
    peak_score: float = Field(ge=0.0, le=1.0)
    mean_quality: float = Field(ge=0.0, le=1.0)
    bio_gate_passed: bool
    mean_p_biological: float = Field(ge=0.0, le=1.0)
    window_count: int = Field(ge=1)
    window_indices: list[int] = Field(default_factory=list)
    evidence: str
    waveform_separation_claimed: Literal[False] = False


class AudioDetail(BaseModel):
    file: str
    sample_rate_hz: int = Field(gt=0)
    duration_s: float = Field(ge=0.0)
    windows: int = Field(ge=0)
    bio_gate_passed: bool
    is_noise: bool
    p_noise: float = Field(ge=0.0, le=1.0)
    noise_ratio: float = Field(ge=0.0, le=1.0)
    wind_burst_score: float = Field(ge=0.0, le=1.0)
    overlap_count: int = Field(ge=0)
    quality: float = Field(ge=0.0, le=1.0)
    novelty: float
    top_species: list[SpeciesProb] = Field(default_factory=list)
    birdnet_top_hints: list[FoundationHint] = Field(default_factory=list)
    events: list[AudioEventInterval] = Field(default_factory=list)
    spectrogram_url: str | None = None


class ImageDetail(BaseModel):
    file: str
    crop_url: str | None = None
    quality: float = Field(ge=0.0, le=1.0)
    blur_var: float = Field(ge=0.0)
    brightness: float = Field(ge=0.0, le=1.0)
    bio_gate_passed: bool
    animal_found: bool
    detector_category: Literal["animal", "person", "vehicle", "empty"]
    detector_confidence: float = Field(ge=0.0, le=1.0)
    bbox_xywh_norm: list[float] | None = Field(default=None, min_length=4, max_length=4)
    is_noise: bool
    p_noise: float = Field(ge=0.0, le=1.0)
    novelty: float
    top_species: list[SpeciesProb] = Field(default_factory=list)


class HabitatContext(BaseModel):
    habitat: str
    elevation_m: float
    lst_c: float
    ndvi: float
    evi: float | None = None
    season: str | None = None
    plausibility: float = Field(ge=0.0, le=1.0)
    eco_anomaly: float = Field(ge=0.0, le=1.0)
    source: str
    can_detect_animals: Literal[False] = False
    note: str


class OpenSetScores(BaseModel):
    novelty_fused: float
    threshold_applied: float
    band: float = Field(ge=0.0)
    scoring_methods_used: list[str] = Field(default_factory=list)
    msp_score: float | None = None
    energy_score: float | None = None
    knn_cosine_dist: float | None = None
    mahalanobis_dist: float | None = None
    embedder_disagreement: float | None = None


class FusionDetail(BaseModel):
    state: StateLiteral
    species: str | None = None
    candidate: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    modalities_used: list[ModalityLiteral] = Field(default_factory=list)
    association_type: AssociationTypeLiteral = "single_modality"
    association_reason: str | None = None
    associated_taxa: list[str] = Field(default_factory=list)
    missing_optional_modality_note: str | None = None
    conflict: bool = False
    conflict_detail: str | None = None
    plausibility: float = Field(ge=0.0, le=1.0)
    openset_scores: OpenSetScores


class ClusterInfo(BaseModel):
    cluster_id: str | None = None
    modality_space: ModalityLiteral | None = None
    size: int = Field(default=0, ge=0)
    artefact_flag: bool = False
    reasons: list[str] = Field(default_factory=list)


class PriorityBreakdown(BaseModel):
    novelty_term: float
    cluster_support_term: float
    quality_term: float
    eco_anomaly_term: float
    agreement_term: float
    rarity_term: float
    penalties: list[str] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    kind: EvidenceKindLiteral
    modality: Literal["audio", "image", "habitat", "fusion"]
    summary: str
    label: str | None = None
    score: float | None = None
    distance: float | None = None
    ref_obs_id: str | None = None
    media_url: str | None = None


class ReviewStatus(BaseModel):
    status: ReviewStatusLiteral = "unreviewed"
    reviewer_species: str | None = None
    notes: str | None = None
    updated_at: str | None = None


class ObservationPrediction(BaseModel):
    obs_id: str
    timestamp: str
    site: str
    site_is_proxy: bool | None = None
    site_label_note: str | None = None
    device: str
    split: str
    lat: float
    lon: float
    true_species: str | None = None
    pair_note: str | None = None

    state: StateLiteral
    species: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    investigation_priority: float = Field(ge=0.0, le=1.0)
    priority_breakdown: PriorityBreakdown | None = None
    cluster_id: str | None = None

    missing_modality_flags: MissingModalityFlags
    audio: AudioDetail | None = None
    image: ImageDetail | None = None
    habitat: HabitatContext
    fusion: FusionDetail
    cluster: ClusterInfo
    evidence: list[EvidenceItem] = Field(default_factory=list)
    explanation: str
    review_status: ReviewStatus | None = None


class PredictionsPage(BaseModel):
    total: int = Field(ge=0)
    counts_by_state: dict[StateLiteral, int]
    items: list[ObservationPrediction]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    data_mode: str
    mock_mode: bool
    git_commit: str | None = None
    data_run_id: str | None = None
    ghost_run_id: str | None = None
    report_run_id: str | None = None
    dashboard_url: str | None = None
    models: dict[str, str]
    last_run_at: str
    record_count: int = Field(ge=0)


class MetricsResponse(BaseModel):
    n_records: int = Field(ge=0)
    known_accuracy: float | None = None
    known_macro_f1: float | None = None
    candidate_accuracy: float | None = None
    candidate_macro_f1: float | None = None
    strict_end_to_end: float | None = None
    candidate_including_ambiguous: float | None = None
    ungated_closed_set: float | None = None
    accuracy_reconciliation: dict = Field(default_factory=dict)
    openset_auroc: float | None = None
    openset_auroc_by_method: dict[str, float] = Field(default_factory=dict)
    unknown_recall: float | None = None
    noise_f1: float | None = None
    state_counts: dict[StateLiteral, int] = Field(default_factory=dict)
    thresholds: dict[str, float | None] = Field(default_factory=dict)
    artefact: dict = Field(default_factory=dict)
    dataset: dict = Field(default_factory=dict)


class UmapPoint(BaseModel):
    obs_id: str
    modality_space: ModalityLiteral
    x: float
    y: float
    cluster_id: str | None = None
    artefact_flag: bool = False
    state: StateLiteral
    priority: float = Field(ge=0.0, le=1.0)


class ClusterSummary(BaseModel):
    cluster_id: str
    modality_space: ModalityLiteral
    size: int = Field(ge=1)
    coherence: float | None = None
    stability_ari: float | None = None
    artefact_flag: bool = False
    reasons: list[str] = Field(default_factory=list)
    nearest_known_species: str | None = None
    nearest_known_distance: float | None = None
    representative_obs_ids: list[str] = Field(default_factory=list)
    media_refs: list[str] = Field(default_factory=list)
    habitats: list[str] = Field(default_factory=list)
    top_sites: list[str] = Field(default_factory=list)
    sample_obs_ids: list[str] = Field(default_factory=list)


class ClustersResponse(BaseModel):
    associations: dict = Field(default_factory=dict)
    clusters: list[ClusterSummary] = Field(default_factory=list)


class AuditResponse(BaseModel):
    rows: int = Field(ge=0)
    dupe_rows: int = Field(ge=0)
    missing_pct: dict[str, float] = Field(default_factory=dict)
    splits: dict[str, int] = Field(default_factory=dict)
    species: dict[str, int] = Field(default_factory=dict)
    missing_audio_files: int = Field(ge=0)
    missing_image_files: int = Field(ge=0)


class HabitatSiteInfo(BaseModel):
    site: str
    site_is_proxy: bool | None = None
    site_label_note: str | None = None
    lat: float
    lon: float
    elevation_m: float
    habitat: str
    lst_c: float
    ndvi: float
    evi: float | None = None


class HabitatSitesResponse(BaseModel):
    can_detect_animals: Literal[False] = False
    sites: list[HabitatSiteInfo]


class WhatIfResponse(BaseModel):
    obs_id: str
    dropped: ModalityLiteral
    state: StateLiteral
    species: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    modalities_used: list[ModalityLiteral]
    conflict: bool = False
    openset_scores: OpenSetScores
    note: str


class SpeakRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    obs_id: str = Field(min_length=1, max_length=128, pattern=ID_REGEX)
    text: str | None = Field(default=None, max_length=2000)


class SpeakResponse(BaseModel):
    mode: Literal["elevenlabs", "browser"]
    status: Literal["synthesized", "cached", "disabled"] = "disabled"
    url: str | None = None
    text: str
    reason: str | None = None


class EventIntervalAnnotation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_s: float = Field(ge=0.0, le=36000.0)
    end_s: float = Field(gt=0.0, le=36000.0)
    label: str = Field(min_length=1, max_length=120)
    notes: str | None = Field(default=None, max_length=1000)

    @field_validator("label", "notes", mode="before")
    @classmethod
    def _clean_text_fields(cls, v: Any) -> Any:
        return sanitize_user_text(v) if isinstance(v, str) else v

    @model_validator(mode="after")
    def _check_interval_order(self) -> EventIntervalAnnotation:
        if self.end_s <= self.start_s:
            raise ValueError("end_s must be strictly greater than start_s")
        return self


class ReviewActionRecord(BaseModel):
    review_id: str
    obs_id: str
    action: ReviewActionLiteral
    mapped_status: ReviewStatusLiteral
    reviewer: str
    timestamp: str
    reason: str = ""
    corrected_species: str | None = None
    event_interval: EventIntervalAnnotation | None = None
    cluster_id: str | None = None
    cluster_verdict: Literal["confirm_candidate", "mark_artefact", "merge", "split"] | None = None
    ai_state_snapshot: StateLiteral | None = None
    ai_species_snapshot: str | None = None


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: ReviewStatusLiteral | None = None
    action: ReviewActionLiteral | None = None
    reviewer: str = Field(default="ecologist", min_length=1, max_length=80)
    reason: str | None = Field(default=None, max_length=1000)
    reviewer_species: str | None = Field(default=None, max_length=120)
    corrected_species: str | None = Field(default=None, max_length=120)
    notes: str | None = Field(default=None, max_length=1000)
    event_interval: EventIntervalAnnotation | None = None
    cluster_id: str | None = Field(default=None, max_length=128, pattern=ID_REGEX)
    cluster_verdict: Literal["confirm_candidate", "mark_artefact", "merge", "split"] | None = None

    @field_validator(
        "reviewer",
        "reason",
        "reviewer_species",
        "corrected_species",
        "notes",
        mode="before",
    )
    @classmethod
    def _sanitize_review_fields(cls, v: Any) -> Any:
        return sanitize_user_text(v) if isinstance(v, str) else v


class ReviewResponse(BaseModel):
    obs_id: str
    review_status: ReviewStatus
    action_record: ReviewActionRecord | None = None


class ObservationHistoryResponse(BaseModel):
    obs_id: str
    original_ai_output: dict
    audit_trail: list[dict] = Field(default_factory=list)
    reassessments: list[dict] = Field(default_factory=list)
    human_reviews: list[ReviewActionRecord] = Field(default_factory=list)
    ai_output_mutated: Literal[False] = False


class ReviewQueueItem(BaseModel):
    obs_id: str
    state: StateLiteral
    species: str | None = None
    candidate: str | None = None
    confidence: float
    investigation_priority: float
    cluster_id: str | None = None
    artefact_flag: bool = False
    registry_id: str | None = None
    site: str
    timestamp: str
    association_type: AssociationTypeLiteral = "single_modality"
    explanation: str
    review_count: int = 0
    latest_review: ReviewActionRecord | None = None


class ReviewQueueResponse(BaseModel):
    total_candidates: int = Field(ge=0)
    unreviewed_count: int = Field(ge=0)
    ephemeral_storage_note: str
    items: list[ReviewQueueItem] = Field(default_factory=list)


class PipelineRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config_path: str = Field(default="configs/default.yaml", min_length=1, max_length=200)
    input_csv: str | None = Field(default=None, max_length=300)

    @field_validator("config_path", "input_csv", mode="after")
    @classmethod
    def _reject_path_traversal(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip()
        if ".." in cleaned or "\\" in cleaned or cleaned.startswith("/") or (len(cleaned) >= 2 and cleaned[1] == ":"):
            raise ValueError("Relative safe path required without traversal segments")
        return cleaned


class PipelineRunResponse(BaseModel):
    job_id: str
    status: Literal["pending", "running", "succeeded", "failed"]


class PipelineStatusResponse(BaseModel):
    job_id: str
    status: Literal["pending", "running", "succeeded", "failed"]
    stage: str
    progress: float = Field(ge=0.0, le=1.0)
    error: str | None = None


GhostTrendLiteral = Literal[
    "GENUINE_LOSS",
    "GHOST_DECLINE",
    "FALSE_INCREASE",
    "STABLE",
    "GENUINE_GAIN",
    "insufficient_data",
]


class GhostPsiItem(BaseModel):
    split: Literal["CAL", "BLIND"]
    site_id: str
    region: str
    elevation_m: float
    audit_cost: int
    species_id: str
    guild: str
    conservation_weight: float
    wave: str
    psi0: float = Field(ge=0.0, le=1.0)
    psi: float = Field(ge=0.0, le=1.0)
    psi_low: float = Field(ge=0.0, le=1.0)
    psi_high: float = Field(ge=0.0, le=1.0)
    posterior_epistemic_var: float = Field(ge=0.0)
    posterior_variance: float = Field(ge=0.0)
    n_usable_surveys: int = Field(ge=0)
    total_effort: float = Field(ge=0.0)
    raw_det_count: int = Field(ge=0)
    raw_detection_rate: float = Field(ge=0.0, le=1.0)
    any_habitat_imputed: bool = False


class GhostPsiPage(BaseModel):
    generated_at: str | None = None
    frozen_params_sha256: str | None = None
    epistemic_note: str
    cal_count: int = Field(ge=0)
    blind_count: int = Field(ge=0)
    total: int = Field(ge=0)
    items: list[GhostPsiItem] = Field(default_factory=list)


class GhostTrendItem(BaseModel):
    split: Literal["CAL", "BLIND"]
    site_id: str
    species_id: str
    region: str
    guild: str
    conservation_weight: float
    n_usable_early: int = Field(ge=0)
    n_usable_late: int = Field(ge=0)
    naive_early: float
    naive_late: float
    naive_delta: float
    psi_early: float
    psi_late: float
    delta_psi: float
    delta_psi_low: float
    delta_psi_high: float
    delta_psi_std: float = Field(ge=0.0)
    prob_genuine_loss: float = Field(ge=0.0, le=1.0)
    prob_genuine_gain: float = Field(ge=0.0, le=1.0)
    trend_disagreement: float = Field(ge=0.0)
    trend_class: GhostTrendLiteral
    flags: list[str] = Field(default_factory=list)
    masked_by_false_positives: bool = False
    driver_attribution: dict = Field(default_factory=dict)


class GhostTrendsResponse(BaseModel):
    generated_at: str | None = None
    epistemic_note: str
    cal_validation_summary: dict = Field(default_factory=dict)
    cal_aggregates: dict = Field(default_factory=dict)
    blind_aggregates: dict = Field(default_factory=dict)
    total: int = Field(ge=0)
    items: list[GhostTrendItem] = Field(default_factory=list)
