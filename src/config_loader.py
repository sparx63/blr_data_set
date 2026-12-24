"""YAML-backed, Pydantic-validated configuration loader for Beyond the Canopy v2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = DEFAULT_ROOT / "configs" / "default.yaml"


class ProjectConfig(BaseModel):
    name: str = "Beyond the Canopy"
    version: str = "2.0.0"
    data_mode: Literal["working", "official"] = "working"
    seed: int = 42


class PathsConfig(BaseModel):
    raw_dir: str = "data/raw"
    clean_dir: str = "data/clean"
    cache_dir: str = "cache"
    outputs_dir: str = "outputs"
    catalog_dir: str = "catalog"
    observations_csv: str = "data/clean/observations.csv"
    manifest_parquet: str = "data/clean/observations_manifest.parquet"
    manifest_csv: str = "data/clean/observations_manifest.csv"
    splits_json: str = "data/clean/splits.json"
    dataset_summary_json: str = "data/clean/dataset_summary.json"
    reviews_json: str = "outputs/reviews.json"
    predictions_json: str = "outputs/predictions.json"
    metrics_json: str = "outputs/metrics.json"
    audit_json: str = "outputs/audit.json"
    data_profile_json: str = "outputs/data_profile.json"
    audit_report_json: str = "outputs/audit_report.json"
    cleaning_log_json: str = "outputs/cleaning_log.json"
    data_audit_md: str = "docs/DATA_AUDIT.md"
    taxonomy_aliases_yaml: str = "configs/taxonomy_aliases.yaml"
    taxonomy_aliases_proposed_yaml: str = "configs/taxonomy_aliases_proposed.yaml"
    adaption_usage_log_jsonl: str = "outputs/adaption_usage_log.jsonl"
    adaption_quality_json: str = "outputs/adaption_quality.json"
    adaption_curated_csv: str = "outputs/adaption_curated_cards.csv"
    adaption_explanations_audit_json: str = "outputs/adaption_explanations_audit.json"
    adaption_synthetic_csv: str = "data/clean/synthetic_edge_cases.csv"
    umap_csv: str = "outputs/umap_novel.csv"
    clusters_json: str = "outputs/clusters.json"

    def resolve(self, rel_or_abs: str, root: Path | None = None) -> Path:
        base = DEFAULT_ROOT if root is None else root
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (base / p)


class InputConfig(BaseModel):
    supported_audio_ext: list[str] = Field(default_factory=lambda: [".wav", ".flac", ".ogg", ".mp3"])
    supported_image_ext: list[str] = Field(default_factory=lambda: [".jpg", ".jpeg", ".png", ".webp"])
    supported_video_ext: list[str] = Field(default_factory=lambda: [".mp4", ".avi", ".mov", ".mkv"])
    supported_table_ext: list[str] = Field(
        default_factory=lambda: [".csv", ".tsv", ".json", ".jsonl", ".xlsx", ".parquet"]
    )
    explicit_link_columns: list[str] = Field(default_factory=lambda: ["obs_id", "link_id"])
    timestamp_link_window_s: int = 120
    require_same_site_for_link: bool = True
    allow_unpaired_single_modality: bool = True


class DataSplitRatiosConfig(BaseModel):
    train: float = 0.55
    calib: float = 0.15
    val_known: float = 0.15
    test_known: float = 0.15


class NoiseSplitRatiosConfig(BaseModel):
    train: float = 0.50
    calib: float = 0.15
    val_known: float = 0.10
    test_noise: float = 0.25


class DataSplitsConfig(BaseModel):
    held_out_unknown_species: list[str] = Field(default_factory=lambda: ["sheep", "frog", "fox", "bobcat"])
    ratios: DataSplitRatiosConfig = Field(default_factory=DataSplitRatiosConfig)
    noise_ratios: NoiseSplitRatiosConfig = Field(default_factory=NoiseSplitRatiosConfig)
    group_by_columns: list[str] = Field(
        default_factory=lambda: ["link_id", "sequence_id", "recording_stem", "content_hash"]
    )


class DataLayerConfig(BaseModel):
    exclude_dirs: list[str] = Field(
        default_factory=lambda: [".git", ".venv", "__pycache__", "outputs", "cache", "node_modules", ".pytest_cache"]
    )
    audio_silence_rms_max: float = 0.005
    image_all_black_mean_max: float = 5.0
    image_all_white_mean_min: float = 250.0
    near_dup_ahash_hamming_max: int = 2
    dedupe_strategy: str = "keep_labelled_then_first"
    infer_label_from_parent_dir: bool = False
    proxy_source_tags: list[str] = Field(
        default_factory=lambda: ["ESC-50", "Caltech Camera Traps", "working_proxy_pack"]
    )
    splits: DataSplitsConfig = Field(default_factory=DataSplitsConfig)


class AudioPrimaryConfig(BaseModel):
    enabled: bool = True
    backend: Literal["clap", "birdnet_3_0", "birdnet_plus_clap"] = "clap"
    runtime: str = "onnx"
    precision: Literal["fp32", "fp16"] = "fp32"
    clap_model_id: str = "laion/clap-htsat-unfused"
    sample_rate: int = 32000
    window_s: float = 3.0
    hop_s: float = 1.5
    max_windows_per_clip: int = 40
    embedding_dim: int = 512


class AudioSecondaryConfig(BaseModel):
    enabled: bool = False
    backend: Literal["clap", "panns"] = "clap"
    model_id: str = "laion/clap-htsat-unfused"
    sample_rate: int = 48000
    window_s: float = 3.0
    hop_s: float = 1.5
    embedding_dim: int = 512
    disagreement_weight: float = 1.0


class AudioPreprocessConfig(BaseModel):
    highpass_hz: int = 80
    pcen_enabled: bool = True
    wind_low_freq_hz: int = 250
    wind_burst_threshold: float = 0.45
    empty_rms_threshold: float = 0.015
    denoise_enabled: bool = False
    denoise_snr_threshold_db: float = 5.0
    clipping_threshold: float = 0.99
    clipping_ratio_warn: float = 0.01
    bio_band_low_hz: int = 300
    bio_band_high_hz: int = 8000
    n_mels: int = 64
    n_fft: int = 1024
    hop_length: int = 320
    fmin_hz: int = 50
    fmax_hz: int = 14000


class AudioEventsConfig(BaseModel):
    enabled: bool = True
    window_s: float = 3.0
    hop_s: float = 1.5
    min_label_score: float = 0.25
    merge_gap_s: float = 0.5
    top_k_per_window: int = 3
    eval_iou_threshold: float = 0.30
    waveform_separation_claimed: bool = False


class AudioConfig(BaseModel):
    primary: AudioPrimaryConfig = Field(default_factory=AudioPrimaryConfig)
    secondary: AudioSecondaryConfig = Field(default_factory=AudioSecondaryConfig)
    preprocessing: AudioPreprocessConfig = Field(default_factory=AudioPreprocessConfig)
    events: AudioEventsConfig = Field(default_factory=AudioEventsConfig)


class VisionDetectorConfig(BaseModel):
    enabled: bool = True
    backend: str = "megadetector"
    model_variant: str = "MDV5A"
    input_size: int = 640
    animal_conf_min: float = 0.25
    borderline_conf_min: float = 0.15
    person_vehicle_as_noise: bool = True
    max_crops_per_image: int = 1


class VisionEncoderConfig(BaseModel):
    backend: Literal["bioclip_2", "dinov2_small"] = "bioclip_2"
    model_id: str = "hf-hub:imageomics/bioclip-2"
    crop_mode: Literal["whole_frame", "crop"] = "whole_frame"
    fallback_backend: str = "dinov2_small"
    fallback_model_id: str = "facebook/dinov2-small"
    use_fast_fallback: bool = False
    input_size: int = 224
    embedding_dim: int = 768
    fallback_embedding_dim: int = 384


class VisionQualityConfig(BaseModel):
    q_min: float = 0.22
    blur_ref: float = 150.0


class VideoConfig(BaseModel):
    sample_fps: float = 1.0
    max_frames: int = 8


class VisionConfig(BaseModel):
    detector: VisionDetectorConfig = Field(default_factory=VisionDetectorConfig)
    encoder: VisionEncoderConfig = Field(default_factory=VisionEncoderConfig)
    quality: VisionQualityConfig = Field(default_factory=VisionQualityConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)


class GatesConfig(BaseModel):
    audio_bio_threshold: float = 0.55
    audio_borderline_min: float = 0.35
    image_bio_threshold: float = 0.25
    noise_threshold: float = 0.55


def _default_openset_methods() -> list[Literal["msp", "energy", "knn", "mahalanobis"]]:
    return ["msp", "energy", "knn", "mahalanobis"]


class OpenSetConfig(BaseModel):
    methods: list[Literal["msp", "energy", "knn", "mahalanobis"]] = Field(default_factory=_default_openset_methods)
    selection_strategy: str = "best_k_rank_average"
    top_k_methods: int = 2
    energy_temperature: float = 1.0
    knn_k: int = 5
    knn_metric: str = "cosine"
    mahalanobis_shrinkage: str = "ledoit_wolf"
    mahalanobis_min_samples_per_class: int = 5
    calibration_tpr_known: float = 0.90
    novelty_band: float = 0.15
    fallback_novelty_threshold: float = 0.85


class FusionConfig(BaseModel):
    audio_weight: float = 0.5
    image_weight: float = 0.5
    min_quality_floor: float = 0.15
    audio_min_quality_floor: float = 0.04
    conflict_conf_threshold: float = 0.30
    single_modality_conf_scale: float = 1.0
    same_event_window_s: float = 30.0
    habitat_cooccurrence_window_s: float = 3600.0
    penalize_only_contradictory_same_subject: bool = True
    habitat_prior_weight: float = 0.25


class ClusteringConfig(BaseModel):
    separate_modality_spaces: bool = True
    pca_n_components: int = 16
    include_ambiguous: bool = False
    bootstrap_iters: int = 20
    umap_n_components_cluster: int = 10
    umap_n_components_plot: int = 2
    umap_n_neighbors: int = 15
    umap_metric: str = "cosine"
    hdbscan_min_cluster_size: int = 5
    hdbscan_min_samples: int = 2
    artefact_cramers_v_threshold: float = 0.60
    artefact_dominance_share: float = 0.85
    artefact_p_value_max: float = 0.05


class PriorityWeightsConfig(BaseModel):
    novelty: float = 0.30
    cluster_support: float = 0.20
    quality: float = 0.15
    eco_anomaly: float = 0.15
    agreement: float = 0.10
    rarity: float = 0.10


class PriorityPenaltiesConfig(BaseModel):
    artefact: float = 0.30
    noise: float = 0.15
    known: float = 0.35


class PriorityConfig(BaseModel):
    weights: PriorityWeightsConfig = Field(default_factory=PriorityWeightsConfig)
    penalties: PriorityPenaltiesConfig = Field(default_factory=PriorityPenaltiesConfig)


class TaxonomyConfig(BaseModel):
    canonical_aliases: dict[str, str] = Field(default_factory=dict)


class AdaptionIntegrationConfig(BaseModel):
    enabled: bool = False
    dry_run: bool = False
    api_key_env: str = "ADAPTION_API_KEY"
    offline_fallback: bool = True
    max_retries: int = 3
    backoff_base_s: float = 1.0
    max_credit_budget: float = 25.0
    max_free_credit_fraction: float = 0.10
    max_curate_rows: int = 100
    max_synthetic_rows: int = 30
    response_model: str = "qwen4-35b-a3b"


class ElevenLabsIntegrationConfig(BaseModel):
    enabled: bool = False
    api_key_env: str = "ELEVENLABS_API_KEY"
    voice_id_env: str = "ELEVENLABS_VOICE_ID"
    default_voice_id: str = "JBFqnCBsd6RMkjVDRZzb"
    model_id: str = "eleven_multilingual_v2"
    offline_fallback: bool = True


class IntegrationsConfig(BaseModel):
    adaption: AdaptionIntegrationConfig = Field(default_factory=AdaptionIntegrationConfig)
    elevenlabs: ElevenLabsIntegrationConfig = Field(default_factory=ElevenLabsIntegrationConfig)


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    dashboard_url: str = ""
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://localhost:3000",
            "http://127.0.0.1:5173",
            "http://127.0.0.1:3000",
            "https://beyond-the-canopy.onrender.com",
        ]
    )
    cors_origin_regex: str | None = r"https://.*\.vercel\.app"
    mock_mode: bool = False


class ModelsConfig(BaseModel):
    lr_c: float = 1.0
    lr_max_iter: int = 1000
    mlp_enabled: bool = True
    mlp_hidden_dims: list[int] = Field(default_factory=lambda: [256])
    mlp_max_iter: int = 300
    mlp_min_gain: float = 0.005
    ece_bins: int = 10
    low_quality_threshold: float = 0.45
    bundle_path: str = "outputs/models_bundle.joblib"
    experiments_md: str = "docs/EXPERIMENTS.md"


class TwistPromotionConfig(BaseModel):
    min_recurrence: int = 6
    min_coherence: float = 0.74
    min_stability_ari: float = 0.75
    min_bio_share: float = 0.75
    require_no_artefact: bool = True
    min_prototype_sim: float = 0.65
    support_radius_scale: float = 0.82
    max_promoted_per_run: int = 5


class TwistIncrementalConfig(BaseModel):
    method: Literal["nearest_prototype", "replay_logreg"] = "nearest_prototype"
    replay_samples_per_class: int = 20
    max_forgetting_drop: float = 0.03
    prototype_margin: float = 0.05
    full_retrain_estimate_backbone_s: float = 1320.0


class TwistPathsConfig(BaseModel):
    registry_json: str = "outputs/unknown_registry.json"
    snapshot_before_json: str = "outputs/snapshot_before.json"
    reassessment_history_jsonl: str = "outputs/reassessment_history.jsonl"
    predictions_after_json: str = "outputs/predictions_after.json"
    before_after_json: str = "outputs/before_after.json"
    investigation_report_html: str = "outputs/investigation_report.html"
    investigation_report_md: str = "outputs/investigation_report.md"
    adaption_twist_json: str = "outputs/adaption_twist_audit.json"


class TwistConfig(BaseModel):
    batch_manifest: str = "data/eval_pack/eval_manifest.parquet"
    promotion: TwistPromotionConfig = Field(default_factory=TwistPromotionConfig)
    incremental: TwistIncrementalConfig = Field(default_factory=TwistIncrementalConfig)
    paths: TwistPathsConfig = Field(default_factory=TwistPathsConfig)


class GhostTrendsConfig(BaseModel):
    early_waves: list[str] = Field(default_factory=lambda: ["W0", "W1"])
    late_waves: list[str] = Field(default_factory=lambda: ["W2", "W3"])
    naive_flat_tol: float = 0.05
    min_delta_magnitude: float = 0.05
    credible_level: float = 0.95


class GhostOptimizerConfig(BaseModel):
    budget: int = 30
    min_per_region: int = 2
    candidate_split: Literal["BLIND", "CAL", "ALL"] = "BLIND"
    loss_prob_weight: float = 0.70
    uncertainty_weight: float = 0.15
    disagreement_weight: float = 0.15


class GhostConfig(BaseModel):
    raw_dir: str = "data/ghost_raw"
    outputs_dir: str = "outputs/ghost"
    frozen_params_json: str = "outputs/ghost/frozen_params.json"
    n_folds: int = 5
    n_bootstrap: int = 150
    posterior_draws: int = 400
    detection_l2_c: float = 1.0
    prior_l2_c: float = 1.0
    score_logloss_min_gain: float = 0.001
    min_usable_surveys_per_period: int = 3
    adaption_extra_enabled: bool = False
    trends: GhostTrendsConfig = Field(default_factory=GhostTrendsConfig)
    optimizer: GhostOptimizerConfig = Field(default_factory=GhostOptimizerConfig)


class AppConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    input: InputConfig = Field(default_factory=InputConfig)
    data: DataLayerConfig = Field(default_factory=DataLayerConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    gates: GatesConfig = Field(default_factory=GatesConfig)
    openset: OpenSetConfig = Field(default_factory=OpenSetConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    clustering: ClusteringConfig = Field(default_factory=ClusteringConfig)
    priority: PriorityConfig = Field(default_factory=PriorityConfig)
    taxonomy: TaxonomyConfig = Field(default_factory=TaxonomyConfig)
    integrations: IntegrationsConfig = Field(default_factory=IntegrationsConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    twist: TwistConfig = Field(default_factory=TwistConfig)
    ghost: GhostConfig = Field(default_factory=GhostConfig)


def _deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> AppConfig:
    """Load YAML configuration and validate against AppConfig."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw_data: dict[str, Any] = {}
    if cfg_path.exists():
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise ValueError(f"Expected mapping at root of {cfg_path}, got {type(loaded).__name__}")
            raw_data = loaded
    if overrides:
        raw_data = _deep_merge(raw_data, overrides)
    return AppConfig.model_validate(raw_data)


def ensure_dirs(cfg: AppConfig, root: Path = DEFAULT_ROOT) -> None:
    """Create required runtime directories without modifying tracked inputs."""
    out_dir = cfg.paths.resolve(cfg.paths.outputs_dir, root)
    for sub in (
        cfg.paths.resolve(cfg.paths.raw_dir, root),
        cfg.paths.resolve(cfg.paths.clean_dir, root),
        cfg.paths.resolve(cfg.paths.cache_dir, root),
        out_dir,
        out_dir / "figures",
        out_dir / "spectrograms",
        out_dir / "crops",
        out_dir / "narration",
    ):
        sub.mkdir(parents=True, exist_ok=True)
