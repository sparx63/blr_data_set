"""Support-masked multimodal late fusion, link-key grouping, and drop-modality evaluation."""

from src.fusion.fuse import (
    evaluate_drop_modality,
    fuse_observation_group,
    link_observations,
    support_masked_late_fusion,
)

__all__ = [
    "evaluate_drop_modality",
    "fuse_observation_group",
    "link_observations",
    "support_masked_late_fusion",
]
