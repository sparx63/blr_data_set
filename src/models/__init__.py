"""Frozen-embedding classification heads, temperature calibration, and Stage 3 trainer."""

from src.models.calibrate import (
    expected_calibration_error,
    fit_temperature_scaling,
    softmax_logits,
)
from src.models.heads import (
    ModalityHeadArtifact,
    evaluate_predictions,
    predict_head_probs,
    train_and_calibrate_head,
)

__all__ = [
    "ModalityHeadArtifact",
    "evaluate_predictions",
    "expected_calibration_error",
    "fit_temperature_scaling",
    "predict_head_probs",
    "softmax_logits",
    "train_and_calibrate_head",
]
