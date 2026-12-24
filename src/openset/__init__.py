"""Open-set novelty scoring, AUROC/AUPR evaluation, calibration, and two-stage decision engine."""

from src.openset.decide import DecisionOutcome, two_stage_decision
from src.openset.evaluate import binary_openset_metrics, evaluate_modality_openset
from src.openset.scores import (
    ALL_OPENSET_METHODS,
    ModalityOpenSetScorer,
    assert_splits_allowed,
    calibrate_openset_thresholds,
    fit_openset_scorer,
)

__all__ = [
    "ALL_OPENSET_METHODS",
    "DecisionOutcome",
    "ModalityOpenSetScorer",
    "assert_splits_allowed",
    "binary_openset_metrics",
    "calibrate_openset_thresholds",
    "evaluate_modality_openset",
    "fit_openset_scorer",
    "two_stage_decision",
]
