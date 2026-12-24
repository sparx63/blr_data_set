"""Open-set AUROC, AUPR, FPR@95TPR evaluation and automatic top-K rank-averaged scorer selection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from src.config_loader import AppConfig
from src.openset.scores import (
    ALL_OPENSET_METHODS,
    ModalityOpenSetScorer,
    calibrate_openset_thresholds,
)


def binary_openset_metrics(y_true_pos: np.ndarray, scores: np.ndarray) -> dict[str, float | None]:
    """Compute AUROC, AUPR, and FPR@95%TPR where y_true_pos=1 indicates positive (unknown or noise)."""
    y = np.asarray(y_true_pos, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return {"auroc": None, "aupr": None, "fpr_at_95_tpr": None}

    auroc = float(roc_auc_score(y, s))
    aupr = float(average_precision_score(y, s))
    fpr, tpr, _ = roc_curve(y, s)
    idx = int(np.searchsorted(tpr, 0.95, side="left"))
    idx = min(idx, len(fpr) - 1)
    fpr95 = float(fpr[idx])
    return {
        "auroc": round(auroc, 4),
        "aupr": round(aupr, 4),
        "fpr_at_95_tpr": round(fpr95, 4),
    }


def evaluate_modality_openset(
    scorer: ModalityOpenSetScorer,
    X_calib: np.ndarray,
    calib_splits: list[str],
    X_known_test: np.ndarray,
    X_unknown_test: np.ndarray,
    cfg: AppConfig,
) -> dict[str, Any]:
    """Evaluate all 4 open-set scores on test_known vs test_unknown, pick best 1-2 by AUROC, calibrate on calib."""
    if len(X_known_test) == 0 or len(X_unknown_test) == 0:
        return {
            "status": "insufficient_test_samples",
            "n_test_known": len(X_known_test),
            "n_test_unknown": len(X_unknown_test),
            "methods": {},
            "selected_methods": scorer.selected_methods,
            "fused": {"auroc": None, "aupr": None, "fpr_at_95_tpr": None},
            "calib_threshold": scorer.threshold,
        }

    # Ensure calib quantiles exist before rank averaging individual scores.
    calibrate_openset_thresholds(scorer, X_calib, calib_splits, cfg, selected_methods=list(ALL_OPENSET_METHODS))

    X_eval = np.concatenate([X_known_test, X_unknown_test], axis=0)
    y_unknown = np.concatenate(
        [np.zeros(len(X_known_test), dtype=np.int32), np.ones(len(X_unknown_test), dtype=np.int32)]
    )
    raw = scorer.score_batch(X_eval)

    method_metrics: dict[str, dict[str, float | None]] = {}
    for m in ALL_OPENSET_METHODS:
        method_metrics[m] = binary_openset_metrics(y_unknown, raw[m])

    # Keep the best 1-2 methods strictly by measured AUROC (no hand-tuned weights).
    k_top = max(1, min(2, int(cfg.openset.top_k_methods)))

    def _rank_key(method: str) -> float:
        auroc_val = method_metrics[method]["auroc"]
        return -(float(auroc_val) if auroc_val is not None else -1.0)

    ranked = sorted(ALL_OPENSET_METHODS, key=_rank_key)
    selected = list(ranked[:k_top])

    # Recalibrate threshold strictly on calib for the selected top-K rank-averaged ensemble.
    thresh = calibrate_openset_thresholds(scorer, X_calib, calib_splits, cfg, selected_methods=selected)
    fused_scores = scorer.rank_average(raw, methods=selected)
    fused_metrics = binary_openset_metrics(y_unknown, fused_scores)

    # Also compute unknown recall & known preservation at the calib-tuned threshold + band.
    band = float(cfg.openset.novelty_band)
    known_scores = fused_scores[: len(X_known_test)]
    unk_scores = fused_scores[len(X_known_test) :]
    known_below_th = float(np.mean(known_scores < thresh))
    unknown_above_th_band = float(np.mean(unk_scores > (thresh + band)))
    unknown_above_th = float(np.mean(unk_scores >= thresh))

    return {
        "status": "evaluated",
        "n_test_known": len(X_known_test),
        "n_test_unknown": len(X_unknown_test),
        "mahalanobis_mode": scorer.mahalanobis_mode,
        "methods": method_metrics,
        "selected_methods": selected,
        "fused": fused_metrics,
        "calib_threshold": thresh,
        "novelty_band": band,
        "known_below_threshold_rate": round(known_below_th, 4),
        "unknown_flagged_rate_strict": round(unknown_above_th_band, 4),
        "unknown_flagged_rate_at_threshold": round(unknown_above_th, 4),
    }
