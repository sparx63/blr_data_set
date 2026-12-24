"""Calibration utilities: temperature scaling on calib split and Expected Calibration Error (ECE)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def softmax_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax over rows with scalar temperature scaling."""
    z = np.asarray(logits, dtype=np.float64) / max(1e-4, float(temperature))
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.maximum(np.sum(e, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def negative_log_likelihood(logits: np.ndarray, y_idx: np.ndarray, temperature: float = 1.0) -> float:
    probs = softmax_logits(logits, temperature=temperature)
    p_true = np.clip(probs[np.arange(len(y_idx)), y_idx], 1e-7, 1.0)
    return float(-np.mean(np.log(p_true)))


def expected_calibration_error(probs: np.ndarray, y_idx: np.ndarray, n_bins: int = 10) -> float:
    """Compute top-1 Expected Calibration Error (ECE) over equal-width confidence bins."""
    if len(y_idx) == 0:
        return 0.0
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_idx).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    n = float(len(y_idx))
    for i in range(len(bin_edges) - 1):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidences >= lo) & (confidences <= hi) if i == 0 else (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc_bin = float(np.mean(accuracies[mask]))
        conf_bin = float(np.mean(confidences[mask]))
        ece += (count / n) * abs(acc_bin - conf_bin)
    return round(float(ece), 6)


def fit_temperature_scaling(
    calib_logits: np.ndarray,
    calib_y_idx: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Fit scalar temperature T > 0 on calib logits by minimizing NLL, reporting ECE before/after."""
    if len(calib_y_idx) == 0 or len(calib_logits) == 0:
        return {
            "temperature": 1.0,
            "nll_before": 0.0,
            "nll_after": 0.0,
            "ece_before": 0.0,
            "ece_after": 0.0,
        }

    probs_before = softmax_logits(calib_logits, temperature=1.0)
    nll_before = negative_log_likelihood(calib_logits, calib_y_idx, temperature=1.0)
    ece_before = expected_calibration_error(probs_before, calib_y_idx, n_bins=n_bins)

    res = minimize_scalar(
        lambda t: negative_log_likelihood(calib_logits, calib_y_idx, temperature=float(t)),
        bounds=(0.2, 8.0),
        method="bounded",
    )
    t_opt = float(res.x) if res.success else 1.0

    probs_after = softmax_logits(calib_logits, temperature=t_opt)
    nll_after = negative_log_likelihood(calib_logits, calib_y_idx, temperature=t_opt)
    ece_after = expected_calibration_error(probs_after, calib_y_idx, n_bins=n_bins)

    return {
        "temperature": round(t_opt, 4),
        "nll_before": round(nll_before, 6),
        "nll_after": round(nll_after, 6),
        "ece_before": ece_before,
        "ece_after": ece_after,
    }
