"""Closed-set known-species classification heads (LogisticRegression & small MLP) on frozen embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.config_loader import AppConfig
from src.models.calibrate import (
    expected_calibration_error,
    fit_temperature_scaling,
    softmax_logits,
)


@dataclass
class ModalityHeadArtifact:
    modality: str
    head_type: str  # logreg | mlp
    classes: list[str]
    scaler: StandardScaler
    estimator: Any
    temperature: float
    calib_summary: dict[str, float]
    selection_comparison: dict[str, Any]


def extract_raw_logits(estimator: Any, x_scaled: np.ndarray, n_classes: int) -> np.ndarray:
    """Return shape (N, n_classes) pre-softmax logits for LogisticRegression or MLP."""
    if hasattr(estimator, "decision_function") and isinstance(estimator, LogisticRegression):
        df = np.asarray(estimator.decision_function(x_scaled), dtype=np.float64)
        if df.ndim == 1:
            return np.column_stack([-0.5 * df, 0.5 * df]).astype(np.float32)
        if df.shape[1] == n_classes:
            return df.astype(np.float32)

    probs = np.asarray(estimator.predict_proba(x_scaled), dtype=np.float64)
    probs = np.clip(probs, 1e-7, 1.0)
    logits = np.log(probs)
    logits -= np.mean(logits, axis=1, keepdims=True)
    return logits.astype(np.float32)


def predict_head_probs(artifact: ModalityHeadArtifact, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (calibrated_probs, raw_logits) for embedding matrix X."""
    xs = artifact.scaler.transform(np.asarray(X, dtype=np.float32))
    logits = extract_raw_logits(artifact.estimator, xs, n_classes=len(artifact.classes))
    probs = softmax_logits(logits, temperature=artifact.temperature)
    return probs, logits


def evaluate_predictions(
    probs: np.ndarray,
    y_true_idx: np.ndarray,
    classes: list[str],
    qualities: np.ndarray | None = None,
    low_quality_threshold: float = 0.45,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute accuracy, macro-F1, per-class recall, ECE, and clean vs low-quality accuracy."""
    if len(y_true_idx) == 0:
        return {
            "n_samples": 0,
            "accuracy": None,
            "macro_f1": None,
            "ece": None,
            "per_class_recall": {},
            "clean_subset": {"n": 0, "accuracy": None},
            "low_quality_subset": {"n": 0, "accuracy": None},
        }

    preds = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_true_idx, preds))
    macro_f1 = float(f1_score(y_true_idx, preds, average="macro", zero_division=0))
    ece = expected_calibration_error(probs, y_true_idx, n_bins=n_bins)

    labels_idx = list(range(len(classes)))
    recalls = recall_score(y_true_idx, preds, labels=labels_idx, average=None, zero_division=0)
    per_class_recall = {
        cls_name: round(float(recalls[i]), 4) for i, cls_name in enumerate(classes) if np.any(y_true_idx == i)
    }

    clean_info: dict[str, Any] = {"n": 0, "accuracy": None}
    lowq_info: dict[str, Any] = {"n": 0, "accuracy": None}
    if qualities is not None and len(qualities) == len(y_true_idx):
        q_arr = np.asarray(qualities, dtype=np.float32)
        low_mask = q_arr < float(low_quality_threshold)
        clean_mask = ~low_mask
        if np.any(clean_mask):
            clean_info = {
                "n": int(np.sum(clean_mask)),
                "accuracy": round(float(accuracy_score(y_true_idx[clean_mask], preds[clean_mask])), 4),
            }
        if np.any(low_mask):
            lowq_info = {
                "n": int(np.sum(low_mask)),
                "accuracy": round(float(accuracy_score(y_true_idx[low_mask], preds[low_mask])), 4),
            }

    return {
        "n_samples": len(y_true_idx),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "ece": ece,
        "per_class_recall": per_class_recall,
        "clean_subset": clean_info,
        "low_quality_subset": lowq_info,
    }


def train_and_calibrate_head(
    modality: str,
    X_train: np.ndarray,
    y_train: list[str],
    X_calib: np.ndarray,
    y_calib: list[str],
    X_val: np.ndarray,
    y_val: list[str],
    cfg: AppConfig,
) -> ModalityHeadArtifact:
    """Fit LogisticRegression (+ optional MLP) on train split only; select via val_known; calibrate on calib."""
    classes = sorted(set(y_train))
    if len(classes) < 2:
        raise ValueError(f"Need at least 2 known classes to train {modality} head, got {classes}")

    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_tr_idx = np.array([cls_to_idx[y] for y in y_train], dtype=np.int64)

    # Filter calib and val rows to known training classes (defensive guard).
    cal_keep = [i for i, y in enumerate(y_calib) if y in cls_to_idx]
    X_cal_f = X_calib[cal_keep] if len(cal_keep) else np.zeros((0, X_train.shape[1]), dtype=np.float32)
    y_cal_idx = np.array([cls_to_idx[y_calib[i]] for i in cal_keep], dtype=np.int64)

    val_keep = [i for i, y in enumerate(y_val) if y in cls_to_idx]
    X_val_f = X_val[val_keep] if len(val_keep) else np.zeros((0, X_train.shape[1]), dtype=np.float32)
    y_val_idx = np.array([cls_to_idx[y_val[i]] for i in val_keep], dtype=np.int64)

    seed = int(cfg.project.seed)
    mcfg = cfg.models
    scaler = StandardScaler().fit(X_train)
    Xs_tr = scaler.transform(X_train)

    lr = LogisticRegression(
        C=float(mcfg.lr_c),
        max_iter=int(mcfg.lr_max_iter),
        random_state=seed,
    )
    lr.fit(Xs_tr, y_tr_idx)

    # Compare baseline LogisticRegression vs MLP on val_known.
    def _score_val(est: Any) -> tuple[float | None, float | None]:
        if len(y_val_idx) == 0:
            return None, None
        Xs_val = scaler.transform(X_val_f)
        logits = extract_raw_logits(est, Xs_val, len(classes))
        probs = softmax_logits(logits, temperature=1.0)
        preds = np.argmax(probs, axis=1)
        return (
            round(float(accuracy_score(y_val_idx, preds)), 4),
            round(float(f1_score(y_val_idx, preds, average="macro", zero_division=0)), 4),
        )

    lr_acc, lr_f1 = _score_val(lr)
    chosen_type = "logreg"
    chosen_est: Any = lr
    mlp_acc, mlp_f1 = None, None

    if bool(mcfg.mlp_enabled):
        mlp = MLPClassifier(
            hidden_layer_sizes=tuple(int(h) for h in mcfg.mlp_hidden_dims),
            max_iter=int(mcfg.mlp_max_iter),
            alpha=0.01,
            early_stopping=False,
            random_state=seed,
        )
        mlp.fit(Xs_tr, y_tr_idx)
        mlp_acc, mlp_f1 = _score_val(mlp)
        if mlp_f1 is not None and lr_f1 is not None and (mlp_f1 - lr_f1) >= float(mcfg.mlp_min_gain):
            chosen_type = "mlp"
            chosen_est = mlp

    if len(y_cal_idx) > 0:
        Xs_cal = scaler.transform(X_cal_f)
        cal_logits = extract_raw_logits(chosen_est, Xs_cal, len(classes))
        cal_summary = fit_temperature_scaling(cal_logits, y_cal_idx, n_bins=int(mcfg.ece_bins))
    else:
        cal_summary = {"temperature": 1.0, "nll_before": 0.0, "nll_after": 0.0, "ece_before": 0.0, "ece_after": 0.0}

    comparison = {
        "selected": chosen_type,
        "logreg_val_accuracy": lr_acc,
        "logreg_val_macro_f1": lr_f1,
        "mlp_val_accuracy": mlp_acc,
        "mlp_val_macro_f1": mlp_f1,
        "mlp_min_gain_required": float(mcfg.mlp_min_gain),
    }

    return ModalityHeadArtifact(
        modality=modality,
        head_type=chosen_type,
        classes=classes,
        scaler=scaler,
        estimator=chosen_est,
        temperature=float(cal_summary["temperature"]),
        calib_summary=cal_summary,
        selection_comparison=comparison,
    )
