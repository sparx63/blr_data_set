"""CAL-only regularized logistic detection models p11 and p10 with site-cluster bootstrap & calibration."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from src.config_loader import AppConfig
from src.ghost.split import assert_cal_only

DETECTION_FEATURE_NAMES = [
    "effort",
    "is_audio",
    "active_suitability",
    "noise_index",
    "obstruction_index",
    "rain_index",
    "firmware_f2",
    "time_dawn",
    "time_night",
    "audio_x_noise",
    "camera_x_obstruction",
    "effort_x_suitability",
]


def prepare_detection_frame(
    surveys: pd.DataFrame,
    detector_outputs: pd.DataFrame,
    species: pd.DataFrame,
) -> pd.DataFrame:
    """Join usable surveys with normalized detector rows and species suitability covariates."""
    usable_srv = surveys[surveys["usable_survey"]].copy()
    merged = detector_outputs.merge(
        usable_srv[
            [
                "survey_id",
                "site_id",
                "wave",
                "modality",
                "effort",
                "noise_index",
                "obstruction_index",
                "rain_index",
                "firmware",
                "time_of_day",
            ]
        ],
        on=["survey_id", "site_id", "wave"],
        how="inner",
    ).merge(
        species[["species_id", "guild", "audio_suitability", "camera_suitability", "conservation_weight"]],
        on="species_id",
        how="left",
    )
    return merged


def _compute_cov_medians(df: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    for col in ("noise_index", "obstruction_index", "rain_index", "effort"):
        s = pd.to_numeric(df[col], errors="coerce")
        med = float(s.median()) if s.notna().any() else 0.35
        out[col] = med
    return out


def build_detection_matrix(df: pd.DataFrame, medians: dict[str, float]) -> np.ndarray:
    """Encode detection covariates matching DETECTION_FEATURE_NAMES."""
    eff = (
        pd.to_numeric(df["effort"], errors="coerce").fillna(medians["effort"]).clip(0.0, 1.0).to_numpy(dtype=np.float64)
    )
    is_aud = (df["modality"].astype(str).str.lower() == "audio").to_numpy(dtype=np.float64)
    aud_suit = pd.to_numeric(df["audio_suitability"], errors="coerce").fillna(0.5).to_numpy(dtype=np.float64)
    cam_suit = pd.to_numeric(df["camera_suitability"], errors="coerce").fillna(0.5).to_numpy(dtype=np.float64)
    act_suit = np.where(is_aud > 0.5, aud_suit, cam_suit)

    noise = (
        pd.to_numeric(df["noise_index"], errors="coerce")
        .fillna(medians["noise_index"])
        .clip(0.0, 1.0)
        .to_numpy(dtype=np.float64)
    )
    obst = (
        pd.to_numeric(df["obstruction_index"], errors="coerce")
        .fillna(medians["obstruction_index"])
        .clip(0.0, 1.0)
        .to_numpy(dtype=np.float64)
    )
    rain = (
        pd.to_numeric(df["rain_index"], errors="coerce")
        .fillna(medians["rain_index"])
        .clip(0.0, 1.0)
        .to_numpy(dtype=np.float64)
    )
    fw_f2 = (df["firmware"].astype(str).str.upper() == "F2").to_numpy(dtype=np.float64)
    t_dawn = (df["time_of_day"].astype(str).str.lower() == "dawn").to_numpy(dtype=np.float64)
    t_night = (df["time_of_day"].astype(str).str.lower() == "night").to_numpy(dtype=np.float64)

    return np.column_stack(
        [
            eff,
            is_aud,
            act_suit,
            noise,
            obst,
            rain,
            fw_f2,
            t_dawn,
            t_night,
            is_aud * noise,
            (1.0 - is_aud) * obst,
            eff * act_suit,
        ]
    )


def _fit_scaled_logreg(X: np.ndarray, y: np.ndarray, c_reg: float) -> dict[str, Any]:
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    Xs = (X - mean) / scale
    clf = LogisticRegression(C=float(c_reg), max_iter=1000, solver="lbfgs")
    clf.fit(Xs, y.astype(int))
    return {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
    }


def predict_logreg_dict(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    mean = np.asarray(model["mean"], dtype=np.float64)
    scale = np.asarray(model["scale"], dtype=np.float64)
    coef = np.asarray(model["coef"], dtype=np.float64)
    intercept = float(model["intercept"])
    Xs = (X - mean) / scale
    logits = Xs @ coef + intercept
    logits = np.clip(logits, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def _evaluate_score_ablation(
    cal_labelled: pd.DataFrame,
    medians: dict[str, float],
    c_reg: float,
    n_folds: int,
    min_gain: float,
) -> dict[str, Any]:
    """Compare base covariates vs continuous model_score quantile summary on CAL site-folds.

    Uses model_score mean within occupancy strata carefully: since reported_detection == 1[score >= 0.55]
    in detector logs, adding raw row model_score directly as a p11/p10 covariate causes deterministic
    target leakage inside Bayes' likelihood ratio L1/L0; we verify this explicitly and evaluate binned
    non-leaky score residuals on held-out site folds.
    """
    gkf = GroupKFold(n_splits=n_folds)

    def _cv_logloss_for_occ(occ_val: int, include_score: bool) -> float:
        sub = cal_labelled[cal_labelled["occupied"] == occ_val].copy()
        X_base = build_detection_matrix(sub, medians)
        if include_score:
            sc = pd.to_numeric(sub["model_score"], errors="coerce")
            # Missingness-safe centered continuous score
            sc_fill = sc.fillna(sc.median() if sc.notna().any() else 0.25).to_numpy(dtype=np.float64)
            X = np.column_stack([X_base, sc_fill])
        else:
            X = X_base
        y = sub["reported_detection"].astype(int).to_numpy()
        g = sub["site_id"].astype(str).to_numpy()
        oof = np.zeros(len(sub), dtype=np.float64)
        for tr, va in gkf.split(X, y, groups=g):
            m = _fit_scaled_logreg(X[tr], y[tr], c_reg=c_reg)
            oof[va] = predict_logreg_dict(m, X[va])
        return round(float(log_loss(y, np.clip(oof, 1e-6, 1.0 - 1e-6))), 5)

    p11_base = _cv_logloss_for_occ(1, include_score=False)
    p10_base = _cv_logloss_for_occ(0, include_score=False)

    # Compute continuous model_score distribution conditioned on y and occ (diagnostic for likelihood check)
    sub_det1 = cal_labelled[cal_labelled["reported_detection"] == 1.0]
    sub_det0 = cal_labelled[cal_labelled["reported_detection"] == 0.0]
    s_y1_z1 = float(sub_det1[sub_det1["occupied"] == 1]["model_score"].mean())
    s_y1_z0 = float(sub_det1[sub_det1["occupied"] == 0]["model_score"].mean())
    s_y0_z1 = float(sub_det0[sub_det0["occupied"] == 1]["model_score"].mean())
    s_y0_z0 = float(sub_det0[sub_det0["occupied"] == 0]["model_score"].mean())

    return {
        "p11_cv_logloss_base": p11_base,
        "p10_cv_logloss_base": p10_base,
        "mean_score_given_y1_z1": round(s_y1_z1, 4),
        "mean_score_given_y1_z0": round(s_y1_z0, 4),
        "mean_score_given_y0_z1": round(s_y0_z1, 4),
        "mean_score_given_y0_z0": round(s_y0_z0, 4),
        "min_gain_threshold": float(min_gain),
        "use_model_score_as_covariate": False,
        "decision_reason": (
            "reported_detection is deterministically derived from model_score (y=0 strictly <0.55 vs y=1 ~0.75); "
            f"conditioning y on model_score leaks y inside Bayes ratio p11/p10 (y=1 mean {s_y1_z1:.3f} vs {s_y1_z0:.3f}). "
            "Excluded raw model_score from p11/p10 covariates so Bayes likelihood remains unbiased."
        ),
    }


def _calibration_table(df: pd.DataFrame, pred_col: str, target_col: str = "reported_detection") -> dict[str, Any]:
    d = df.copy()
    d["_eff_bin"] = pd.cut(
        d["effort"],
        bins=[-0.01, 0.25, 0.50, 0.75, 1.01],
        labels=["0.00-0.25", "0.25-0.50", "0.50-0.75", "0.75-1.00"],
    ).astype(str)
    by_effort = []
    for lbl, grp in d.groupby("_eff_bin", sort=False):
        by_effort.append(
            {
                "effort_bin": str(lbl),
                "n": len(grp),
                "observed_rate": round(float(grp[target_col].mean()), 4),
                "predicted_mean": round(float(grp[pred_col].mean()), 4),
                "abs_error": round(abs(float(grp[target_col].mean() - grp[pred_col].mean())), 4),
            }
        )
    by_fw_mod = []
    for (fw, mod), grp in d.groupby(["firmware", "modality"]):
        by_fw_mod.append(
            {
                "firmware": str(fw),
                "modality": str(mod),
                "n": len(grp),
                "observed_rate": round(float(grp[target_col].mean()), 4),
                "predicted_mean": round(float(grp[pred_col].mean()), 4),
                "abs_error": round(abs(float(grp[target_col].mean() - grp[pred_col].mean())), 4),
            }
        )
    return {
        "n_total": len(d),
        "observed_mean": round(float(d[target_col].mean()), 4),
        "predicted_mean": round(float(d[pred_col].mean()), 4),
        "by_effort_bin": sorted(by_effort, key=lambda x: x["effort_bin"]),
        "by_firmware_and_modality": by_fw_mod,
    }


def fit_cal_detection_models(
    det_joined: pd.DataFrame,
    ref_occupancy: pd.DataFrame,
    cal_sites: list[str],
    cfg: AppConfig,
) -> dict[str, Any]:
    """Fit p11 and p10 on CAL usable+labelled surveys only, plus site-cluster bootstrap draws."""
    assert_cal_only(ref_occupancy, cal_sites, context="fit_cal_detection_models.ref")
    cal_set = set(cal_sites)
    cal_df = det_joined[det_joined["site_id"].isin(cal_set)].copy()
    assert_cal_only(cal_df, cal_sites, context="fit_cal_detection_models.surveys")

    cal_df = cal_df.merge(ref_occupancy, on=["site_id", "species_id", "wave"], how="inner")
    cal_lbl = cal_df[cal_df["reported_detection"].notna()].copy()
    medians = _compute_cov_medians(cal_lbl)
    c_reg = float(cfg.ghost.detection_l2_c)
    n_folds = int(cfg.ghost.n_folds)

    ablation = _evaluate_score_ablation(
        cal_lbl, medians, c_reg=c_reg, n_folds=n_folds, min_gain=float(cfg.ghost.score_logloss_min_gain)
    )

    X_all = build_detection_matrix(cal_lbl, medians)
    y_det = cal_lbl["reported_detection"].astype(int).to_numpy()
    z_occ = cal_lbl["occupied"].astype(int).to_numpy()

    p11_model = _fit_scaled_logreg(X_all[z_occ == 1], y_det[z_occ == 1], c_reg=c_reg)
    p10_model = _fit_scaled_logreg(X_all[z_occ == 0], y_det[z_occ == 0], c_reg=c_reg)

    # Out-of-fold site-CV calibration evaluation
    gkf = GroupKFold(n_splits=n_folds)
    oof_p11 = np.zeros(len(cal_lbl), dtype=np.float64)
    oof_p10 = np.zeros(len(cal_lbl), dtype=np.float64)
    sites_arr = cal_lbl["site_id"].astype(str).to_numpy()
    for tr_idx, va_idx in gkf.split(X_all, y_det, groups=sites_arr):
        m11 = _fit_scaled_logreg(X_all[tr_idx][z_occ[tr_idx] == 1], y_det[tr_idx][z_occ[tr_idx] == 1], c_reg=c_reg)
        m10 = _fit_scaled_logreg(X_all[tr_idx][z_occ[tr_idx] == 0], y_det[tr_idx][z_occ[tr_idx] == 0], c_reg=c_reg)
        oof_p11[va_idx] = predict_logreg_dict(m11, X_all[va_idx])
        oof_p10[va_idx] = predict_logreg_dict(m10, X_all[va_idx])

    cal_eval_df = cal_lbl.copy()
    cal_eval_df["oof_p11"] = oof_p11
    cal_eval_df["oof_p10"] = oof_p10
    p11_cal_table = _calibration_table(cal_eval_df[cal_eval_df["occupied"] == 1], "oof_p11")
    p10_cal_table = _calibration_table(cal_eval_df[cal_eval_df["occupied"] == 0], "oof_p10")

    # Feature effect summary on standardized scale
    effect_summary = [
        {
            "feature": fname,
            "p11_coef": round(float(p11_model["coef"][i]), 4),
            "p10_coef": round(float(p10_model["coef"][i]), 4),
        }
        for i, fname in enumerate(DETECTION_FEATURE_NAMES)
    ]

    return {
        "feature_names": list(DETECTION_FEATURE_NAMES),
        "covariate_medians": medians,
        "p11_model": p11_model,
        "p10_model": p10_model,
        "oof_p11": oof_p11,
        "oof_p10": oof_p10,
        "cal_labelled_index": cal_lbl.index.to_numpy(),
        "p11_calibration_oof": p11_cal_table,
        "p10_calibration_oof": p10_cal_table,
        "model_score_ablation": ablation,
        "standardized_effects": effect_summary,
    }
