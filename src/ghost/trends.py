"""Trend estimation (W0+W1 vs W2+W3), 5-class trend classifier, driver attribution & CAL truth eval."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config_loader import AppConfig
from src.ghost.clean import CleanedGhostDataset
from src.ghost.split import assert_cal_only


def classify_trend_rule(
    *,
    naive_delta: float,
    delta_psi: float,
    delta_psi_low: float,
    delta_psi_high: float,
    n_usable_early: int,
    n_usable_late: int,
    cfg: AppConfig,
) -> tuple[str, list[str]]:
    """Deterministic threshold-based trend classifier returning (trend_class, flags)."""
    tcfg = cfg.ghost.trends
    min_n = int(cfg.ghost.min_usable_surveys_per_period)
    naive_tol = float(tcfg.naive_flat_tol)
    min_mag = float(tcfg.min_delta_magnitude)

    flags: list[str] = []
    if n_usable_early < min_n or n_usable_late < min_n:
        return "insufficient_data", ["insufficient_usable_surveys"]

    naive_rose = naive_delta > naive_tol
    naive_dropped = naive_delta < -naive_tol

    sig_loss = (delta_psi_high < 0.0) and (abs(delta_psi) >= min_mag)
    sig_gain = (delta_psi_low > 0.0) and (abs(delta_psi) >= min_mag)

    if sig_loss:
        if naive_rose:
            flags.append("masked_by_false_positives")
        return "GENUINE_LOSS", flags
    if sig_gain:
        return "GENUINE_GAIN", flags

    if naive_dropped:
        return "GHOST_DECLINE", ["effort_or_detectability_artifact"]
    if naive_rose:
        return "FALSE_INCREASE", ["false_positive_or_firmware_drift"]
    return "STABLE", flags


def _compute_driver_attribution(
    cleaned: CleanedGhostDataset,
    units_df: pd.DataFrame,
    cfg: AppConfig,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Compute observed covariate shifts between W0+W1 (early) and W2+W3 (late) per (site, species)."""
    early_w = set(cfg.ghost.trends.early_waves)
    late_w = set(cfg.ghost.trends.late_waves)

    usable = cleaned.surveys[cleaned.surveys["usable_survey"]].copy()
    usable["is_f2"] = (usable["firmware"].astype(str).str.upper() == "F2").astype(float)
    usable["period"] = np.where(
        usable["wave"].isin(early_w), "early", np.where(usable["wave"].isin(late_w), "late", "other")
    )
    srv_p = (
        usable[usable["period"].isin({"early", "late"})]
        .groupby(["site_id", "period"])
        .agg(
            effort_mean=("effort", "mean"),
            f2_share=("is_f2", "mean"),
            noise_mean=("noise_index", "mean"),
            rain_mean=("rain_index", "mean"),
            obst_mean=("obstruction_index", "mean"),
        )
        .unstack("period")
    )

    psi0_col = "psi0_oof" if "psi0_oof" in units_df.columns else "psi0"
    u_e = units_df[units_df["wave"].isin(early_w)].groupby(["site_id", "species_id"])[psi0_col].mean()
    u_l = units_df[units_df["wave"].isin(late_w)].groupby(["site_id", "species_id"])[psi0_col].mean()

    drivers: dict[tuple[str, str], dict[str, Any]] = {}
    for sid, spid in zip(units_df["site_id"], units_df["species_id"]):
        if (sid, spid) in drivers:
            continue
        if sid in srv_p.index:
            eff_d = float(
                srv_p.loc[sid].get(("effort_mean", "late"), 0.0) - srv_p.loc[sid].get(("effort_mean", "early"), 0.0)
            )
            f2_d = float(srv_p.loc[sid].get(("f2_share", "late"), 0.0) - srv_p.loc[sid].get(("f2_share", "early"), 0.0))
            noise_d = float(
                srv_p.loc[sid].get(("noise_mean", "late"), 0.0) - srv_p.loc[sid].get(("noise_mean", "early"), 0.0)
            )
            if np.isnan(noise_d):
                noise_d = 0.0
        else:
            eff_d, f2_d, noise_d = 0.0, 0.0, 0.0

        hab_d = float(u_l.get((sid, spid), 0.5) - u_e.get((sid, spid), 0.5))
        mag_map = {
            "effort_change": abs(eff_d),
            "firmware_f2_shift": abs(f2_d) * 0.5,
            "noise_change": abs(noise_d) * 0.5,
            "habitat_prior_shift": abs(hab_d),
        }
        primary = max(mag_map.items(), key=lambda kv: kv[1])[0]
        drivers[(sid, spid)] = {
            "effort_delta": round(eff_d, 4),
            "firmware_f2_delta": round(f2_d, 4),
            "noise_delta": round(noise_d, 4),
            "habitat_psi0_delta": round(hab_d, 4),
            "primary_observed_driver": primary,
        }
    return drivers


def compute_period_trends(
    *,
    units_df: pd.DataFrame,
    boot_psi_draws: np.ndarray | None,
    cleaned: CleanedGhostDataset,
    cfg: AppConfig,
    psi_col: str = "psi",
    seed_offset: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute per (site, species) and aggregated species/region/guild early-vs-late trends with CIs."""
    early_w = set(cfg.ghost.trends.early_waves)
    late_w = set(cfg.ghost.trends.late_waves)
    n_draws = int(cfg.ghost.posterior_draws)
    rng = np.random.default_rng(int(cfg.project.seed) + seed_offset)

    # Index lookup into units_df rows for fast early/late slicing
    units = units_df.reset_index(drop=True)
    drivers_map = _compute_driver_attribution(cleaned, units, cfg)

    sp_meta = cleaned.species.set_index("species_id").to_dict(orient="index")
    site_meta = cleaned.sites.set_index("site_id").to_dict(orient="index")

    rows: list[dict[str, Any]] = []
    # Also retain per-pair simulated delta draws for clean exact group CI aggregation
    pair_draws_list: list[np.ndarray] = []

    for (sid, spid), idxs in units.groupby(["site_id", "species_id"], sort=True).indices.items():
        sub = units.iloc[idxs]
        e_mask = sub["wave"].isin(early_w).to_numpy()
        l_mask = sub["wave"].isin(late_w).to_numpy()
        e_idxs = idxs[e_mask]
        l_idxs = idxs[l_mask]

        psi_e = float(units.iloc[e_idxs][psi_col].mean()) if len(e_idxs) else 0.5
        psi_l = float(units.iloc[l_idxs][psi_col].mean()) if len(l_idxs) else 0.5
        delta_psi = psi_l - psi_e

        # Usable survey-weighted raw detection rate per period
        n_use_e = int(units.iloc[e_idxs]["n_usable_surveys"].sum())
        n_use_l = int(units.iloc[l_idxs]["n_usable_surveys"].sum())
        det_e = float(units.iloc[e_idxs]["raw_det_count"].sum())
        det_l = float(units.iloc[l_idxs]["raw_det_count"].sum())
        naive_e = det_e / max(1, n_use_e)
        naive_l = det_l / max(1, n_use_l)
        naive_delta = naive_l - naive_e

        # Posterior + parameter bootstrap draws for occupancy probability delta
        if boot_psi_draws is not None and len(e_idxs) and len(l_idxs):
            b_idx = rng.integers(0, boot_psi_draws.shape[0], size=n_draws)
            p_e_b = boot_psi_draws[b_idx][:, e_idxs].mean(axis=1)
            p_l_b = boot_psi_draws[b_idx][:, l_idxs].mean(axis=1)
            # Combine bootstrap parameter uncertainty + local binomial posterior state variance
            # Finite-period uncertainty shrinks cleanly with usable surveys and separation
            pe_arr = np.clip(units.iloc[e_idxs][psi_col].to_numpy(), 1e-4, 1.0 - 1e-4)
            pl_arr = np.clip(units.iloc[l_idxs][psi_col].to_numpy(), 1e-4, 1.0 - 1e-4)
            var_e = float(np.mean(pe_arr * (1.0 - pe_arr)) / max(1, len(e_idxs)))
            var_l = float(np.mean(pl_arr * (1.0 - pl_arr)) / max(1, len(l_idxs)))
            # Only add residual ambiguity variance proportional to unexplained state uncertainty (psi*(1-psi))
            draws_e = np.clip(p_e_b + rng.normal(0.0, np.sqrt(var_e * 0.25), size=n_draws), 0.0, 1.0)
            draws_l = np.clip(p_l_b + rng.normal(0.0, np.sqrt(var_l * 0.25), size=n_draws), 0.0, 1.0)
            delta_draws = draws_l - draws_e
        else:
            delta_draws = np.full(n_draws, delta_psi, dtype=np.float64)

        ci_lo = float(np.percentile(delta_draws, 2.5))
        ci_hi = float(np.percentile(delta_draws, 97.5))
        prob_loss = float(np.mean(delta_draws < -float(cfg.ghost.trends.min_delta_magnitude)))
        prob_gain = float(np.mean(delta_draws > float(cfg.ghost.trends.min_delta_magnitude)))

        t_cls, flags = classify_trend_rule(
            naive_delta=naive_delta,
            delta_psi=delta_psi,
            delta_psi_low=ci_lo,
            delta_psi_high=ci_hi,
            n_usable_early=n_use_e,
            n_usable_late=n_use_l,
            cfg=cfg,
        )
        drv = drivers_map.get((sid, spid), {})
        s_info = site_meta.get(sid, {})
        sp_info = sp_meta.get(spid, {})

        rows.append(
            {
                "site_id": sid,
                "species_id": spid,
                "region": str(s_info.get("region") or "UNKNOWN"),
                "guild": str(sp_info.get("guild") or "unknown"),
                "conservation_weight": float(sp_info.get("conservation_weight") or 1.0),
                "n_usable_early": n_use_e,
                "n_usable_late": n_use_l,
                "naive_early": round(naive_e, 4),
                "naive_late": round(naive_l, 4),
                "naive_delta": round(naive_delta, 4),
                "psi_early": round(psi_e, 4),
                "psi_late": round(psi_l, 4),
                "delta_psi": round(delta_psi, 4),
                "delta_psi_low": round(ci_lo, 4),
                "delta_psi_high": round(ci_hi, 4),
                "delta_psi_std": round(float(np.std(delta_draws)), 4),
                "prob_genuine_loss": round(prob_loss, 4),
                "prob_genuine_gain": round(prob_gain, 4),
                "trend_disagreement": round(abs(naive_delta - delta_psi), 4),
                "trend_class": t_cls,
                "flags": flags,
                "masked_by_false_positives": "masked_by_false_positives" in flags,
                "driver_attribution": drv,
            }
        )
        pair_draws_list.append(delta_draws)

    trend_df = pd.DataFrame(rows)
    draws_mat = np.stack(pair_draws_list, axis=0) if pair_draws_list else np.zeros((0, n_draws))

    def _agg_by(col: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for grp_val, idxs_g in trend_df.groupby(col, sort=True).indices.items():
            sub_g = trend_df.iloc[idxs_g]
            d_mean = draws_mat[idxs_g].mean(axis=0) if len(idxs_g) else np.zeros(n_draws)
            out.append(
                {
                    col: str(grp_val),
                    "n_site_species": len(sub_g),
                    "naive_delta_mean": round(float(sub_g["naive_delta"].mean()), 4),
                    "delta_psi_mean": round(float(sub_g["delta_psi"].mean()), 4),
                    "delta_psi_ci95": [
                        round(float(np.percentile(d_mean, 2.5)), 4),
                        round(float(np.percentile(d_mean, 97.5)), 4),
                    ],
                    "class_counts": {str(k): int(v) for k, v in sub_g["trend_class"].value_counts().items()},
                }
            )
        return out

    aggregates = {
        "class_counts": {str(k): int(v) for k, v in trend_df["trend_class"].value_counts().items()},
        "masked_by_false_positives_count": int(trend_df["masked_by_false_positives"].sum()),
        "by_species": _agg_by("species_id"),
        "by_region": _agg_by("region"),
        "by_guild": _agg_by("guild"),
    }
    return trend_df, aggregates


def evaluate_cal_trends_against_truth(
    *,
    cal_trend_df: pd.DataFrame,
    ref_occupancy: pd.DataFrame,
    cal_sites: list[str],
    cfg: AppConfig,
) -> dict[str, Any]:
    """Score classified CAL trends and naive-trend classifier against reference_occupancy truth."""
    assert_cal_only(ref_occupancy, cal_sites, context="evaluate_cal_trends_against_truth")
    early_w = set(cfg.ghost.trends.early_waves)
    late_w = set(cfg.ghost.trends.late_waves)
    naive_tol = float(cfg.ghost.trends.naive_flat_tol)
    min_mag = float(cfg.ghost.trends.min_delta_magnitude)

    e_true = ref_occupancy[ref_occupancy["wave"].isin(early_w)].groupby(["site_id", "species_id"])["occupied"].mean()
    l_true = ref_occupancy[ref_occupancy["wave"].isin(late_w)].groupby(["site_id", "species_id"])["occupied"].mean()
    truth_df = pd.DataFrame({"true_early": e_true, "true_late": l_true}).reset_index()
    truth_df["true_delta"] = truth_df["true_late"] - truth_df["true_early"]
    truth_df["true_direction"] = np.where(
        truth_df["true_delta"] < -min_mag,
        "LOSS",
        np.where(truth_df["true_delta"] > min_mag, "GAIN", "STABLE"),
    )

    m = cal_trend_df.merge(truth_df, on=["site_id", "species_id"], how="inner")
    assert_cal_only(m, cal_sites, context="evaluate_cal_trends_against_truth.merged")

    # Map our 5-class trend predictions to directional {LOSS, STABLE, GAIN} (insufficient_data -> STABLE)
    pred_dir = (
        m["trend_class"]
        .map(
            {
                "GENUINE_LOSS": "LOSS",
                "GENUINE_GAIN": "GAIN",
                "GHOST_DECLINE": "STABLE",
                "FALSE_INCREASE": "STABLE",
                "STABLE": "STABLE",
                "insufficient_data": "STABLE",
            }
        )
        .fillna("STABLE")
    )
    naive_dir = np.where(
        m["naive_delta"] < -naive_tol,
        "LOSS",
        np.where(m["naive_delta"] > naive_tol, "GAIN", "STABLE"),
    )

    labels = ["LOSS", "STABLE", "GAIN"]
    y_true = m["true_direction"].tolist()
    y_bayes = pred_dir.tolist()
    y_naive = naive_dir.tolist()

    cm_bayes = confusion_matrix(y_true, y_bayes, labels=labels).tolist()
    cm_naive = confusion_matrix(y_true, y_naive, labels=labels).tolist()

    p_b, r_b, f_b, sup = precision_recall_fscore_support(y_true, y_bayes, labels=labels, zero_division=0)
    p_n, r_n, f_n, _ = precision_recall_fscore_support(y_true, y_naive, labels=labels, zero_division=0)

    per_class = {}
    for i, lbl in enumerate(labels):
        per_class[lbl] = {
            "n_true": int(sup[i]),
            "bayes_precision": round(float(p_b[i]), 4),
            "bayes_recall": round(float(r_b[i]), 4),
            "bayes_f1": round(float(f_b[i]), 4),
            "naive_precision": round(float(p_n[i]), 4),
            "naive_recall": round(float(r_n[i]), 4),
            "naive_f1": round(float(f_n[i]), 4),
        }

    # Diagnostic check of 5-class artifacts on CAL truth
    ghost_dec_sub = m[m["trend_class"] == "GHOST_DECLINE"]
    false_inc_sub = m[m["trend_class"] == "FALSE_INCREASE"]
    masked_sub = m[m["masked_by_false_positives"]]

    return {
        "n_site_species": len(m),
        "labels": labels,
        "bayes_accuracy": round(float(accuracy_score(y_true, y_bayes)), 4),
        "naive_accuracy": round(float(accuracy_score(y_true, y_naive)), 4),
        "bayes_confusion_matrix": cm_bayes,
        "naive_confusion_matrix": cm_naive,
        "per_class": per_class,
        "five_class_counts_on_cal": {str(k): int(v) for k, v in m["trend_class"].value_counts().items()},
        "artifact_diagnostics": {
            "ghost_decline_count": len(ghost_dec_sub),
            "ghost_decline_true_stable_share": round(float((ghost_dec_sub["true_direction"] == "STABLE").mean()), 4)
            if len(ghost_dec_sub)
            else None,
            "false_increase_count": len(false_inc_sub),
            "false_increase_true_non_gain_share": round(float((false_inc_sub["true_direction"] != "GAIN").mean()), 4)
            if len(false_inc_sub)
            else None,
            "masked_by_fp_count": len(masked_sub),
            "masked_by_fp_true_loss_share": round(float((masked_sub["true_direction"] == "LOSS").mean()), 4)
            if len(masked_sub)
            else None,
        },
        "cal_trend_truth_merged": m,
    }
