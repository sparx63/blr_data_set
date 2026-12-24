"""CAL-only habitat occupancy prior, Bayesian replicate updating, bootstrap CIs & CAL CV validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from src.config_loader import AppConfig
from src.ghost.clean import CleanedGhostDataset
from src.ghost.detection import (
    _fit_scaled_logreg,
    build_detection_matrix,
    fit_cal_detection_models,
    predict_logreg_dict,
    prepare_detection_frame,
)
from src.ghost.split import assert_cal_only, load_frozen_params, save_frozen_params

_WAVE_NUM = {"W0": 0.0, "W1": 1.0, "W2": 2.0, "W3": 3.0}


def build_prior_table(
    sites: pd.DataFrame,
    species: pd.DataFrame,
    hab_by_wave: pd.DataFrame,
) -> pd.DataFrame:
    """Create full (site_id x species_id x wave) covariate frame sorted deterministically."""
    hab_s = hab_by_wave.merge(
        sites[["site_id", "region", "elevation_m", "initial_canopy", "initial_isolation", "audit_cost"]],
        on=["site_id", "region"] if "region" in hab_by_wave.columns else ["site_id"],
        how="left",
    )
    sp_small = species[["species_id", "guild", "audio_suitability", "camera_suitability", "conservation_weight"]].copy()
    hab_s["_key"] = 1
    sp_small["_key"] = 1
    full = hab_s.merge(sp_small, on="_key", how="inner").drop(columns=["_key"])
    return full.sort_values(["site_id", "species_id", "wave"]).reset_index(drop=True)


def build_prior_matrix(df: pd.DataFrame, species_vocab: list[str]) -> np.ndarray:
    """Encode habitat, elevation, region, wave, species, and guild-habitat interaction features."""
    canopy = pd.to_numeric(df["canopy_fraction"], errors="coerce").fillna(0.5).to_numpy(dtype=np.float64)
    frag = pd.to_numeric(df["fragmentation"], errors="coerce").fillna(0.3).to_numpy(dtype=np.float64)
    dist = pd.to_numeric(df["disturbance_index"], errors="coerce").fillna(0.3).to_numpy(dtype=np.float64)
    water = pd.to_numeric(df["water_availability"], errors="coerce").fillna(0.5).to_numpy(dtype=np.float64)
    elev = (pd.to_numeric(df["elevation_m"], errors="coerce").fillna(1200.0).to_numpy(dtype=np.float64)) / 1000.0
    i_can = pd.to_numeric(df["initial_canopy"], errors="coerce").fillna(0.5).to_numpy(dtype=np.float64)
    i_iso = pd.to_numeric(df["initial_isolation"], errors="coerce").fillna(0.4).to_numpy(dtype=np.float64)
    w_idx = df["wave"].map(lambda w: _WAVE_NUM.get(str(w).upper(), 0.0) / 3.0).to_numpy(dtype=np.float64)
    reg_n = (df["region"].astype(str).str.upper() == "NORTH").to_numpy(dtype=np.float64)
    reg_s = (df["region"].astype(str).str.upper() == "SOUTH").to_numpy(dtype=np.float64)

    g = df["guild"].astype(str).str.lower()
    g_canopy_bird = (g == "canopy_bird").to_numpy(dtype=np.float64)
    g_under_bird = (g == "understory_bird").to_numpy(dtype=np.float64)
    g_amph = (g == "amphibian").to_numpy(dtype=np.float64)
    g_noct = (g == "nocturnal_mammal").to_numpy(dtype=np.float64)
    g_ground = (g == "ground_mammal").to_numpy(dtype=np.float64)

    cols = [
        canopy,
        frag,
        dist,
        water,
        elev,
        i_can,
        i_iso,
        w_idx,
        reg_n,
        reg_s,
        g_canopy_bird * canopy,
        g_under_bird * canopy,
        g_amph * water,
        g_noct * dist,
        g_ground * frag,
        g_canopy_bird * elev,
        g_amph * elev,
    ]
    for sp_id in species_vocab[1:]:
        cols.append((df["species_id"].astype(str).str.upper() == sp_id).to_numpy(dtype=np.float64))
    return np.column_stack(cols)


def _bayes_posterior_from_arrays(
    psi0: np.ndarray,
    log_llr_sum: np.ndarray,
) -> np.ndarray:
    p0 = np.clip(psi0, 1e-4, 1.0 - 1e-4)
    logit_p0 = np.log(p0 / (1.0 - p0))
    post_logit = np.clip(logit_p0 + log_llr_sum, -25.0, 25.0)
    return 1.0 / (1.0 + np.exp(-post_logit))


def _aggregate_survey_llr(
    unit_keys_index: dict[tuple[str, str, str], int],
    det_df: pd.DataFrame,
    p11_arr: np.ndarray,
    p10_arr: np.ndarray,
) -> np.ndarray:
    """Sum replicate survey log-likelihood ratios L1/L0 per (site_id, species_id, wave)."""
    n_units = len(unit_keys_index)
    llr_sum = np.zeros(n_units, dtype=np.float64)

    p11 = np.clip(p11_arr, 1e-5, 1.0 - 1e-5)
    p10 = np.clip(p10_arr, 1e-5, 1.0 - 1e-5)
    y = det_df["reported_detection"].to_numpy(dtype=np.float64)
    survey_llr = np.where(y > 0.5, np.log(p11 / p10), np.log((1.0 - p11) / (1.0 - p10)))

    s_ids = det_df["site_id"].astype(str).tolist()
    sp_ids = det_df["species_id"].astype(str).tolist()
    waves = det_df["wave"].astype(str).tolist()
    for i in range(len(det_df)):
        u_idx = unit_keys_index.get((s_ids[i], sp_ids[i], waves[i]))
        if u_idx is not None:
            llr_sum[u_idx] += survey_llr[i]
    return llr_sum


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1] if i == n_bins - 1 else y_prob < bins[i + 1])
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return round(float(ece), 5)


def _check_conditional_independence(
    cal_det_occ: pd.DataFrame,
    oof_p11: np.ndarray,
    oof_p10: np.ndarray,
) -> dict[str, Any]:
    """Empirical dispersion & residual correlation check of P(y | z, x) conditional independence."""
    d = cal_det_occ[cal_det_occ["reported_detection"].notna()].copy()
    p_hat = np.where(d["occupied"].to_numpy() == 1, oof_p11, oof_p10)
    p_hat = np.clip(p_hat, 1e-4, 1.0 - 1e-4)
    y = d["reported_detection"].to_numpy(dtype=np.float64)
    d["std_resid"] = (y - p_hat) / np.sqrt(p_hat * (1.0 - p_hat))
    d["exp_var"] = p_hat * (1.0 - p_hat)
    d["y"] = y
    d["p_hat"] = p_hat

    grp = d.groupby(["site_id", "species_id", "wave"]).agg(
        y_sum=("y", "sum"),
        p_sum=("p_hat", "sum"),
        var_sum=("exp_var", "sum"),
        n=("y", "count"),
        mean_r=("std_resid", "mean"),
    )
    valid = grp[grp["n"] >= 2]
    num_var = float(np.sum((valid["y_sum"] - valid["p_sum"]) ** 2))
    den_var = float(np.sum(valid["var_sum"]))
    dispersion = round(num_var / max(1e-9, den_var), 4)
    # Approximate intraclass residual correlation ICC ~ (dispersion - 1) / (mean_n - 1)
    mean_n = float(valid["n"].mean()) if len(valid) else 2.0
    approx_icc = round(float((dispersion - 1.0) / max(1.0, mean_n - 1.0)), 4)
    return {
        "assumption_statement": (
            "Conditioned on true occupancy z_isw in {0,1} and survey covariates x_iswr, replicate detections y_iswr "
            "are modeled as independent Bernoulli(p11_r if z=1 else p10_r) trials."
        ),
        "n_cal_site_species_wave_groups": len(valid),
        "mean_replicates_per_group": round(mean_n, 2),
        "pearson_chi2_dispersion": dispersion,
        "approx_intraclass_residual_corr": approx_icc,
        "passes_practical_independence": abs(approx_icc) < 0.15,
    }


def _group_coverage_check(
    df_units: pd.DataFrame,
    boot_psi_mat: np.ndarray,
    group_cols: list[str],
    seed: int = 42,
) -> dict[str, Any]:
    """Posterior predictive 95% coverage of aggregated CAL reference occupancy rates."""
    rng = np.random.default_rng(seed)
    # Simulate Bernoulli states across bootstrap draws: (B, N)
    sim_z = (rng.random(boot_psi_mat.shape) < boot_psi_mat).astype(np.float64)

    covered = 0
    total = 0
    for idx_arr in df_units.groupby(group_cols).indices.values():
        if len(idx_arr) < 4:
            continue
        obs_rate = float(df_units["occupied"].iloc[idx_arr].mean())
        sim_rates = sim_z[:, idx_arr].mean(axis=1)
        lo = float(np.percentile(sim_rates, 2.5))
        hi = float(np.percentile(sim_rates, 97.5))
        if lo - 1e-9 <= obs_rate <= hi + 1e-9:
            covered += 1
        total += 1
    return {
        "groups": "/".join(group_cols),
        "n_groups": total,
        "covered": covered,
        "coverage_95": round(covered / max(1, total), 4),
    }


def fit_and_validate_cal(
    cleaned: CleanedGhostDataset, cfg: AppConfig, project_root: Path | None = None
) -> dict[str, Any]:
    """Run leak-proof CAL site-fold CV validation, bootstrap ensemble fit, and save SHA-256 frozen_params.json."""
    root = project_root or Path(__file__).resolve().parents[2]
    cal_sites = cleaned.cal_sites
    species_vocab = sorted(cleaned.species["species_id"].astype(str).str.upper().tolist())
    n_folds = int(cfg.ghost.n_folds)
    n_boot = int(cfg.ghost.n_bootstrap)
    seed = int(cfg.project.seed)

    # Leakage guard: reference_occupancy MUST stay strictly in CAL
    assert_cal_only(cleaned.reference_occupancy, cal_sites, context="fit_and_validate_cal.ref")

    prior_all = build_prior_table(cleaned.sites, cleaned.species, cleaned.habitat_by_wave)
    det_joined = prepare_detection_frame(cleaned.surveys, cleaned.detector_outputs, cleaned.species)
    det_usable = det_joined[det_joined["reported_detection"].notna()].copy()

    # Summarize usable surveys & effort per (site, species, wave) across ALL sites (no ref leakage!)
    srv_summary = (
        det_usable.groupby(["site_id", "species_id", "wave"])
        .agg(
            n_usable_surveys=("survey_id", "count"),
            total_effort=("effort", "sum"),
            raw_det_count=("reported_detection", "sum"),
        )
        .reset_index()
    )
    srv_summary["raw_detection_rate"] = srv_summary["raw_det_count"] / np.maximum(1, srv_summary["n_usable_surveys"])
    prior_all = prior_all.merge(srv_summary, on=["site_id", "species_id", "wave"], how="left")
    for col in ("n_usable_surveys", "raw_det_count"):
        prior_all[col] = prior_all[col].fillna(0).astype(int)
    for col in ("total_effort", "raw_detection_rate"):
        prior_all[col] = prior_all[col].fillna(0.0).astype(float)

    # Strict CAL subset for fitting & CV
    cal_units = (
        prior_all[prior_all["site_id"].isin(set(cal_sites))]
        .merge(cleaned.reference_occupancy, on=["site_id", "species_id", "wave"], how="inner")
        .sort_values(["site_id", "species_id", "wave"])
        .reset_index(drop=True)
    )
    assert_cal_only(cal_units, cal_sites, context="fit_and_validate_cal.cal_units")

    # 1. Fit full CAL detection & prior models + score CAL OOF site-CV for honest validation
    det_fit_info = fit_cal_detection_models(det_joined, cleaned.reference_occupancy, cal_sites, cfg)
    cal_det_full = det_usable[det_usable["site_id"].isin(set(cal_sites))].merge(
        cleaned.reference_occupancy, on=["site_id", "species_id", "wave"], how="inner"
    )
    assert_cal_only(cal_det_full, cal_sites, context="fit_and_validate_cal.cal_det_full")

    indep_check = _check_conditional_independence(
        cal_det_full,
        det_fit_info["oof_p11"],
        det_fit_info["oof_p10"],
    )

    gkf = GroupKFold(n_splits=n_folds)
    X_cal_prior = build_prior_matrix(cal_units, species_vocab)
    y_cal_occ = cal_units["occupied"].astype(int).to_numpy()
    X_cal_det = build_detection_matrix(cal_det_full, det_fit_info["covariate_medians"])
    y_cal_det = cal_det_full["reported_detection"].astype(int).to_numpy()
    z_cal_det = cal_det_full["occupied"].astype(int).to_numpy()

    cal_unit_key = {(r["site_id"], r["species_id"], r["wave"]): i for i, r in cal_units.iterrows()}

    oof_psi0 = np.zeros(len(cal_units), dtype=np.float64)
    oof_psi_post = np.zeros(len(cal_units), dtype=np.float64)

    prior_c = float(cfg.ghost.prior_l2_c)
    det_c = float(cfg.ghost.detection_l2_c)

    cal_det_sites_arr = cal_det_full["site_id"].astype(str).to_numpy()
    cal_unit_sites_arr = cal_units["site_id"].astype(str).to_numpy()

    for _, va_u in gkf.split(X_cal_prior, y_cal_occ, groups=cal_unit_sites_arr):
        va_sites = set(cal_unit_sites_arr[va_u].tolist())
        tr_u = np.array([i for i in range(len(cal_units)) if cal_unit_sites_arr[i] not in va_sites], dtype=int)
        assert set(cal_unit_sites_arr[tr_u]).isdisjoint(va_sites)

        prior_m_fold = _fit_scaled_logreg(X_cal_prior[tr_u], y_cal_occ[tr_u], c_reg=prior_c)
        oof_psi0[va_u] = predict_logreg_dict(prior_m_fold, X_cal_prior[va_u])

        tr_d = np.array([i for i in range(len(cal_det_full)) if cal_det_sites_arr[i] not in va_sites], dtype=int)
        va_d = np.array([i for i in range(len(cal_det_full)) if cal_det_sites_arr[i] in va_sites], dtype=int)

        m11_fold = _fit_scaled_logreg(
            X_cal_det[tr_d][z_cal_det[tr_d] == 1], y_cal_det[tr_d][z_cal_det[tr_d] == 1], c_reg=det_c
        )
        m10_fold = _fit_scaled_logreg(
            X_cal_det[tr_d][z_cal_det[tr_d] == 0], y_cal_det[tr_d][z_cal_det[tr_d] == 0], c_reg=det_c
        )
        p11_va = predict_logreg_dict(m11_fold, X_cal_det[va_d])
        p10_va = predict_logreg_dict(m10_fold, X_cal_det[va_d])

        llr_va = _aggregate_survey_llr(cal_unit_key, cal_det_full.iloc[va_d], p11_va, p10_va)
        oof_psi_post[va_u] = _bayes_posterior_from_arrays(oof_psi0, llr_va)[va_u]

    # 2. Site-cluster bootstrap across the 60 CAL sites ONLY (for frozen parameter ensemble)
    rng = np.random.default_rng(seed)
    cal_unit_by_site = {s: np.where(cal_unit_sites_arr == s)[0] for s in cal_sites}
    cal_det_by_site = {s: np.where(cal_det_sites_arr == s)[0] for s in cal_sites}

    full_prior_model = _fit_scaled_logreg(X_cal_prior, y_cal_occ, c_reg=prior_c)
    boot_models: list[dict[str, Any]] = []
    boot_cal_psi = np.zeros((n_boot, len(cal_units)), dtype=np.float64)

    for b in range(n_boot):
        sampled_sites = rng.choice(cal_sites, size=len(cal_sites), replace=True).tolist()
        assert_cal_only(sampled_sites, cal_sites, context=f"bootstrap_prior_det_{b}")
        u_idxs = np.concatenate([cal_unit_by_site[s] for s in sampled_sites])
        d_idxs = np.concatenate([cal_det_by_site[s] for s in sampled_sites])

        m_prior_b = _fit_scaled_logreg(X_cal_prior[u_idxs], y_cal_occ[u_idxs], c_reg=prior_c)
        zd_b = z_cal_det[d_idxs]
        m_11_b = _fit_scaled_logreg(X_cal_det[d_idxs][zd_b == 1], y_cal_det[d_idxs][zd_b == 1], c_reg=det_c)
        m_10_b = _fit_scaled_logreg(X_cal_det[d_idxs][zd_b == 0], y_cal_det[d_idxs][zd_b == 0], c_reg=det_c)

        boot_models.append({"prior": m_prior_b, "p11": m_11_b, "p10": m_10_b})

        # Compute bootstrap posterior trajectory on CAL for credible intervals & coverage checks
        p0_b = predict_logreg_dict(m_prior_b, X_cal_prior)
        p11_b = predict_logreg_dict(m_11_b, X_cal_det)
        p10_b = predict_logreg_dict(m_10_b, X_cal_det)
        llr_b = _aggregate_survey_llr(cal_unit_key, cal_det_full, p11_b, p10_b)
        boot_cal_psi[b] = _bayes_posterior_from_arrays(p0_b, llr_b)

    # Save SHA-256 verified frozen_params.json strictly from CAL
    frozen_payload = {
        "schema_version": "ghost_v1",
        "cal_sites": cal_sites,
        "species_vocab": species_vocab,
        "covariate_medians": det_fit_info["covariate_medians"],
        "prior_model": full_prior_model,
        "p11_model": det_fit_info["p11_model"],
        "p10_model": det_fit_info["p10_model"],
        "bootstrap_ensemble": boot_models,
        "n_bootstrap": n_boot,
    }
    frozen_path = cfg.paths.resolve(cfg.ghost.frozen_params_json, root=root)
    frozen_hash = save_frozen_params(frozen_payload, frozen_path)

    # Metrics comparing Bayesian posterior vs prior vs Naive raw detection rate on OOF CAL
    cal_units["psi_oof"] = np.round(oof_psi_post, 6)
    cal_units["psi0_oof"] = np.round(oof_psi0, 6)
    cal_units["psi_low"] = np.round(np.percentile(boot_cal_psi, 2.5, axis=0), 6)
    cal_units["psi_high"] = np.round(np.percentile(boot_cal_psi, 97.5, axis=0), 6)
    # Parameter bootstrap epistemic variance + Bernoulli posterior variance summary
    param_var = np.var(boot_cal_psi, axis=0)
    cal_units["posterior_epistemic_var"] = np.round(param_var, 6)
    cal_units["posterior_variance"] = np.round(oof_psi_post * (1.0 - oof_psi_post) + param_var, 6)

    # Also evaluate Naive baseline: any positive detection reported (raw_detection_rate > 0 or continuous rate)
    naive_prob = np.clip(cal_units["raw_detection_rate"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4)

    # Per-wave site-level occupancy RMSE (mean true vs mean predicted across species per site-wave, AND overall wave mean)
    sw_grp = (
        cal_units.groupby(["site_id", "wave"])
        .agg(
            true_occ=("occupied", "mean"),
            post_occ=("psi_oof", "mean"),
            naive_occ=("raw_detection_rate", "mean"),
        )
        .reset_index()
    )
    per_wave_rmse = {}
    for w, g in sw_grp.groupby("wave"):
        per_wave_rmse[str(w)] = {
            "n_sites": len(g),
            "true_mean_occupancy": round(float(g["true_occ"].mean()), 4),
            "bayes_mean_psi": round(float(g["post_occ"].mean()), 4),
            "naive_mean_rate": round(float(g["naive_occ"].mean()), 4),
            "bayes_site_rmse": round(float(np.sqrt(np.mean((g["true_occ"] - g["post_occ"]) ** 2))), 4),
            "naive_site_rmse": round(float(np.sqrt(np.mean((g["true_occ"] - g["naive_occ"]) ** 2))), 4),
        }

    # p11 / p10 OOF recovery error against CAL strata observed rates
    p11_cal = det_fit_info["p11_calibration_oof"]
    p10_cal = det_fit_info["p10_calibration_oof"]
    p11_rec_err = round(float(np.mean([r["abs_error"] for r in p11_cal["by_effort_bin"]])), 4)
    p10_rec_err = round(float(np.mean([r["abs_error"] for r in p10_cal["by_effort_bin"]])), 4)

    cov_sp_wave = _group_coverage_check(cal_units, boot_cal_psi, ["species_id", "wave"], seed=seed)
    cov_reg_wave = _group_coverage_check(cal_units, boot_cal_psi, ["region", "wave"], seed=seed + 1)

    cal_val = {
        "n_cal_sites": len(cal_sites),
        "n_site_species_wave_units": len(cal_units),
        "n_folds": n_folds,
        "n_bootstrap": n_boot,
        "frozen_params_sha256": frozen_hash,
        "bayesian_oof_cv": {
            "brier_score": round(float(brier_score_loss(y_cal_occ, oof_psi_post)), 5),
            "log_loss": round(float(log_loss(y_cal_occ, np.clip(oof_psi_post, 1e-6, 1.0 - 1e-6))), 5),
            "auroc": round(float(roc_auc_score(y_cal_occ, oof_psi_post)), 5),
            "ece": _compute_ece(y_cal_occ, oof_psi_post),
            "mean_site_wave_rmse": round(float(np.sqrt(np.mean((sw_grp["true_occ"] - sw_grp["post_occ"]) ** 2))), 5),
        },
        "prior_only_oof_cv": {
            "brier_score": round(float(brier_score_loss(y_cal_occ, oof_psi0)), 5),
            "auroc": round(float(roc_auc_score(y_cal_occ, oof_psi0)), 5),
        },
        "naive_raw_detection_baseline": {
            "brier_score": round(float(brier_score_loss(y_cal_occ, naive_prob)), 5),
            "auroc": round(float(roc_auc_score(y_cal_occ, naive_prob)), 5),
            "ece": _compute_ece(y_cal_occ, naive_prob),
            "mean_site_wave_rmse": round(float(np.sqrt(np.mean((sw_grp["true_occ"] - sw_grp["naive_occ"]) ** 2))), 5),
        },
        "per_wave_occupancy_and_rmse": per_wave_rmse,
        "interval_coverage": {
            "species_x_wave_95_coverage": cov_sp_wave,
            "region_x_wave_95_coverage": cov_reg_wave,
            "mean_credible_width": round(float(np.mean(cal_units["psi_high"] - cal_units["psi_low"])), 4),
        },
        "detection_recovery": {
            "p11_mean_abs_bin_error": p11_rec_err,
            "p10_mean_abs_bin_error": p10_rec_err,
            "p11_calibration": p11_cal,
            "p10_calibration": p10_cal,
            "model_score_ablation": det_fit_info["model_score_ablation"],
            "standardized_effects": det_fit_info["standardized_effects"],
        },
        "conditional_independence_check": indep_check,
    }

    boot_oof = np.clip(boot_cal_psi - boot_cal_psi.mean(axis=0) + oof_psi_post, 0.0, 1.0)
    return {
        "cal_validation": cal_val,
        "cal_units": cal_units,
        "boot_psi": boot_oof,
        "frozen_path": str(frozen_path),
        "frozen_hash": frozen_hash,
    }


def run_blind_inference_from_frozen(
    cleaned: CleanedGhostDataset,
    cfg: AppConfig,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Run BLIND inference reading ONLY outputs/ghost/frozen_params.json (verifies SHA-256 hash)."""
    root = project_root or Path(__file__).resolve().parents[2]
    frozen_path = cfg.paths.resolve(cfg.ghost.frozen_params_json, root=root)
    frozen = load_frozen_params(frozen_path, verify_hash=True)

    species_vocab = list(frozen["species_vocab"])
    medians = dict(frozen["covariate_medians"])
    blind_sites_set = set(cleaned.blind_sites)

    prior_all = build_prior_table(cleaned.sites, cleaned.species, cleaned.habitat_by_wave)
    blind_units = (
        prior_all[prior_all["site_id"].isin(blind_sites_set)]
        .sort_values(["site_id", "species_id", "wave"])
        .reset_index(drop=True)
    )

    det_joined = prepare_detection_frame(cleaned.surveys, cleaned.detector_outputs, cleaned.species)
    det_blind = det_joined[
        (det_joined["site_id"].isin(blind_sites_set)) & (det_joined["reported_detection"].notna())
    ].copy()

    srv_summary = (
        det_blind.groupby(["site_id", "species_id", "wave"])
        .agg(
            n_usable_surveys=("survey_id", "count"),
            total_effort=("effort", "sum"),
            raw_det_count=("reported_detection", "sum"),
        )
        .reset_index()
    )
    srv_summary["raw_detection_rate"] = srv_summary["raw_det_count"] / np.maximum(1, srv_summary["n_usable_surveys"])
    blind_units = blind_units.merge(srv_summary, on=["site_id", "species_id", "wave"], how="left")
    for col in ("n_usable_surveys", "raw_det_count"):
        blind_units[col] = blind_units[col].fillna(0).astype(int)
    for col in ("total_effort", "raw_detection_rate"):
        blind_units[col] = blind_units[col].fillna(0.0).astype(float)

    X_b_prior = build_prior_matrix(blind_units, species_vocab)
    X_b_det = build_detection_matrix(det_blind, medians)
    u_key = {(r["site_id"], r["species_id"], r["wave"]): i for i, r in blind_units.iterrows()}

    # Point estimate from full frozen CAL models
    p0_pt = predict_logreg_dict(frozen["prior_model"], X_b_prior)
    p11_pt = predict_logreg_dict(frozen["p11_model"], X_b_det)
    p10_pt = predict_logreg_dict(frozen["p10_model"], X_b_det)
    llr_pt = _aggregate_survey_llr(u_key, det_blind, p11_pt, p10_pt)
    psi_pt = _bayes_posterior_from_arrays(p0_pt, llr_pt)

    # Parameter bootstrap ensemble draws (for 95% credible bounds & downstream delta_psi CIs!)
    boot_list = frozen["bootstrap_ensemble"]
    n_b = len(boot_list)
    boot_psi = np.zeros((n_b, len(blind_units)), dtype=np.float64)
    for b, bm in enumerate(boot_list):
        p0_b = predict_logreg_dict(bm["prior"], X_b_prior)
        p11_b = predict_logreg_dict(bm["p11"], X_b_det)
        p10_b = predict_logreg_dict(bm["p10"], X_b_det)
        llr_b = _aggregate_survey_llr(u_key, det_blind, p11_b, p10_b)
        boot_psi[b] = _bayes_posterior_from_arrays(p0_b, llr_b)

    blind_units["psi0"] = np.round(p0_pt, 6)
    blind_units["psi"] = np.round(psi_pt, 6)
    blind_units["psi_low"] = np.round(np.percentile(boot_psi, 2.5, axis=0), 6)
    blind_units["psi_high"] = np.round(np.percentile(boot_psi, 97.5, axis=0), 6)
    param_var = np.var(boot_psi, axis=0)
    blind_units["posterior_epistemic_var"] = np.round(param_var, 6)
    blind_units["posterior_variance"] = np.round(psi_pt * (1.0 - psi_pt) + param_var, 6)

    return {
        "frozen_params_sha256": frozen["sha256_hash"],
        "blind_units": blind_units,
        "boot_psi": boot_psi,
    }
