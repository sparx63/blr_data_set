"""Field-verification site selection via scipy.optimize.milp + CAL pseudo-blind validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from src.config_loader import AppConfig
from src.ghost.split import assert_cal_only


def compute_site_verification_values(
    trend_df: pd.DataFrame,
    sites_df: pd.DataFrame,
    cfg: AppConfig,
) -> pd.DataFrame:
    """Compute per-site expected field-verification value strictly from posterior quantities."""
    ocfg = cfg.ghost.optimizer
    w_loss = float(ocfg.loss_prob_weight)
    w_unc = float(ocfg.uncertainty_weight)
    w_dis = float(ocfg.disagreement_weight)

    t = trend_df.copy()
    t["unc_norm"] = np.clip(2.0 * pd.to_numeric(t["delta_psi_std"], errors="coerce").fillna(0.0), 0.0, 1.0)
    t["dis_norm"] = np.clip(pd.to_numeric(t["trend_disagreement"], errors="coerce").fillna(0.0), 0.0, 1.0)
    t["loss_prob"] = np.clip(pd.to_numeric(t["prob_genuine_loss"], errors="coerce").fillna(0.0), 0.0, 1.0)
    t["naive_loss_signal"] = np.clip(-pd.to_numeric(t["naive_delta"], errors="coerce").fillna(0.0), 0.0, 1.0)
    cw = pd.to_numeric(t["conservation_weight"], errors="coerce").fillna(1.0)

    t["species_ev"] = cw * (w_loss * t["loss_prob"] + w_unc * t["unc_norm"] + w_dis * t["dis_norm"])
    t["naive_species_ev"] = cw * t["naive_loss_signal"]

    site_agg = (
        t.groupby("site_id")
        .agg(
            expected_value=("species_ev", "sum"),
            naive_value=("naive_species_ev", "sum"),
            loss_prob_sum=("loss_prob", "sum"),
            uncertainty_mean=("unc_norm", "mean"),
            disagreement_mean=("dis_norm", "mean"),
            n_genuine_loss=("trend_class", lambda s: int((s == "GENUINE_LOSS").sum())),
            n_ghost_decline=("trend_class", lambda s: int((s == "GHOST_DECLINE").sum())),
            n_false_increase=("trend_class", lambda s: int((s == "FALSE_INCREASE").sum())),
            n_masked_fp=("masked_by_false_positives", lambda s: int(s.sum())),
        )
        .reset_index()
    )

    # Top focal species per site for human rationale
    top_sp_map: dict[str, list[dict[str, Any]]] = {}
    for sid, grp in t.groupby("site_id"):
        top = grp.sort_values("species_ev", ascending=False).head(3)
        top_sp_map[str(sid)] = [
            {
                "species_id": str(r["species_id"]),
                "trend_class": str(r["trend_class"]),
                "delta_psi": round(float(r["delta_psi"]), 3),
                "naive_delta": round(float(r["naive_delta"]), 3),
                "prob_genuine_loss": round(float(r["prob_genuine_loss"]), 3),
                "species_ev": round(float(r["species_ev"]), 3),
            }
            for _, r in top.iterrows()
        ]

    merged = (
        sites_df[sites_df["site_id"].isin(set(site_agg["site_id"]))]
        .merge(site_agg, on="site_id", how="inner")
        .sort_values("site_id")
        .reset_index(drop=True)
    )
    merged["expected_value"] = merged["expected_value"].round(4)
    merged["naive_value"] = merged["naive_value"].round(4)
    merged["value_per_cost"] = (merged["expected_value"] / np.maximum(1.0, merged["audit_cost"])).round(4)
    merged["top_drivers"] = merged["site_id"].map(lambda s: top_sp_map.get(str(s), []))
    return merged


def solve_verification_milp(
    site_table: pd.DataFrame,
    *,
    budget: int,
    min_per_region: int,
    value_col: str = "expected_value",
) -> dict[str, Any]:
    """Exact binary MILP maximising sum(value_i * x_i) s.t. budget and per-region minimums."""
    df = site_table.sort_values("site_id").reset_index(drop=True)
    n = len(df)
    costs = df["audit_cost"].to_numpy(dtype=np.float64)
    vals = df[value_col].to_numpy(dtype=np.float64)
    regions = sorted(df["region"].astype(str).unique().tolist())

    rows_a: list[np.ndarray] = [costs]
    lb_list: list[float] = [-np.inf]
    ub_list: list[float] = [float(budget)]

    for reg in regions:
        mask = (df["region"].astype(str) == reg).to_numpy(dtype=np.float64)
        rows_a.append(mask)
        lb_list.append(float(min_per_region))
        ub_list.append(np.inf)

    A = np.vstack(rows_a)
    constraints = LinearConstraint(A, np.asarray(lb_list, dtype=np.float64), np.asarray(ub_list, dtype=np.float64))
    res = milp(
        c=-vals,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=constraints,
    )
    if not res.success:
        raise RuntimeError(f"MILP optimization failed: {res.message}")

    chosen_mask = np.rint(res.x).astype(int) == 1
    chosen = df[chosen_mask].copy().sort_values(value_col, ascending=False).reset_index(drop=True)
    reg_counts = {reg: int((chosen["region"].astype(str) == reg).sum()) for reg in regions}
    total_cost = int(chosen["audit_cost"].sum())

    checks = {
        "budget_ok": total_cost <= int(budget),
        "all_regions_ok": all(cnt >= int(min_per_region) for cnt in reg_counts.values()),
        "total_cost": total_cost,
        "budget_limit": int(budget),
        "min_per_region_required": int(min_per_region),
        "region_counts": reg_counts,
    }
    return {
        "status": "optimal",
        "selected_df": chosen,
        "selected_site_ids": chosen["site_id"].tolist(),
        "total_expected_value": round(float(chosen[value_col].sum()), 4),
        "total_cost": total_cost,
        "region_counts": reg_counts,
        "constraints_check": checks,
    }


def _greedy_feasible_selection(
    site_table: pd.DataFrame,
    *,
    budget: int,
    min_per_region: int,
    score_col: str = "value_per_cost",
) -> dict[str, Any]:
    """Region-floor + value-density greedy baseline respecting exact same constraints."""
    df = site_table.sort_values("site_id").reset_index(drop=True)
    regions = sorted(df["region"].astype(str).unique().tolist())
    chosen_ids: set[str] = set()
    spent = 0

    # First satisfy regional minimums greedily by best score_col within affordable headroom
    for reg in regions:
        reg_df = df[df["region"].astype(str) == reg].sort_values(
            ["audit_cost", score_col]
            if df[df["region"].astype(str) == reg]["audit_cost"].min() * len(regions) * min_per_region > budget
            else [score_col, "audit_cost"],
            ascending=[True, False]
            if df[df["region"].astype(str) == reg]["audit_cost"].min() * len(regions) * min_per_region > budget
            else [False, True],
        )
        cnt = 0
        for _, r in reg_df.iterrows():
            if cnt >= min_per_region:
                break
            c = int(r["audit_cost"])
            # Ensure remaining regions still have affordable spots
            rem_reg = max(0, len(regions) - regions.index(reg) - 1) * min_per_region
            if spent + c + rem_reg <= budget:
                chosen_ids.add(str(r["site_id"]))
                spent += c
                cnt += 1

    # Fill remaining budget greedily by descending score_col
    for _, r in df.sort_values([score_col, "audit_cost"], ascending=[False, True]).iterrows():
        sid = str(r["site_id"])
        if sid in chosen_ids:
            continue
        c = int(r["audit_cost"])
        if spent + c <= budget:
            chosen_ids.add(sid)
            spent += c

    chosen = df[df["site_id"].isin(chosen_ids)].copy()
    return {
        "selected_site_ids": sorted(chosen_ids),
        "total_cost": int(chosen["audit_cost"].sum()),
        "total_expected_value": round(float(chosen["expected_value"].sum()), 4),
        "region_counts": {reg: int((chosen["region"].astype(str) == reg).sum()) for reg in regions},
    }


def _site_rationale(row: pd.Series) -> str:
    tops = row["top_drivers"]
    top_str = ", ".join(
        f"{t['species_id']} ({t['trend_class']}, d_psi={t['delta_psi']:+.2f}, naive={t['naive_delta']:+.2f}, p_loss={t['prob_genuine_loss']:.2f})"
        for t in tops[:2]
    )
    return (
        f"{row['site_id']} [{row['region']}, cost={int(row['audit_cost'])}, EV={row['expected_value']:.2f}]: "
        f"genuine_losses={int(row['n_genuine_loss'])}, ghost_declines={int(row['n_ghost_decline'])}, "
        f"false_increases={int(row['n_false_increase'])}; priority drivers: {top_str}."
    )


def optimize_verification_plan(
    *,
    trend_df: pd.DataFrame,
    sites_df: pd.DataFrame,
    cfg: AppConfig,
) -> dict[str, Any]:
    """Run MILP verification selection + Greedy and Naive-trend alternatives."""
    ocfg = cfg.ghost.optimizer
    budget = int(ocfg.budget)
    min_reg = int(ocfg.min_per_region)

    site_vals = compute_site_verification_values(trend_df, sites_df, cfg)
    milp_res = solve_verification_milp(site_vals, budget=budget, min_per_region=min_reg, value_col="expected_value")
    greedy_res = _greedy_feasible_selection(
        site_vals, budget=budget, min_per_region=min_reg, score_col="value_per_cost"
    )

    # Naive-trend baseline maximises naive apparent-loss sum under the same MILP constraints
    naive_milp = solve_verification_milp(site_vals, budget=budget, min_per_region=min_reg, value_col="naive_value")
    naive_chosen = naive_milp["selected_df"]

    selected_rows = []
    for _, r in milp_res["selected_df"].iterrows():
        selected_rows.append(
            {
                "site_id": str(r["site_id"]),
                "region": str(r["region"]),
                "audit_cost": int(r["audit_cost"]),
                "expected_value": float(r["expected_value"]),
                "value_per_cost": float(r["value_per_cost"]),
                "n_genuine_loss": int(r["n_genuine_loss"]),
                "n_ghost_decline": int(r["n_ghost_decline"]),
                "n_false_increase": int(r["n_false_increase"]),
                "n_masked_fp": int(r["n_masked_fp"]),
                "top_drivers": r["top_drivers"],
                "rationale": _site_rationale(r),
            }
        )

    return {
        "formula_doc": (
            "value_i = sum_s conservation_weight(s) * [w_loss * P(GENUINE_LOSS_is) "
            "+ w_unc * min(1, 2*std(delta_psi_is)) + w_dis * min(1, |naive_delta_is - delta_psi_is|)]"
        ),
        "weights": {
            "loss_prob_weight": float(ocfg.loss_prob_weight),
            "uncertainty_weight": float(ocfg.uncertainty_weight),
            "disagreement_weight": float(ocfg.disagreement_weight),
        },
        "n_candidate_sites": len(site_vals),
        "selected_count": len(selected_rows),
        "total_cost": milp_res["total_cost"],
        "total_expected_value": milp_res["total_expected_value"],
        "region_counts": milp_res["region_counts"],
        "constraints_check": milp_res["constraints_check"],
        "selected_sites": selected_rows,
        "alternatives": {
            "greedy_value_per_cost": greedy_res,
            "naive_trend_baseline": {
                "selected_site_ids": naive_milp["selected_site_ids"],
                "total_cost": naive_milp["total_cost"],
                "total_expected_value": round(float(naive_chosen["expected_value"].sum()), 4),
                "region_counts": naive_milp["region_counts"],
            },
        },
        "all_candidate_site_values": site_vals[
            [
                "site_id",
                "region",
                "audit_cost",
                "expected_value",
                "value_per_cost",
                "naive_value",
                "n_genuine_loss",
                "n_ghost_decline",
                "n_false_increase",
            ]
        ].to_dict(orient="records"),
    }


def validate_optimizer_on_cal(
    *,
    cal_trend_df: pd.DataFrame,
    ref_occupancy: pd.DataFrame,
    sites_df: pd.DataFrame,
    cal_sites: list[str],
    cfg: AppConfig,
) -> dict[str, Any]:
    """Pseudo-blind validation on CAL: evaluate share of true losses captured under budget & region floors."""
    assert_cal_only(ref_occupancy, cal_sites, context="validate_optimizer_on_cal")
    early_w = set(cfg.ghost.trends.early_waves)
    late_w = set(cfg.ghost.trends.late_waves)
    min_mag = float(cfg.ghost.trends.min_delta_magnitude)

    e_true = ref_occupancy[ref_occupancy["wave"].isin(early_w)].groupby(["site_id", "species_id"])["occupied"].mean()
    l_true = ref_occupancy[ref_occupancy["wave"].isin(late_w)].groupby(["site_id", "species_id"])["occupied"].mean()
    tdf = pd.DataFrame({"te": e_true, "tl": l_true}).reset_index()
    tdf = tdf.merge(
        cal_trend_df[["site_id", "species_id", "conservation_weight"]].drop_duplicates(),
        on=["site_id", "species_id"],
        how="left",
    )
    tdf["is_true_loss"] = ((tdf["tl"] - tdf["te"]) < -min_mag).astype(int)
    tdf["true_loss_w"] = tdf["is_true_loss"] * tdf["conservation_weight"]

    site_truth = tdf.groupby("site_id").agg(
        true_loss_count=("is_true_loss", "sum"),
        true_loss_weighted=("true_loss_w", "sum"),
    )
    tot_losses = max(1, int(site_truth["true_loss_count"].sum()))
    tot_w_losses = max(1e-6, float(site_truth["true_loss_weighted"].sum()))

    cal_opt = optimize_verification_plan(
        trend_df=cal_trend_df, sites_df=sites_df[sites_df["site_id"].isin(set(cal_sites))], cfg=cfg
    )
    milp_ids = [s["site_id"] for s in cal_opt["selected_sites"]]
    greedy_ids = cal_opt["alternatives"]["greedy_value_per_cost"]["selected_site_ids"]
    naive_ids = cal_opt["alternatives"]["naive_trend_baseline"]["selected_site_ids"]

    def _capture(ids: list[str], pred_loss_flag_col: str | None = None) -> dict[str, Any]:
        id_set = set(ids)
        sub = site_truth.loc[site_truth.index.isin(id_set)]
        prec = None
        if pred_loss_flag_col is not None:
            ct = cal_trend_df[cal_trend_df["site_id"].isin(id_set)].merge(
                tdf[["site_id", "species_id", "is_true_loss"]], on=["site_id", "species_id"], how="left"
            )
            if pred_loss_flag_col == "bayes":
                flagged = ct[ct["trend_class"] == "GENUINE_LOSS"]
            else:
                flagged = ct[ct["naive_delta"] < -float(cfg.ghost.trends.naive_flat_tol)]
            prec = round(float(flagged["is_true_loss"].mean()), 4) if len(flagged) else None
        return {
            "n_sites": len(ids),
            "true_losses_captured": int(sub["true_loss_count"].sum()),
            "true_loss_capture_share": round(float(sub["true_loss_count"].sum() / tot_losses), 4),
            "weighted_loss_capture_share": round(float(sub["true_loss_weighted"].sum() / tot_w_losses), 4),
            "flagged_loss_precision_on_selected": prec,
        }

    # Seeded random feasible portfolios (200 draws respecting exact budget & >=2/region)
    rng = np.random.default_rng(int(cfg.project.seed) + 77)
    budget = int(cfg.ghost.optimizer.budget)
    min_reg = int(cfg.ghost.optimizer.min_per_region)
    cal_sub_sites = sites_df[sites_df["site_id"].isin(set(cal_sites))].copy()
    regions = sorted(cal_sub_sites["region"].astype(str).unique().tolist())

    rand_shares = []
    rand_w_shares = []
    for _ in range(200):
        chosen: set[str] = set()
        spent = 0
        for reg in regions:
            pool = cal_sub_sites[cal_sub_sites["region"] == reg].sample(
                frac=1.0, random_state=int(rng.integers(0, 10**6))
            )
            cnt = 0
            for _, r in pool.iterrows():
                if cnt >= min_reg:
                    break
                if spent + int(r["audit_cost"]) <= budget:
                    chosen.add(str(r["site_id"]))
                    spent += int(r["audit_cost"])
                    cnt += 1
        rem_pool = cal_sub_sites[~cal_sub_sites["site_id"].isin(chosen)].sample(
            frac=1.0, random_state=int(rng.integers(0, 10**6))
        )
        for _, r in rem_pool.iterrows():
            if spent + int(r["audit_cost"]) <= budget:
                chosen.add(str(r["site_id"]))
                spent += int(r["audit_cost"])
        sub = site_truth.loc[site_truth.index.isin(chosen)]
        rand_shares.append(float(sub["true_loss_count"].sum() / tot_losses))
        rand_w_shares.append(float(sub["true_loss_weighted"].sum() / tot_w_losses))

    return {
        "n_cal_sites": len(cal_sites),
        "total_true_losses_in_cal": tot_losses,
        "total_weighted_losses_in_cal": round(tot_w_losses, 2),
        "milp_posterior": _capture(milp_ids, "bayes"),
        "greedy_posterior": _capture(greedy_ids, "bayes"),
        "naive_trend_milp": _capture(naive_ids, "naive"),
        "random_feasible_mean": {
            "true_loss_capture_share": round(float(np.mean(rand_shares)), 4),
            "weighted_loss_capture_share": round(float(np.mean(rand_w_shares)), 4),
            "std_capture_share": round(float(np.std(rand_shares)), 4),
        },
    }
