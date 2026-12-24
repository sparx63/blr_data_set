"""CLI & offline runner for Bonus Mission: The Ghost Population (`python -m src.ghost.run`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import AppConfig, load_config
from src.ghost.clean import clean_ghost_data
from src.ghost.occupancy import fit_and_validate_cal, run_blind_inference_from_frozen
from src.ghost.optimizer import optimize_verification_plan, validate_optimizer_on_cal
from src.ghost.split import build_cal_blind_split
from src.ghost.trends import compute_period_trends, evaluate_cal_trends_against_truth
from src.review.store import AUDIT_TRAIL_REL, _read_jsonl

_DISCLOSURE_NOTE = (
    "All occupancy estimates, credible intervals, trend classifications, and driver attributions "
    "reflect probabilistic model estimates and observed covariate associations rather than confirmed causal proof."
)


def append_ghost_trends_audit(
    *,
    trend_df_all,
    frozen_sha256: str,
    cfg: AppConfig,
    root: Path,
    run_id: str,
) -> dict[str, Any]:
    """Append immutable Ghost trend classification records into outputs/audit_trail.jsonl."""
    audit_path = root / AUDIT_TRAIL_REL
    existing = _read_jsonl(audit_path)
    seen_sigs = {str(r.get("decision_sig") or "") for r in existing}
    now_iso = datetime.now(UTC).isoformat(timespec="seconds")

    appended = 0
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with open(audit_path, "a", encoding="utf-8") as f:
        for _, r in trend_df_all.iterrows():
            oid = f"GHOST_{r['site_id']}_{r['species_id']}"
            sig_payload = {
                "obs_id": oid,
                "split": str(r["split"]),
                "trend_class": str(r["trend_class"]),
                "delta_psi": float(r["delta_psi"]),
                "naive_delta": float(r["naive_delta"]),
                "frozen_sha256": frozen_sha256,
            }
            dsig = hashlib.sha256(json.dumps(sig_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
            if dsig in seen_sigs:
                continue
            seen_sigs.add(dsig)
            entry = {
                "record_type": "ghost_trend_classification",
                "event_id": f"aud_{dsig}",
                "decision_sig": dsig,
                "run_id": run_id,
                "recorded_at": now_iso,
                "obs_id": oid,
                "split": str(r["split"]),
                "site_id": str(r["site_id"]),
                "species_id": str(r["species_id"]),
                "region": str(r["region"]),
                "guild": str(r["guild"]),
                "models_and_versions": {
                    "module": "src.ghost",
                    "frozen_params_sha256": frozen_sha256,
                    "seed": int(cfg.project.seed),
                },
                "final_decision": {
                    "trend_class": str(r["trend_class"]),
                    "delta_psi": float(r["delta_psi"]),
                    "delta_psi_ci95": [float(r["delta_psi_low"]), float(r["delta_psi_high"])],
                    "naive_delta": float(r["naive_delta"]),
                    "flags": list(r["flags"]),
                    "driver_attribution": dict(r["driver_attribution"]),
                    "epistemic_note": _DISCLOSURE_NOTE,
                },
            }
            f.write(json.dumps(entry) + "\n")
            appended += 1
    return {"appended": appended, "total_audit_entries": len(existing) + appended}


def run_ghost_pipeline(
    config_path: str | Path = "configs/default.yaml",
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Execute the full 100%-offline Ghost Population pipeline."""
    root = project_root or ROOT
    cfg_p = Path(config_path)
    cfg = load_config(cfg_p if cfg_p.is_absolute() else (root / cfg_p))

    out_dir = cfg.paths.resolve(cfg.ghost.outputs_dir, root=root)
    out_dir.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(UTC).isoformat(timespec="seconds")
    run_id = f"ghost_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"

    # 1. Clean (zero drop joins, itemized log, idempotent)
    cleaned = clean_ghost_data(cfg, project_root=root)
    split_spec = build_cal_blind_split(cleaned)

    # 2. Fit & site-CV validate strictly on CAL ONLY -> write frozen_params.json (SHA-256)
    cal_res = fit_and_validate_cal(cleaned, cfg, project_root=root)
    cal_val = cal_res["cal_validation"]
    cal_units = cal_res["cal_units"].copy()
    cal_units["split"] = "CAL"
    cal_units["psi"] = cal_units["psi_oof"]
    cal_units["psi0"] = cal_units["psi0_oof"]

    # 3. CAL Trend classification & evaluation vs reference_occupancy BEFORE touching BLIND
    cal_trend_df, cal_trend_agg = compute_period_trends(
        units_df=cal_units,
        boot_psi_draws=cal_res["boot_psi"],
        cleaned=cleaned,
        cfg=cfg,
        psi_col="psi_oof",
        seed_offset=11,
    )
    cal_trend_df["split"] = "CAL"
    cal_trend_eval = evaluate_cal_trends_against_truth(
        cal_trend_df=cal_trend_df,
        ref_occupancy=cleaned.reference_occupancy,
        cal_sites=cleaned.cal_sites,
        cfg=cfg,
    )
    cal_opt_val = validate_optimizer_on_cal(
        cal_trend_df=cal_trend_df,
        ref_occupancy=cleaned.reference_occupancy,
        sites_df=cleaned.sites,
        cal_sites=cleaned.cal_sites,
        cfg=cfg,
    )
    cal_val["trend_classification_eval"] = {k: v for k, v in cal_trend_eval.items() if k != "cal_trend_truth_merged"}
    cal_val["optimizer_pseudo_blind_eval"] = cal_opt_val
    cal_val["epistemic_note"] = _DISCLOSURE_NOTE

    # 4. Run BLIND inference reading ONLY frozen_params.json (SHA-256 verified)
    blind_res = run_blind_inference_from_frozen(cleaned, cfg, project_root=root)
    blind_units = blind_res["blind_units"].copy()
    blind_units["split"] = "BLIND"

    blind_trend_df, blind_trend_agg = compute_period_trends(
        units_df=blind_units,
        boot_psi_draws=blind_res["boot_psi"],
        cleaned=cleaned,
        cfg=cfg,
        psi_col="psi",
        seed_offset=23,
    )
    blind_trend_df["split"] = "BLIND"

    # 5. Field-verification MILP optimizer on candidate split (BLIND by default)
    cand_split = str(cfg.ghost.optimizer.candidate_split).upper()
    if cand_split == "CAL":
        opt_tdf = cal_trend_df
        opt_sites = cleaned.sites[cleaned.sites["site_id"].isin(set(cleaned.cal_sites))]
    elif cand_split == "ALL":
        opt_tdf = pd_concat([cal_trend_df, blind_trend_df])
        opt_sites = cleaned.sites
    else:
        opt_tdf = blind_trend_df
        opt_sites = cleaned.sites[cleaned.sites["site_id"].isin(set(cleaned.blind_sites))]

    opt_plan = optimize_verification_plan(trend_df=opt_tdf, sites_df=opt_sites, cfg=cfg)
    opt_plan["candidate_split"] = cand_split
    opt_plan["cal_pseudo_blind_validation"] = cal_opt_val

    # 6. Audit trail append for all classified trends
    both_trends = pd_concat([cal_trend_df, blind_trend_df])
    audit_res = append_ghost_trends_audit(
        trend_df_all=both_trends,
        frozen_sha256=cal_res["frozen_hash"],
        cfg=cfg,
        root=root,
        run_id=run_id,
    )

    # 7. Persist precomputed API JSON artifacts under outputs/ghost/
    (out_dir / "cleaning_log.json").write_text(json.dumps(cleaned.cleaning_log, indent=2), encoding="utf-8")
    (out_dir / "cal_validation.json").write_text(json.dumps(cal_val, indent=2), encoding="utf-8")

    det_payload = {
        "schema_version": "ghost_v1",
        "cal_sites_count": len(cleaned.cal_sites),
        "frozen_params_sha256": cal_res["frozen_hash"],
        **cal_val["detection_recovery"],
        "conditional_independence_check": cal_val["conditional_independence_check"],
    }
    (out_dir / "detection_model.json").write_text(json.dumps(det_payload, indent=2), encoding="utf-8")

    keep_psi_cols = [
        "split",
        "site_id",
        "region",
        "elevation_m",
        "audit_cost",
        "species_id",
        "guild",
        "conservation_weight",
        "wave",
        "psi0",
        "psi",
        "psi_low",
        "psi_high",
        "posterior_epistemic_var",
        "posterior_variance",
        "n_usable_surveys",
        "total_effort",
        "raw_det_count",
        "raw_detection_rate",
        "any_habitat_imputed",
    ]
    all_units = pd_concat([cal_units[keep_psi_cols], blind_units[keep_psi_cols]])
    sites_psi_payload = {
        "generated_at": now_iso,
        "frozen_params_sha256": cal_res["frozen_hash"],
        "epistemic_note": _DISCLOSURE_NOTE,
        "cal_count": len(cal_units),
        "blind_count": len(blind_units),
        "items": all_units.to_dict(orient="records"),
    }
    (out_dir / "sites_psi.json").write_text(json.dumps(sites_psi_payload, indent=2), encoding="utf-8")

    trends_payload = {
        "generated_at": now_iso,
        "epistemic_note": _DISCLOSURE_NOTE,
        "cal_validation_summary": cal_val["trend_classification_eval"],
        "cal_aggregates": cal_trend_agg,
        "blind_aggregates": blind_trend_agg,
        "items": both_trends.to_dict(orient="records"),
    }
    (out_dir / "trends.json").write_text(json.dumps(trends_payload, indent=2), encoding="utf-8")
    (out_dir / "optimizer.json").write_text(json.dumps(opt_plan, indent=2), encoding="utf-8")

    summary_payload = {
        "run_id": run_id,
        "generated_at": now_iso,
        "offline_only": True,
        "adaption_extra_enabled": bool(cfg.ghost.adaption_extra_enabled),
        "epistemic_note": _DISCLOSURE_NOTE,
        "splits": split_spec.regions,
        "cleaning_highlights": {
            "rows_dropped": cleaned.cleaning_log["deduplication"]["total_rows_dropped"],
            "suspect_detections_on_unrun_surveys": cleaned.cleaning_log["effort_and_suspect"][
                "suspect_detections_on_unrun_surveys"
            ],
            "joins_zero_loss_verified": cleaned.cleaning_log["join_checks"]["joins_zero_loss_verified"],
        },
        # CAL VALIDATION FIRST
        "cal_validation": {
            "bayesian_oof_cv": cal_val["bayesian_oof_cv"],
            "naive_raw_detection_baseline": cal_val["naive_raw_detection_baseline"],
            "interval_coverage": cal_val["interval_coverage"],
            "trend_accuracy_bayes_vs_naive": {
                "bayes_accuracy": cal_trend_eval["bayes_accuracy"],
                "naive_accuracy": cal_trend_eval["naive_accuracy"],
            },
            "optimizer_loss_capture_bayes_vs_greedy_naive_random": {
                "milp_posterior": cal_opt_val["milp_posterior"]["weighted_loss_capture_share"],
                "greedy_posterior": cal_opt_val["greedy_posterior"]["weighted_loss_capture_share"],
                "naive_trend_milp": cal_opt_val["naive_trend_milp"]["weighted_loss_capture_share"],
                "random_feasible_mean": cal_opt_val["random_feasible_mean"]["weighted_loss_capture_share"],
            },
        },
        # BLIND RESULTS AFTER CAL VALIDATION
        "blind_results": {
            "n_blind_sites": len(cleaned.blind_sites),
            "n_site_species_wave_estimates": len(blind_units),
            "mean_psi": round(float(blind_units["psi"].mean()), 4),
            "trend_class_counts": blind_trend_agg["class_counts"],
            "masked_by_false_positives_count": blind_trend_agg["masked_by_false_positives_count"],
            "selected_sites_count": opt_plan["selected_count"],
            "selected_total_cost": opt_plan["total_cost"],
            "selected_region_counts": opt_plan["region_counts"],
            "selected_site_ids": [s["site_id"] for s in opt_plan["selected_sites"]],
        },
        "audit_trail_appended": audit_res["appended"],
        "frozen_params_sha256": cal_res["frozen_hash"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload


def pd_concat(frames: list[Any]):
    import pandas as pd

    return pd.concat(frames, axis=0, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run The Ghost Population 100%-offline pipeline")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    summary = run_ghost_pipeline(config_path=args.config, project_root=ROOT)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
