"""Deterministic offline cleaning & audit log for The Ghost Population CSV tables."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config_loader import AppConfig

_NA_TOKENS = {"", "NA", "N/A", "NULL", "NONE", "NAN", "?"}
_TRUE_TOKENS = {"1", "1.0", "TRUE", "T", "YES", "Y"}
_FALSE_TOKENS = {"0", "0.0", "FALSE", "F", "NO", "N"}
_HABITAT_NUM_COLS = ("canopy_fraction", "fragmentation", "disturbance_index", "water_availability")
_WAVE_ORDER = {"W0": 0, "W1": 1, "W2": 2, "W3": 3}


@dataclass
class CleanedGhostDataset:
    sites: pd.DataFrame
    species: pd.DataFrame
    habitat_by_wave: pd.DataFrame
    surveys: pd.DataFrame
    detector_outputs: pd.DataFrame
    reference_occupancy: pd.DataFrame
    cal_sites: list[str]
    blind_sites: list[str]
    cleaning_log: dict[str, Any]


def _norm_upper(series: pd.Series) -> tuple[pd.Series, int]:
    orig = series.astype(str)
    normed = orig.str.strip().str.upper()
    changed = int((orig != normed).sum())
    return normed, changed


def _norm_lower(series: pd.Series) -> tuple[pd.Series, int]:
    orig = series.astype(str)
    normed = orig.str.strip().str.lower()
    changed = int((orig != normed).sum())
    return normed, changed


def _parse_reported_detection(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    vals: list[float] = []
    counts = {
        "mapped_true_str_to_1": 0,
        "mapped_false_str_to_0": 0,
        "kept_1": 0,
        "kept_0": 0,
        "blanks_or_na_to_missing": 0,
        "unrecognized_to_missing": 0,
    }
    for raw in series.astype(str):
        tok = raw.strip().upper()
        if tok in _NA_TOKENS:
            vals.append(np.nan)
            counts["blanks_or_na_to_missing"] += 1
        elif tok in _TRUE_TOKENS:
            vals.append(1.0)
            if tok in {"TRUE", "T", "YES", "Y"}:
                counts["mapped_true_str_to_1"] += 1
            else:
                counts["kept_1"] += 1
        elif tok in _FALSE_TOKENS:
            vals.append(0.0)
            if tok in {"FALSE", "F", "NO", "N"}:
                counts["mapped_false_str_to_0"] += 1
            else:
                counts["kept_0"] += 1
        else:
            vals.append(np.nan)
            counts["unrecognized_to_missing"] += 1
    return pd.Series(vals, index=series.index, dtype="float64"), counts


def _parse_model_score(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    vals: list[float] = []
    counts = {
        "percent_strings_converted": 0,
        "blanks_or_na_to_missing": 0,
        "out_of_range_set_missing": 0,
        "unparseable_to_missing": 0,
        "valid_parsed": 0,
    }
    for raw in series.astype(str):
        s = raw.strip()
        if s.upper() in _NA_TOKENS:
            vals.append(np.nan)
            counts["blanks_or_na_to_missing"] += 1
            continue
        is_pct = s.endswith("%")
        num_str = s[:-1].strip() if is_pct else s
        try:
            v = float(num_str)
        except ValueError:
            vals.append(np.nan)
            counts["unparseable_to_missing"] += 1
            continue
        if is_pct:
            v /= 100.0
            counts["percent_strings_converted"] += 1
        if v < 0.0 or v > 1.0:
            vals.append(np.nan)
            counts["out_of_range_set_missing"] += 1
            continue
        vals.append(v)
        counts["valid_parsed"] += 1
    return pd.Series(vals, index=series.index, dtype="float64"), counts


def _parse_event_count(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    vals: list[float] = []
    counts = {
        "blanks_or_na_to_missing": 0,
        "negative_set_missing": 0,
        "unparseable_to_missing": 0,
        "valid_parsed": 0,
    }
    for raw in series.astype(str):
        s = raw.strip()
        if s.upper() in _NA_TOKENS:
            vals.append(np.nan)
            counts["blanks_or_na_to_missing"] += 1
            continue
        try:
            v = float(s)
        except ValueError:
            vals.append(np.nan)
            counts["unparseable_to_missing"] += 1
            continue
        if v < 0.0:
            vals.append(np.nan)
            counts["negative_set_missing"] += 1
            continue
        vals.append(v)
        counts["valid_parsed"] += 1
    return pd.Series(vals, index=series.index, dtype="float64"), counts


def _impute_habitat_no_leak(
    hab: pd.DataFrame,
    cal_sites: set[str],
    sites_region_map: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Impute missing habitat values via same-site wave interpolation, falling back to CAL medians only."""
    df = hab.copy()
    df["_wave_idx"] = df["wave"].map(lambda w: _WAVE_ORDER.get(str(w), 99))
    df = df.sort_values(["site_id", "_wave_idx"]).reset_index(drop=True)
    df["region"] = df["site_id"].map(lambda s: sites_region_map.get(s, "UNKNOWN"))

    imputed_counts: dict[str, int] = {}
    cal_mask = df["site_id"].isin(cal_sites)

    for col in _HABITAT_NUM_COLS:
        raw_tokens = df[col].astype(str).str.strip()
        df[col] = pd.to_numeric(raw_tokens.where(~raw_tokens.str.upper().isin(_NA_TOKENS), np.nan), errors="coerce")
        miss_mask = df[col].isna()
        flag_col = f"{col}_imputed"
        df[flag_col] = miss_mask.astype(bool)
        imputed_counts[col] = int(miss_mask.sum())

        if miss_mask.any():
            # Step 1: within-site wave interpolation (zero cross-site or CAL/BLIND mixing)
            df[col] = df.groupby("site_id", group_keys=False)[col].apply(
                lambda s: s.interpolate(method="linear", limit_direction="both")
            )
            # Step 2: CAL-only region+wave median fallback if an entire site series were empty
            still_na = df[col].isna()
            if still_na.any():
                cal_reg_wave_med = df[cal_mask].groupby(["region", "wave"])[col].median().to_dict()
                cal_global_med = float(df.loc[cal_mask, col].median()) if cal_mask.any() else float(df[col].median())
                for idx in df.index[still_na]:
                    key = (df.at[idx, "region"], df.at[idx, "wave"])
                    fill_v = cal_reg_wave_med.get(key, cal_global_med)
                    df.at[idx, col] = cal_global_med if pd.isna(fill_v) else float(fill_v)
            df[col] = df[col].clip(0.0, 1.0)

    df["any_habitat_imputed"] = df[[f"{c}_imputed" for c in _HABITAT_NUM_COLS]].any(axis=1)
    total_cells_imputed = sum(imputed_counts.values())
    rows_with_imputation = int(df["any_habitat_imputed"].sum())
    df = df.drop(columns=["_wave_idx"])
    return df, {
        "imputed_cells_by_column": imputed_counts,
        "total_cells_imputed": total_cells_imputed,
        "rows_with_any_imputation": rows_with_imputation,
        "imputation_method": "within_site_linear_interpolation_with_CAL_only_median_fallback",
    }


def clean_ghost_data(cfg: AppConfig, project_root: Path | None = None) -> CleanedGhostDataset:
    """Clean all 6 data/ghost_raw CSVs idempotently and return normalized tables + full cleaning log."""
    root = project_root or Path(__file__).resolve().parents[2]
    raw_dir = cfg.paths.resolve(cfg.ghost.raw_dir, root=root)

    raw_sites = pd.read_csv(raw_dir / "sites.csv", dtype=str, keep_default_na=False)
    raw_species = pd.read_csv(raw_dir / "species.csv", dtype=str, keep_default_na=False)
    raw_hab = pd.read_csv(raw_dir / "habitat_by_wave.csv", dtype=str, keep_default_na=False)
    raw_srv = pd.read_csv(raw_dir / "surveys.csv", dtype=str, keep_default_na=False)
    raw_det = pd.read_csv(raw_dir / "detector_outputs.csv", dtype=str, keep_default_na=False)
    raw_ref = pd.read_csv(raw_dir / "reference_occupancy.csv", dtype=str, keep_default_na=False)

    log: dict[str, Any] = {
        "raw_row_counts": {
            "sites": len(raw_sites),
            "species": len(raw_species),
            "habitat_by_wave": len(raw_hab),
            "surveys": len(raw_srv),
            "detector_outputs": len(raw_det),
            "reference_occupancy": len(raw_ref),
        },
        "normalisations": {},
        "deduplication": {},
        "parsing_and_missing": {},
        "effort_and_suspect": {},
        "join_checks": {},
        "final_row_counts": {},
    }

    # 1. Sites & Species & Reference Occupancy
    sites = raw_sites.copy()
    sites["site_id"], c_s = _norm_upper(sites["site_id"])
    sites["region"], c_reg = _norm_upper(sites["region"])
    for c in ("elevation_m", "initial_canopy", "initial_isolation", "audit_cost"):
        sites[c] = pd.to_numeric(sites[c], errors="coerce")
    sites_exact_dup = int(sites.duplicated().sum())
    sites = sites.drop_duplicates().drop_duplicates(subset=["site_id"], keep="first").reset_index(drop=True)

    species = raw_species.copy()
    species["species_id"], c_sp = _norm_upper(species["species_id"])
    species["guild"], c_gd = _norm_lower(species["guild"])
    for c in ("audio_suitability", "camera_suitability", "conservation_weight"):
        species[c] = pd.to_numeric(species[c], errors="coerce")
    species_exact_dup = int(species.duplicated().sum())
    species = species.drop_duplicates().drop_duplicates(subset=["species_id"], keep="first").reset_index(drop=True)

    ref = raw_ref.copy()
    ref["site_id"], _ = _norm_upper(ref["site_id"])
    ref["species_id"], _ = _norm_upper(ref["species_id"])
    ref["wave"], _ = _norm_upper(ref["wave"])
    ref["occupied"] = pd.to_numeric(ref["occupied"], errors="coerce").astype(int)
    ref_exact_dup = int(ref.duplicated().sum())
    ref = (
        ref.drop_duplicates()
        .drop_duplicates(subset=["site_id", "species_id", "wave"], keep="first")
        .reset_index(drop=True)
    )

    cal_sites = sorted(set(ref["site_id"]))
    all_sites = sorted(set(sites["site_id"]))
    blind_sites = sorted(set(all_sites) - set(cal_sites))
    sites_region_map = dict(zip(sites["site_id"], sites["region"]))

    # 2. Surveys
    srv = raw_srv.copy()
    srv["survey_id"], n_sid = _norm_upper(srv["survey_id"])
    srv["site_id"], n_ss = _norm_upper(srv["site_id"])
    srv["wave"], n_sw = _norm_upper(srv["wave"])
    srv["modality"], n_sm = _norm_lower(srv["modality"])
    srv["firmware"], n_sf = _norm_upper(srv["firmware"])
    srv["time_of_day"], n_st = _norm_lower(srv["time_of_day"])
    for c in ("replicate", "scheduled_minutes", "active_minutes", "noise_index", "obstruction_index", "rain_index"):
        srv[c] = pd.to_numeric(srv[c].astype(str).str.strip(), errors="coerce")

    srv_exact_dups = int(srv.duplicated().sum())
    srv = srv.drop_duplicates().reset_index(drop=True)
    srv_key_dups = int(srv.duplicated(subset=["survey_id"]).sum())
    srv = srv.drop_duplicates(subset=["survey_id"], keep="first").reset_index(drop=True)

    expected_sid = (
        srv["site_id"] + "-" + srv["wave"] + "-V" + srv["replicate"].fillna(-1).astype(int).astype(str).str.zfill(2)
    )
    sid_mismatch_count = int((srv["survey_id"] != expected_sid).sum())
    srv["survey_id_matches_components"] = srv["survey_id"] == expected_sid

    neg_active = int((srv["active_minutes"] < 0).sum())
    gt_sched = int((srv["active_minutes"] > srv["scheduled_minutes"]).sum())
    raw_ratio = srv["active_minutes"] / srv["scheduled_minutes"].replace(0.0, np.nan)
    srv["effort"] = raw_ratio.clip(0.0, 1.0).fillna(0.0)
    srv["effort_clipped_flag"] = (srv["active_minutes"] < 0) | (srv["active_minutes"] > srv["scheduled_minutes"])
    srv["survey_did_not_run"] = srv["active_minutes"].fillna(0.0) <= 0.0
    srv["usable_survey"] = (~srv["survey_did_not_run"]) & (srv["effort"] > 0.0)

    # 3. Habitat by wave
    hab = raw_hab.copy()
    hab["site_id"], n_hs = _norm_upper(hab["site_id"])
    hab["wave"], n_hw = _norm_upper(hab["wave"])
    hab_exact_dups = int(hab.duplicated().sum())
    hab = hab.drop_duplicates().reset_index(drop=True)
    hab_key_dups = int(hab.duplicated(subset=["site_id", "wave"]).sum())
    hab = hab.drop_duplicates(subset=["site_id", "wave"], keep="first").reset_index(drop=True)
    hab, hab_imp_log = _impute_habitat_no_leak(hab, set(cal_sites), sites_region_map)

    # 4. Detector outputs
    det = raw_det.copy()
    det["survey_id"], n_dsid = _norm_upper(det["survey_id"])
    det["species_id"], n_dsp = _norm_upper(det["species_id"])
    det["reported_detection"], rep_det_counts = _parse_reported_detection(det["reported_detection"])
    det["model_score"], score_counts = _parse_model_score(det["model_score"])
    det["event_count"], ec_counts = _parse_event_count(det["event_count"])

    det_exact_dups = int(det.duplicated().sum())
    det = det.drop_duplicates().reset_index(drop=True)
    det_key_dups = int(det.duplicated(subset=["survey_id", "species_id"]).sum())
    if det_key_dups > 0:
        # Prefer rows with non-missing reported_detection / model_score when resolving key collisions
        det["_non_null_rank"] = det[["reported_detection", "model_score", "event_count"]].notna().sum(axis=1)
        det = (
            det.sort_values("_non_null_rank", ascending=False)
            .drop_duplicates(subset=["survey_id", "species_id"], keep="first")
            .drop(columns=["_non_null_rank"])
            .reset_index(drop=True)
        )

    # Join verification & suspect detections on unrun surveys
    srv_lookup = srv.set_index("survey_id")[["site_id", "wave", "survey_did_not_run", "usable_survey"]]
    det = det.join(srv_lookup, on="survey_id", how="left")
    missing_survey_join = int(det["site_id"].isna().sum())
    det["species_known_in_table"] = det["species_id"].isin(set(species["species_id"]))
    missing_species_join = int((~det["species_known_in_table"]).sum())
    det = det.drop(columns=["species_known_in_table"])

    det["suspect_detection_unrun_survey"] = det["survey_did_not_run"].fillna(False) & (
        (det["reported_detection"] == 1.0) | (det["event_count"].fillna(0.0) > 0.0)
    )
    suspect_unrun_count = int(det["suspect_detection_unrun_survey"].sum())
    unrun_det_rows = int(det["survey_did_not_run"].fillna(False).sum())

    # Survey -> site join check
    orphan_srv_sites = int((~srv["site_id"].isin(set(sites["site_id"]))).sum())
    missing_hab_pairs = len(set(zip(srv["site_id"], srv["wave"])) - set(zip(hab["site_id"], hab["wave"])))

    log["normalisations"] = {
        "sites_site_id_changed": c_s,
        "sites_region_changed": c_reg,
        "species_id_changed": c_sp,
        "species_guild_changed": c_gd,
        "surveys_survey_id_changed": n_sid,
        "surveys_site_id_changed": n_ss,
        "surveys_wave_changed": n_sw,
        "surveys_modality_changed": n_sm,
        "surveys_firmware_changed": n_sf,
        "surveys_time_of_day_changed": n_st,
        "surveys_id_component_mismatches": sid_mismatch_count,
        "habitat_site_id_changed": n_hs,
        "habitat_wave_changed": n_hw,
        "detector_survey_id_changed": n_dsid,
        "detector_species_id_changed": n_dsp,
    }
    log["deduplication"] = {
        "sites_exact_dropped": sites_exact_dup,
        "species_exact_dropped": species_exact_dup,
        "reference_exact_dropped": ref_exact_dup,
        "surveys_exact_dropped": srv_exact_dups,
        "surveys_key_dropped": srv_key_dups,
        "habitat_exact_dropped": hab_exact_dups,
        "habitat_key_dropped": hab_key_dups,
        "detector_exact_dropped": det_exact_dups,
        "detector_key_dropped": det_key_dups,
        "total_rows_dropped": (
            sites_exact_dup
            + species_exact_dup
            + ref_exact_dup
            + srv_exact_dups
            + srv_key_dups
            + hab_exact_dups
            + hab_key_dups
            + det_exact_dups
            + det_key_dups
        ),
    }
    log["parsing_and_missing"] = {
        "reported_detection": rep_det_counts,
        "model_score": score_counts,
        "event_count": ec_counts,
        "habitat_imputation": hab_imp_log,
    }
    log["effort_and_suspect"] = {
        "surveys_total_clean": len(srv),
        "surveys_usable": int(srv["usable_survey"].sum()),
        "surveys_did_not_run_excluded": int(srv["survey_did_not_run"].sum()),
        "active_minutes_negative_clipped_to_0": neg_active,
        "active_minutes_exceeded_scheduled_clipped_to_1": gt_sched,
        "detector_rows_on_unrun_surveys_excluded": unrun_det_rows,
        "suspect_detections_on_unrun_surveys": suspect_unrun_count,
    }
    log["join_checks"] = {
        "detector_rows_missing_survey_id": missing_survey_join,
        "detector_rows_missing_species_id": missing_species_join,
        "surveys_missing_site_id": orphan_srv_sites,
        "survey_site_wave_missing_habitat": missing_hab_pairs,
        "joins_zero_loss_verified": (
            missing_survey_join == 0 and missing_species_join == 0 and orphan_srv_sites == 0 and missing_hab_pairs == 0
        ),
    }
    log["final_row_counts"] = {
        "sites": len(sites),
        "cal_sites": len(cal_sites),
        "blind_sites": len(blind_sites),
        "species": len(species),
        "habitat_by_wave": len(hab),
        "surveys": len(srv),
        "usable_surveys": int(srv["usable_survey"].sum()),
        "detector_outputs": len(det),
        "usable_detector_rows": int(det["usable_survey"].fillna(False).sum()),
        "reference_occupancy": len(ref),
    }

    return CleanedGhostDataset(
        sites=sites,
        species=species,
        habitat_by_wave=hab,
        surveys=srv,
        detector_outputs=det,
        reference_occupancy=ref,
        cal_sites=cal_sites,
        blind_sites=blind_sites,
        cleaning_log=log,
    )
