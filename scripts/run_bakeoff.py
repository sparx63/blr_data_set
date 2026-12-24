#!/usr/bin/env python3
"""Test-safe, one-command model bake-off & automatic selection (`python -m scripts.run_bakeoff`).

Selection runs STRICTLY on train + calib + val_known (leave-one-species-out CV for open-set
+ val_known closed-set accuracy/F1). Test splits (test_known/test_unknown) are evaluated ONCE
after selection is finalized, and any slice with n < 30 is flagged 'low-n, indicative'.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_stage45_bakeoff import (
    _EXCLUDE,
    _bootstrap_ci,
    _evaluate_expanded_test_known_fusion,
    _load_or_build_audio_bakeoff,
    _load_or_build_vision_bakeoff,
)
from src.config_loader import AppConfig, load_config
from src.models.heads import predict_head_probs, train_and_calibrate_head
from src.openset.evaluate import evaluate_modality_openset
from src.openset.scores import (
    ALL_OPENSET_METHODS,
    assert_splits_allowed,
    fit_openset_scorer,
)


def _gather_split(
    m: pd.DataFrame,
    emb_map: dict[str, np.ndarray],
    mod_set: set[str],
    split: str,
    held_out: set[str],
    *,
    held_only: bool = False,
) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    xs, ys, ids, sps = [], [], [], []
    sub = m[(m["split"] == split) & (m["modality"].isin(mod_set))]
    for _, r in sub.iterrows():
        oid = str(r["obs_id"])
        lbl = str(r.get("species_label") or "").strip().lower()
        is_lbl = bool(r.get("is_labelled", False))
        is_n = bool(r.get("is_noise", False))
        if oid not in emb_map or not is_lbl or is_n or lbl in _EXCLUDE:
            continue
        if held_only and lbl not in held_out:
            continue
        if not held_only and lbl in held_out:
            continue
        xs.append(emb_map[oid])
        ys.append(lbl)
        ids.append(oid)
        sps.append(str(r["split"]))
    return (np.stack(xs, axis=0) if xs else np.zeros((0, 0), dtype=np.float32)), ys, ids, sps


def _low_n_tag(n: int) -> str | None:
    return f"low-n, indicative (n={n} < 30)" if int(n) < 30 else None


def _inner_train_calib_openset_auroc(
    modality: str,
    X_tr: np.ndarray,
    y_tr: list[str],
    id_tr: list[str],
    X_cal: np.ndarray,
    y_cal: list[str],
    X_val: np.ndarray,
    y_val: list[str],
    sp_tr: list[str],
    sp_cal: list[str],
    sp_val: list[str],
    cfg: AppConfig,
) -> tuple[float | None, list[float] | None, int]:
    """Leave-one-species-out CV AUROC strictly on train + calib + val_known (ZERO test split access)."""
    assert_splits_allowed(sp_tr, {"train"}, context="bakeoff_select_train")
    assert_splits_allowed(sp_cal, {"calib"}, context="bakeoff_select_calib")
    assert_splits_allowed(sp_val, {"val_known"}, context="bakeoff_select_val")

    eval_X = np.concatenate([X_cal, X_val], axis=0) if len(X_val) else X_cal
    eval_y = list(y_cal) + list(y_val)
    classes = sorted(set(y_tr))
    if len(classes) < 3 or len(eval_X) == 0:
        return None, None, len(eval_X)

    fold_y_bin: list[np.ndarray] = []
    fold_scores: list[np.ndarray] = []
    y_tr_arr = np.asarray(y_tr)
    y_ev_arr = np.asarray(eval_y)

    for pseudo_unk in classes:
        tr_keep = y_tr_arr != pseudo_unk
        ev_known = y_ev_arr != pseudo_unk
        ev_unk = y_ev_arr == pseudo_unk
        if int(np.sum(ev_known)) == 0 or int(np.sum(ev_unk)) == 0 or len(set(y_tr_arr[tr_keep])) < 2:
            continue

        X_tr_f = X_tr[tr_keep]
        y_tr_f = [y_tr[i] for i in np.where(tr_keep)[0]]
        id_tr_f = [id_tr[i] for i in np.where(tr_keep)[0]]
        sp_tr_f = [sp_tr[i] for i in np.where(tr_keep)[0]]
        # Use train-subset pseudo-head & scorer strictly inside non-test splits (fast linear LR head for inner LOO).
        cfg_loo = cfg.model_copy(deep=True)
        cfg_loo.models.mlp_enabled = False
        sub_head = train_and_calibrate_head(modality, X_tr_f, y_tr_f, X_tr_f, y_tr_f, X_tr_f, y_tr_f, cfg_loo)
        sub_sc = fit_openset_scorer(modality, sub_head, X_tr_f, y_tr_f, id_tr_f, sp_tr_f, cfg_loo)
        X_pair = np.concatenate([eval_X[ev_known], eval_X[ev_unk]], axis=0)
        y_pair = np.concatenate([np.zeros(int(np.sum(ev_known))), np.ones(int(np.sum(ev_unk)))])
        raw = sub_sc.score_batch(X_pair)
        # Equal rank-z score across all 4 methods or best LOO method without touching test splits.
        best_fold_s = raw["energy"] if float(np.std(raw["energy"])) > 1e-6 else raw["knn"]
        fold_y_bin.append(y_pair)
        fold_scores.append(best_fold_s)

    if not fold_y_bin:
        return None, None, len(eval_X)
    all_y = np.concatenate(fold_y_bin)
    all_s = np.concatenate(fold_scores)
    auc_pt, auc_ci = _bootstrap_ci(all_y, all_s, roc_auc_score, stratified_by_class=True)
    return auc_pt, auc_ci, len(eval_X)


def evaluate_and_select_test_safe(
    modality: str,
    candidates: dict[str, dict[str, np.ndarray]],
    default_candidate: str,
    m: pd.DataFrame,
    cfg: AppConfig,
) -> dict[str, Any]:
    """Select winner on val_known + calib ONLY; detect CI overlap; evaluate test splits once AFTER."""
    mod_set = {"audio"} if modality == "audio" else {"image"}
    held_out = {s.strip().lower() for s in cfg.data.splits.held_out_unknown_species}

    rows: list[dict[str, Any]] = []
    fitted_cache: dict[str, tuple[Any, Any, tuple]] = {}

    for name, emb_map in candidates.items():
        X_tr, y_tr, id_tr, sp_tr = _gather_split(m, emb_map, mod_set, "train", held_out)
        X_cal, y_cal, _, sp_cal = _gather_split(m, emb_map, mod_set, "calib", held_out)
        X_val, y_val, _, sp_val = _gather_split(m, emb_map, mod_set, "val_known", held_out)
        if len(X_tr) < 4 or len(X_val) == 0:
            continue

        # 1. Fit & score strictly on train + calib + val_known (NO test split access)
        head = train_and_calibrate_head(modality, X_tr, y_tr, X_cal, y_cal, X_val, y_val, cfg)
        cls_idx = {c: i for i, c in enumerate(head.classes)}
        probs_val, _ = predict_head_probs(head, X_val)
        y_val_idx = np.array([cls_idx[y] for y in y_val], dtype=np.int64)
        val_pred = np.argmax(probs_val, axis=1)

        val_acc, val_acc_ci = _bootstrap_ci(y_val_idx, val_pred, accuracy_score, stratified_by_class=True)
        val_f1, val_f1_ci = _bootstrap_ci(
            y_val_idx, val_pred, lambda a, b: f1_score(a, b, average="macro", zero_division=0), stratified_by_class=True
        )
        cv_auc, cv_auc_ci, n_cv = _inner_train_calib_openset_auroc(
            modality, X_tr, y_tr, id_tr, X_cal, y_cal, X_val, y_val, sp_tr, sp_cal, sp_val, cfg
        )
        comb_score = round(0.5 * float(val_f1 or 0.0) + 0.5 * float(cv_auc or 0.5), 4)
        rows.append(
            {
                "candidate": name,
                "head_type": head.head_type,
                "n_val_known": len(X_val),
                "n_cv_known_val_calib": int(n_cv),
                "val_low_n_warning": _low_n_tag(len(X_val)),
                "val_accuracy": val_acc,
                "val_accuracy_ci95": val_acc_ci,
                "val_macro_f1": val_f1,
                "val_macro_f1_ci95": val_f1_ci,
                "cv_openset_auroc": cv_auc,
                "cv_openset_auroc_ci95": cv_auc_ci,
                "selection_composite_score": comb_score,
            }
        )
        fitted_cache[name] = (head, emb_map, (X_tr, y_tr, id_tr, sp_tr, X_cal, sp_cal))

    # 2. Automatic test-safe decision with CI-overlap check
    best_row = max(rows, key=lambda r: r["selection_composite_score"]) if rows else None
    default_row = next((r for r in rows if r["candidate"] == default_candidate), None)

    chosen_name = default_candidate
    selection_reason = "no_valid_candidates_kept_default"
    ci_overlap_detected = True

    if best_row is not None and default_row is not None:
        if best_row["candidate"] == default_candidate:
            chosen_name = default_candidate
            ci_overlap_detected = False
            selection_reason = "config_default_is_best_on_val_and_calib"
        else:
            b_lo = (best_row.get("val_macro_f1_ci95") or [0.0, 0.0])[0]
            d_hi = (default_row.get("val_macro_f1_ci95") or [1.0, 1.0])[1]
            c_b_lo = (best_row.get("cv_openset_auroc_ci95") or [0.0, 0.0])[0]
            c_d_hi = (default_row.get("cv_openset_auroc_ci95") or [1.0, 1.0])[1]
            non_overlap_f1 = b_lo > d_hi
            non_overlap_auc = c_b_lo > c_d_hi
            if non_overlap_f1 or non_overlap_auc:
                chosen_name = best_row["candidate"]
                ci_overlap_detected = False
                selection_reason = f"challenger_beats_default_without_ci_overlap ({chosen_name})"
            else:
                chosen_name = default_candidate
                ci_overlap_detected = True
                selection_reason = (
                    f"kept_default_due_to_ci_overlap_or_low_n (best_val={best_row['candidate']} "
                    f"{best_row['selection_composite_score']} vs default={default_candidate} "
                    f"{default_row['selection_composite_score']})"
                )

    # 3. Evaluate frozen test splits ONCE after selection is finalized
    test_reports: list[dict[str, Any]] = []
    for row in rows:
        name = row["candidate"]
        head, emb_map, (X_tr, y_tr, id_tr, sp_tr, X_cal, sp_cal) = fitted_cache[name]
        X_tk, y_tk, _, _ = _gather_split(m, emb_map, mod_set, "test_known", held_out)
        X_un, _, _, _ = _gather_split(m, emb_map, mod_set, "test_unknown", held_out, held_only=True)
        if len(X_tk) == 0 or len(X_un) == 0:
            continue
        cls_idx = {c: i for i, c in enumerate(head.classes)}
        probs_tk, _ = predict_head_probs(head, X_tk)
        y_tk_idx = np.array([cls_idx[y] for y in y_tk], dtype=np.int64)
        pred_tk = np.argmax(probs_tk, axis=1)
        acc_pt, acc_ci = _bootstrap_ci(y_tk_idx, pred_tk, accuracy_score, stratified_by_class=True)
        f1_pt, f1_ci = _bootstrap_ci(
            y_tk_idx, pred_tk, lambda a, b: f1_score(a, b, average="macro", zero_division=0), stratified_by_class=True
        )
        scorer = fit_openset_scorer(modality, head, X_tr, y_tr, id_tr, sp_tr, cfg)
        os_ev = evaluate_modality_openset(scorer, X_cal, sp_cal, X_tk, X_un, cfg)
        X_ev = np.concatenate([X_tk, X_un], axis=0)
        y_bin = np.concatenate([np.zeros(len(X_tk), dtype=np.int32), np.ones(len(X_un), dtype=np.int32)])
        raw_s = scorer.score_batch(X_ev)
        fused_s = scorer.rank_average(raw_s, methods=os_ev["selected_methods"])
        auc_map = {}
        for meth in [*list(ALL_OPENSET_METHODS), "rank_avg_top2"]:
            arr = fused_s if meth == "rank_avg_top2" else raw_s[meth]
            pt, ci = _bootstrap_ci(y_bin, arr, roc_auc_score, stratified_by_class=True)
            auc_map[meth] = {"auroc": pt, "ci95": ci}

        test_reports.append(
            {
                "candidate": name,
                "n_test_known": len(X_tk),
                "n_test_unknown": len(X_un),
                "test_known_low_n_warning": _low_n_tag(len(X_tk)),
                "test_known_accuracy": acc_pt,
                "test_known_accuracy_ci95": acc_ci,
                "test_known_macro_f1": f1_pt,
                "test_known_macro_f1_ci95": f1_ci,
                "selected_openset_methods": os_ev["selected_methods"],
                "test_auroc": auc_map,
            }
        )

    return {
        "modality": modality,
        "config_default": default_candidate,
        "chosen_model": chosen_name,
        "ci_overlap_detected": ci_overlap_detected,
        "selection_reason": selection_reason,
        "selection_split_evidence": rows,
        "post_selection_test_eval": test_reports,
    }


def run_bakeoff(cfg: AppConfig, project_root: Path | None = None) -> dict[str, Any]:
    """One-command test-safe bake-off across Audio and Vision models on any configured dataset."""
    t0 = time.perf_counter()
    root = project_root or ROOT
    m = pd.read_parquet(cfg.paths.resolve(cfg.paths.manifest_parquet, root=root))
    cache_dir = cfg.paths.resolve(cfg.paths.cache_dir, root=root) / "bakeoff"
    cache_dir.mkdir(parents=True, exist_ok=True)

    aud_embs = _load_or_build_audio_bakeoff(m, cfg, cache_dir)
    vis_embs = _load_or_build_vision_bakeoff(m, cfg, cache_dir)

    aud_default = str(cfg.audio.primary.backend)
    vis_default = (
        "bioclip_2_whole"
        if cfg.vision.encoder.backend == "bioclip_2" and cfg.vision.encoder.crop_mode == "whole_frame"
        else ("bioclip_2_crops" if cfg.vision.encoder.backend == "bioclip_2" else "dinov2_small")
    )

    audio_sel = evaluate_and_select_test_safe("audio", aud_embs, aud_default, m, cfg)
    vision_sel = evaluate_and_select_test_safe("vision", vis_embs, vis_default, m, cfg)
    fusion_exp = _evaluate_expanded_test_known_fusion(m, cfg)

    report = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "test_safe_selection_protocol": "Models selected strictly on val_known + train/calib LOOCV; CI overlap keeps config default; n<30 flagged 'low-n, indicative'. Test splits evaluated once after selection.",
        "audio": audio_sel,
        "vision": vision_sel,
        "fusion_expanded_test_known": fusion_exp,
    }
    out_path = cfg.paths.resolve(cfg.paths.outputs_dir, root=root) / "bakeoff_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Test-safe model bake-off using val_known + calib selection.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    rep = run_bakeoff(cfg, project_root=ROOT)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
