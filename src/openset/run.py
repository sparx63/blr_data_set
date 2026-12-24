"""Stage 4 CLI runner: cached-embedding open-set eval, calibration, fusion, ecology prior, withheld experiment."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio.embed import audio_cache_path
from src.audio.gate import calibrate_audio_gate_threshold
from src.config_loader import AppConfig, ensure_dirs, load_config
from src.ecology.prior import fit_ecological_prior
from src.fusion.fuse import (
    evaluate_drop_modality,
    fuse_observation_group,
    link_observations,
)
from src.models.heads import (
    ModalityHeadArtifact,
    predict_head_probs,
    train_and_calibrate_head,
)
from src.openset.evaluate import binary_openset_metrics, evaluate_modality_openset
from src.openset.scores import (
    ModalityOpenSetScorer,
    calibrate_openset_thresholds,
    fit_openset_scorer,
)
from src.schemas import (
    AudioDetail,
    ClusterInfo,
    EvidenceItem,
    FoundationHint,
    FusionDetail,
    ImageDetail,
    MissingModalityFlags,
    ObservationPrediction,
    OpenSetScores,
    SpeciesProb,
)
from src.vision.embed import vision_cache_path

_EXCLUDE_KNOWN = {"", "noise", "empty", "unknown", "background", "person", "vehicle", "conflict", "none", "nan"}

WITHHELD_SETS_DEFAULT = [
    ("config_held_out", ["frog", "sheep", "bobcat", "fox"]),
    ("withheld_set_1", ["cow", "insects", "coyote", "opossum"]),
    ("withheld_set_2", ["crow", "pig", "deer", "raccoon"]),
    ("withheld_set_3", ["hen", "rooster", "cat", "bird"]),
]


def _load_cached_npz(manifest_df: pd.DataFrame, cfg: AppConfig, root: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    """Load ONLY Stage 3 cached .npz features for every row in manifest_df (no raw forward passes)."""
    audio_cache: dict[str, dict[str, Any]] = {}
    vision_cache: dict[str, dict[str, Any]] = {}

    for _, row in manifest_df.iterrows():
        obs_id = str(row["obs_id"])
        mod = str(row["modality"]).lower()
        chash = str(row.get("content_hash") or "")
        if not chash:
            continue

        if mod == "audio":
            p = audio_cache_path(cfg, chash, root=root)
            if not p.exists():
                raise FileNotFoundError(f"Missing Stage 3 audio cache {p}. Run `python -m src.models.train` first.")
            with np.load(p, allow_pickle=False) as d:
                audio_cache[obs_id] = {
                    "embedding": d["embedding"].astype(np.float32),
                    "sample_rate_hz": int(d["sample_rate_hz"].item()),
                    "duration_s": float(d["duration_s"].item()),
                    "windows": int(d["windows"].item()),
                    "p_biological": float(d["p_biological"].item()),
                    "p_noise": float(d["p_noise"].item()),
                    "bio_gate_passed": bool(d["bio_gate_passed"].item()),
                    "is_noise": bool(d["is_noise"].item()),
                    "quality": float(d["quality"].item()),
                    "wind_burst_score": float(d["wind_burst_score"].item()),
                    "noise_ratio": float(d["noise_ratio"].item()),
                    "birdnet_top_labels": [str(x) for x in d["birdnet_top_labels"].tolist()],
                    "birdnet_top_scores": [float(x) for x in d["birdnet_top_scores"].tolist()],
                    "spectrogram_url": str(d["spectrogram_url"].item()) or None,
                }
        elif mod in {"image", "video"}:
            p = vision_cache_path(cfg, chash, root=root)
            if not p.exists():
                raise FileNotFoundError(f"Missing Stage 3 vision cache {p}. Run `python -m src.models.train` first.")
            with np.load(p, allow_pickle=False) as d:
                bbox_raw = d["bbox_xywh_norm"]
                det_cat = str(d["detector_category"].item())
                bright = float(d["brightness"].item())
                untrusted_empty = bool(d["untrusted_empty"].item()) or (det_cat == "empty" and bright < 0.22)
                vision_cache[obs_id] = {
                    "embedding": d["embedding"].astype(np.float32),
                    "quality": float(d["quality_score"].item()),
                    "blur_var": float(d["blur_var"].item()),
                    "brightness": bright,
                    "detector_category": det_cat,
                    "detector_confidence": float(d["detector_confidence"].item()),
                    "bbox_xywh_norm": bbox_raw.tolist() if bbox_raw.size == 4 else None,
                    "decision_state": "ambiguous" if untrusted_empty else str(d["decision_state"].item()),
                    "animal_found": bool(d["animal_found"].item()),
                    "bio_gate_passed": bool(d["bio_gate_passed"].item()),
                    "is_noise": False if untrusted_empty else bool(d["is_noise"].item()),
                    "p_biological": float(d["detector_confidence"].item())
                    if bool(d["bio_gate_passed"].item())
                    else 0.1,
                    "untrusted_empty": untrusted_empty,
                    "borderline_detector": str(d["decision_state"].item()) == "ambiguous" and not untrusted_empty,
                    "crop_path": str(d["crop_path"].item()) or None,
                }
    return audio_cache, vision_cache


def _gather_rows(
    manifest_df: pd.DataFrame,
    cache_map: dict[str, dict[str, Any]],
    modalities: set[str],
    split: str,
    *,
    known_classes: set[str] | None = None,
    withheld_classes: set[str] | None = None,
    include_only_bio_labelled: bool = True,
) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    xs, ys, ids, splits = [], [], [], []
    sub = manifest_df[(manifest_df["split"] == split) & (manifest_df["modality"].isin(modalities))]
    for _, r in sub.iterrows():
        oid = str(r["obs_id"])
        rec = cache_map.get(oid)
        if rec is None:
            continue
        lbl = str(r.get("species_label") or "").strip().lower()
        is_lbl = bool(r.get("is_labelled", False))
        is_noise = bool(r.get("is_noise", False))
        if include_only_bio_labelled and (not is_lbl or is_noise or lbl in _EXCLUDE_KNOWN):
            continue
        if known_classes is not None and lbl not in known_classes:
            continue
        if withheld_classes is not None and lbl not in withheld_classes:
            continue
        xs.append(rec["embedding"])
        ys.append(lbl)
        ids.append(oid)
        splits.append(str(r["split"]))
    if not xs:
        return np.zeros((0, 0), dtype=np.float32), [], [], []
    return np.stack(xs, axis=0), ys, ids, splits


def _build_per_row_payloads(
    cache_map: dict[str, dict[str, Any]],
    scorer: ModalityOpenSetScorer,
) -> dict[str, dict[str, Any]]:
    """Compute calibrated probabilities, open-set scores, novelty, and nearest refs from cached embeddings."""
    obs_ids = list(cache_map.keys())
    if not obs_ids:
        return {}
    X = np.stack([cache_map[oid]["embedding"] for oid in obs_ids], axis=0)
    probs, _ = predict_head_probs(scorer.head_artifact, X)
    raw = scorer.score_batch(X)
    fused_nov = scorer.rank_average(raw, methods=scorer.selected_methods)
    classes = scorer.classes

    out: dict[str, dict[str, Any]] = {}
    for i, oid in enumerate(obs_ids):
        rec = dict(cache_map[oid])
        p_row = probs[i]
        p_dict = {classes[j]: float(p_row[j]) for j in range(len(classes))}
        top_idx = int(np.argmax(p_row))
        rec["probs_dict"] = p_dict
        rec["top_species_name"] = classes[top_idx]
        rec["top_species_prob"] = float(p_row[top_idx])
        rec["msp_score"] = round(float(raw["msp"][i]), 4)
        rec["energy_score"] = round(float(raw["energy"][i]), 4)
        rec["knn_cosine_dist"] = round(float(raw["knn"][i]), 4)
        rec["mahalanobis_dist"] = round(float(raw["mahalanobis"][i]), 4)
        rec["novelty_fused"] = round(float(fused_nov[i]), 4)
        rec["threshold"] = float(scorer.threshold)
        rec["nearest_refs"] = scorer.nearest_neighbors(X[i], k=3)
        out[oid] = rec
    return out


def _noise_vs_bio_eval(
    manifest_df: pd.DataFrame, cache_map: dict[str, dict[str, Any]], modalities: set[str]
) -> dict[str, Any]:
    """Evaluate biological gate noise vs biological detection on test_noise vs (test_known + test_unknown)."""
    sub = manifest_df[
        manifest_df["split"].isin(["test_noise", "test_known", "test_unknown"])
        & manifest_df["modality"].isin(modalities)
    ]
    y_noise = []
    scores = []
    for _, r in sub.iterrows():
        rec = cache_map.get(str(r["obs_id"]))
        if rec is None:
            continue
        is_n = 1 if (str(r["split"]) == "test_noise" or bool(r.get("is_noise", False))) else 0
        y_noise.append(is_n)
        # Higher score = more likely noise
        p_noise = 1.0 - float(rec.get("p_biological", 0.5))
        scores.append(p_noise)
    metrics = binary_openset_metrics(np.array(y_noise, dtype=np.int32), np.array(scores, dtype=np.float32))
    return {"n_total": len(y_noise), "n_noise": int(sum(y_noise)), **metrics}


def run_withheld_species_experiment(
    manifest_df: pd.DataFrame,
    audio_cache: dict[str, dict[str, Any]],
    vision_cache: dict[str, dict[str, Any]],
    base_artifacts: dict[str, ModalityHeadArtifact],
    cfg: AppConfig,
) -> dict[str, Any]:
    """Withhold >=3 different species sets, recalibrate at fixed known recall, measure unknown detection spread."""
    runs: list[dict[str, Any]] = []
    band = float(cfg.openset.novelty_band)
    fixed_known_recall = float(cfg.openset.calibration_tpr_known)

    for set_name, withheld_list in WITHHELD_SETS_DEFAULT:
        withheld = {s.strip().lower() for s in withheld_list}
        per_mod: dict[str, Any] = {}

        for mod_key, mod_set, cmap in (
            ("audio", {"audio"}, audio_cache),
            ("vision", {"image", "video"}, vision_cache),
        ):
            if set_name == "config_held_out":
                head = base_artifacts[mod_key]
                known_set = set(head.classes)
                X_tr, y_tr, id_tr, sp_tr = _gather_rows(manifest_df, cmap, mod_set, "train", known_classes=known_set)
                X_cal, _, _, sp_cal = _gather_rows(manifest_df, cmap, mod_set, "calib", known_classes=known_set)
                X_kn_t, _, _, _ = _gather_rows(manifest_df, cmap, mod_set, "test_known", known_classes=known_set)
                X_un_t, _, _, _ = _gather_rows(manifest_df, cmap, mod_set, "test_unknown", withheld_classes=withheld)
            else:
                all_bio_train = (
                    set(
                        manifest_df[
                            (manifest_df["split"] == "train")
                            & (manifest_df["modality"].isin(mod_set))
                            & (manifest_df["is_labelled"] == True)
                            & (~manifest_df["is_noise"].astype(bool))
                        ]["species_label"]
                        .astype(str)
                        .str.lower()
                    )
                    - _EXCLUDE_KNOWN
                )
                known_set = all_bio_train - withheld
                if len(known_set) < 2:
                    continue
                X_tr, y_tr, id_tr, sp_tr = _gather_rows(manifest_df, cmap, mod_set, "train", known_classes=known_set)
                X_cal, y_cal, _, sp_cal = _gather_rows(manifest_df, cmap, mod_set, "calib", known_classes=known_set)
                X_val, y_val, _, _ = _gather_rows(manifest_df, cmap, mod_set, "val_known", known_classes=known_set)
                head = train_and_calibrate_head(mod_key, X_tr, y_tr, X_cal, y_cal, X_val, y_val, cfg)
                X_kn_t, _, _, _ = _gather_rows(manifest_df, cmap, mod_set, "test_known", known_classes=known_set)
                # Unknown eval combines val_known + test_known rows belonging to withheld species!
                X_un_v, _, _, _ = _gather_rows(manifest_df, cmap, mod_set, "val_known", withheld_classes=withheld)
                X_un_t2, _, _, _ = _gather_rows(manifest_df, cmap, mod_set, "test_known", withheld_classes=withheld)
                X_un_t = (
                    np.concatenate([X_un_v, X_un_t2], axis=0)
                    if len(X_un_v) and len(X_un_t2)
                    else (X_un_v if len(X_un_v) else X_un_t2)
                )

            if len(X_kn_t) == 0 or len(X_un_t) == 0:
                continue

            scorer = fit_openset_scorer(mod_key, head, X_tr, y_tr, id_tr, sp_tr, cfg)
            ev = evaluate_modality_openset(scorer, X_cal, sp_cal, X_kn_t, X_un_t, cfg)
            calibrate_openset_thresholds(scorer, X_cal, sp_cal, cfg, selected_methods=ev["selected_methods"])

            raw_un = scorer.score_batch(X_un_t)
            nov_un = scorer.rank_average(raw_un, methods=ev["selected_methods"])
            raw_kn = scorer.score_batch(X_kn_t)
            nov_kn = scorer.rank_average(raw_kn, methods=ev["selected_methods"])

            per_mod[mod_key] = {
                "n_known_test": len(X_kn_t),
                "n_withheld_test": len(X_un_t),
                "selected_methods": ev["selected_methods"],
                "auroc": ev["fused"]["auroc"],
                "aupr": ev["fused"]["aupr"],
                "fpr_at_95_tpr": ev["fused"]["fpr_at_95_tpr"],
                "calib_threshold": ev["calib_threshold"],
                "known_recall_observed": round(float(np.mean(nov_kn <= ev["calib_threshold"])), 4),
                "withheld_flagged_at_threshold": round(float(np.mean(nov_un > ev["calib_threshold"])), 4),
                "withheld_flagged_strict_band": round(float(np.mean(nov_un > (ev["calib_threshold"] + band))), 4),
            }

        runs.append({"set_name": set_name, "withheld_species": withheld_list, "modalities": per_mod})

    summary: dict[str, Any] = {}
    for mod_key in ("audio", "vision"):
        vals_th = [
            r["modalities"][mod_key]["withheld_flagged_at_threshold"] for r in runs if mod_key in r["modalities"]
        ]
        vals_strict = [
            r["modalities"][mod_key]["withheld_flagged_strict_band"] for r in runs if mod_key in r["modalities"]
        ]
        vals_auc = [
            r["modalities"][mod_key]["auroc"]
            for r in runs
            if mod_key in r["modalities"] and r["modalities"][mod_key]["auroc"] is not None
        ]
        if vals_th:
            summary[mod_key] = {
                "n_sets": len(vals_th),
                "fixed_known_recall_target": fixed_known_recall,
                "unknown_recall_at_th_mean": round(float(np.mean(vals_th)), 4),
                "unknown_recall_at_th_min": round(float(np.min(vals_th)), 4),
                "unknown_recall_at_th_max": round(float(np.max(vals_th)), 4),
                "unknown_recall_at_th_std": round(float(np.std(vals_th)), 4),
                "unknown_recall_strict_mean": round(float(np.mean(vals_strict)), 4),
                "auroc_mean": round(float(np.mean(vals_auc)), 4) if vals_auc else None,
                "auroc_spread": f"{min(vals_auc):.4f}..{max(vals_auc):.4f}" if vals_auc else None,
            }

    return {"runs": runs, "summary": summary}


def _append_stage4_experiments(exp_path: Path, cmd: str, eval_report: dict[str, Any]) -> None:
    lines = [
        f"## Stage 4 Open-Set, Fusion & Ecology ({eval_report['timestamp_utc']})",
        f"- **Command:** `{cmd}`",
        "- **Open-Set Scorers (`test_known` vs held-out `test_unknown`, thresholds on `calib` ONLY):**",
        "| Modality | Method | AUROC | AUPR | FPR@95%TPR | Selected |",
        "|---|---|---:|---:|---:|---|",
    ]
    for mod in ("audio", "vision"):
        m_ev = eval_report["openset"].get(mod, {})
        sel = set(m_ev.get("selected_methods") or [])
        for meth, stats in (m_ev.get("methods") or {}).items():
            mark = "yes" if meth in sel else "no"
            lines.append(f"| {mod} | {meth} | {stats['auroc']} | {stats['aupr']} | {stats['fpr_at_95_tpr']} | {mark} |")
        fused = m_ev.get("fused") or {}
        if fused:
            lines.append(
                f"| {mod} | **rank_avg({','.join(m_ev.get('selected_methods', []))})** | **{fused.get('auroc')}** | **{fused.get('aupr')}** | **{fused.get('fpr_at_95_tpr')}** | calib_th={m_ev.get('calib_threshold')} |"
            )

    lines.append("- **Noise vs Biological Gate (`test_noise` vs `test_known + test_unknown`):**")
    for mod in ("audio", "vision"):
        nv = eval_report["noise_vs_bio"].get(mod, {})
        lines.append(
            f"  - `{mod}` (n={nv.get('n_total')}, noise={nv.get('n_noise')}): AUROC=`{nv.get('auroc')}`, AUPR=`{nv.get('aupr')}`, FPR@95%TPR=`{nv.get('fpr_at_95_tpr')}`"
        )

    lines.append("- **Drop-Modality Fusion Ablation (`test_known`):**")
    for mode, dm in eval_report["drop_modality"].items():
        lines.append(
            f"  - `{mode}`: accuracy=`{dm['accuracy']}` (n={dm['n_test_known']}), macro_F1=`{dm['macro_f1']}`, paired_acc=`{dm['paired_accuracy']}` (n={dm['n_paired_known']})"
        )

    lines.append("- **Withheld-Species Experiment (fixed target known recall = 0.90 on `calib`):**")
    lines.append("| Set | Modality | Withheld Species | AUROC | Known Recall | Unknown Flagged @th | Strict (+band) |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for run_item in eval_report["withheld_experiment"]["runs"]:
        for mod, ms in run_item["modalities"].items():
            lines.append(
                f"| {run_item['set_name']} | {mod} | {', '.join(run_item['withheld_species'])} | {ms['auroc']} | {ms['known_recall_observed']} | {ms['withheld_flagged_at_threshold']} | {ms['withheld_flagged_strict_band']} |"
            )
    for mod, sm in eval_report["withheld_experiment"]["summary"].items():
        lines.append(
            f"- **Withheld Spread ({mod}, n_sets={sm['n_sets']}):** mean_unknown_recall=`{sm['unknown_recall_at_th_mean']}` (range `{sm['unknown_recall_at_th_min']}..{sm['unknown_recall_at_th_max']}`, std=`{sm['unknown_recall_at_th_std']}`), mean_AUROC=`{sm['auroc_mean']}` (`{sm['auroc_spread']}`)"
        )

    existing = exp_path.read_text(encoding="utf-8") if exp_path.exists() else ""
    marker = "## Stage 4 Open-Set, Fusion & Ecology"
    if marker in existing:
        existing = existing.split(marker, 1)[0]
    exp_path.write_text((existing.rstrip() + "\n\n" + "\n".join(lines) + "\n").lstrip(), encoding="utf-8")


def run_stage4(cfg: AppConfig, project_root: Path | None = None, command_str: str = "") -> dict[str, Any]:
    """Run Stage 4 open-set, fusion, ecology prior & withheld experiments strictly on cached embeddings."""
    root = project_root or ROOT
    ensure_dirs(cfg, root=root)

    manifest_path = cfg.paths.resolve(cfg.paths.manifest_parquet, root=root)
    manifest_df = pd.read_parquet(manifest_path)

    bundle_path = cfg.paths.resolve(cfg.models.bundle_path, root=root)
    bundle = joblib.load(bundle_path)
    artifacts: dict[str, ModalityHeadArtifact] = bundle["artifacts"]

    audio_cache, vision_cache = _load_cached_npz(manifest_df, cfg, root)
    aud_cal_rows = manifest_df[(manifest_df["split"] == "calib") & (manifest_df["modality"] == "audio")]
    if len(aud_cal_rows) > 0:
        cal_pb = np.array([audio_cache[str(oid)]["p_biological"] for oid in aud_cal_rows["obs_id"]], dtype=np.float32)
        cal_in = aud_cal_rows["is_noise"].astype(bool).to_numpy()
        audio_gate_th = calibrate_audio_gate_threshold(cal_pb, cal_in, aud_cal_rows["split"].astype(str).tolist())
        border_min = float(cfg.gates.audio_borderline_min)
        for rec in audio_cache.values():
            pb = float(rec["p_biological"])
            rec["bio_gate_passed"] = bool(pb >= audio_gate_th)
            rec["is_noise"] = bool(pb < border_min)

    held_out = {s.strip().lower() for s in cfg.data.splits.held_out_unknown_species}

    scorers: dict[str, ModalityOpenSetScorer] = {}
    openset_eval: dict[str, Any] = {}
    noise_eval: dict[str, Any] = {}

    for mod_key, mod_set, cmap in (
        ("audio", {"audio"}, audio_cache),
        ("vision", {"image", "video"}, vision_cache),
    ):
        head = artifacts[mod_key]
        known_set = set(head.classes)
        X_tr, y_tr, id_tr, sp_tr = _gather_rows(manifest_df, cmap, mod_set, "train", known_classes=known_set)
        X_cal, _, _, sp_cal = _gather_rows(manifest_df, cmap, mod_set, "calib", known_classes=known_set)
        X_kn_t, _, _, _ = _gather_rows(manifest_df, cmap, mod_set, "test_known", known_classes=known_set)
        X_un_t, _, _, _ = _gather_rows(manifest_df, cmap, mod_set, "test_unknown", withheld_classes=held_out)

        scorer = fit_openset_scorer(mod_key, head, X_tr, y_tr, id_tr, sp_tr, cfg)
        ev = evaluate_modality_openset(scorer, X_cal, sp_cal, X_kn_t, X_un_t, cfg)
        scorers[mod_key] = scorer
        openset_eval[mod_key] = ev
        noise_eval[mod_key] = _noise_vs_bio_eval(manifest_df, cmap, mod_set)

    audio_obs_map = _build_per_row_payloads(audio_cache, scorers["audio"])
    vision_obs_map = _build_per_row_payloads(vision_cache, scorers["vision"])

    all_classes = sorted(set(artifacts["audio"].classes) | set(artifacts["vision"].classes))
    eco_prior = fit_ecological_prior(manifest_df, all_classes, cfg, project_root=root)

    groups = link_observations(manifest_df, cfg)
    drop_mod_eval = evaluate_drop_modality(groups, audio_obs_map, vision_obs_map, eco_prior, cfg)
    withheld_exp = run_withheld_species_experiment(manifest_df, audio_cache, vision_cache, artifacts, cfg)

    predictions: list[dict[str, Any]] = []
    state_counts = {"known": 0, "potential_unknown": 0, "noise": 0, "ambiguous": 0}
    conflict_count = 0

    for grp in groups:
        a_row = grp["audio_row"]
        v_row = grp["vision_row"]
        ref_row = a_row or v_row
        a_obs = audio_obs_map.get(str(a_row["obs_id"])) if a_row else None
        v_obs = vision_obs_map.get(str(v_row["obs_id"])) if v_row else None

        fused = fuse_observation_group(
            audio_obs=a_obs,
            vision_obs=v_obs,
            eco_prior=eco_prior,
            site=ref_row.get("site"),
            habitat=ref_row.get("habitat"),
            elevation_m=ref_row.get("elevation"),
            timestamp=ref_row.get("timestamp"),
            cfg=cfg,
            link_reason=str(grp.get("link_reason") or "explicit_link_id"),
            dt_s=grp.get("dt_s"),
            same_subject=grp.get("same_subject"),
        )
        outcome = fused["outcome"]
        state_counts[outcome.state] += 1
        if fused["conflict"]:
            conflict_count += 1

        audio_detail = None
        if a_row and a_obs:
            top_a = sorted(a_obs["probs_dict"].items(), key=lambda kv: -kv[1])[:5]
            audio_detail = AudioDetail(
                file=str(a_row["file_path"]),
                sample_rate_hz=a_obs["sample_rate_hz"],
                duration_s=a_obs["duration_s"],
                windows=a_obs["windows"],
                bio_gate_passed=a_obs["bio_gate_passed"],
                is_noise=a_obs["is_noise"],
                p_noise=a_obs["p_noise"],
                noise_ratio=a_obs["noise_ratio"],
                wind_burst_score=a_obs["wind_burst_score"],
                overlap_count=0,
                quality=a_obs["quality"],
                novelty=a_obs["novelty_fused"],
                top_species=[SpeciesProb(species=k, prob=round(v, 4)) for k, v in top_a],
                birdnet_top_hints=[
                    FoundationHint(label=lbl, score=round(sc, 4))
                    for lbl, sc in zip(a_obs["birdnet_top_labels"][:3], a_obs["birdnet_top_scores"][:3])
                ],
                spectrogram_url=a_obs["spectrogram_url"],
            )

        image_detail = None
        if v_row and v_obs:
            top_v = sorted(v_obs["probs_dict"].items(), key=lambda kv: -kv[1])[:5]
            cat = v_obs["detector_category"]
            if cat not in {"animal", "person", "vehicle", "empty"}:
                cat = "empty"
            image_detail = ImageDetail(
                file=str(v_row["file_path"]),
                crop_url=f"/media/crop/{Path(v_obs['crop_path']).name}" if v_obs.get("crop_path") else None,
                quality=v_obs["quality"],
                blur_var=v_obs["blur_var"],
                brightness=v_obs["brightness"],
                bio_gate_passed=v_obs["bio_gate_passed"],
                animal_found=v_obs["animal_found"],
                detector_category=cat,
                detector_confidence=v_obs["detector_confidence"],
                bbox_xywh_norm=v_obs["bbox_xywh_norm"],
                is_noise=v_obs["is_noise"],
                p_noise=round(1.0 - float(v_obs.get("p_biological", 0.5)), 4),
                novelty=v_obs["novelty_fused"],
                top_species=[SpeciesProb(species=k, prob=round(v, 4)) for k, v in top_v],
            )

        evidence: list[EvidenceItem] = []
        if a_obs:
            for ref in a_obs["nearest_refs"][:2]:
                evidence.append(
                    EvidenceItem(
                        kind="nearest_reference",
                        modality="audio",
                        summary=f"Nearest acoustic reference: {ref['species']} (cosine dist={ref['distance']})",
                        label=ref["species"],
                        distance=ref["distance"],
                        ref_obs_id=ref["obs_id"],
                    )
                )
            if a_obs["birdnet_top_labels"]:
                evidence.append(
                    EvidenceItem(
                        kind="foundation_hint",
                        modality="audio",
                        summary=f"BirdNET 3.0 top hit: {a_obs['birdnet_top_labels'][0]} ({a_obs['birdnet_top_scores'][0]:.2f})",
                        label=a_obs["birdnet_top_labels"][0],
                        score=a_obs["birdnet_top_scores"][0],
                        media_url=a_obs["spectrogram_url"],
                    )
                )
        if v_obs:
            for ref in v_obs["nearest_refs"][:2]:
                evidence.append(
                    EvidenceItem(
                        kind="nearest_reference",
                        modality="image",
                        summary=f"Nearest visual reference: {ref['species']} (cosine dist={ref['distance']})",
                        label=ref["species"],
                        distance=ref["distance"],
                        ref_obs_id=ref["obs_id"],
                    )
                )
            evidence.append(
                EvidenceItem(
                    kind="detector_crop",
                    modality="image",
                    summary=f"MegaDetector: {v_obs['detector_category']} (conf={v_obs['detector_confidence']:.2f})",
                    label=v_obs["detector_category"],
                    score=v_obs["detector_confidence"],
                )
            )
        evidence.extend(fused["extra_evidence"])

        used = fused["modalities_used"]
        selected_methods = (
            scorers["audio"].selected_methods
            if used == ["audio"]
            else scorers["vision"].selected_methods
            if used == ["image"]
            else sorted(set(scorers["audio"].selected_methods) | set(scorers["vision"].selected_methods))
        )
        ref_src = a_obs if used == ["audio"] or (a_obs and not v_obs) else v_obs

        os_scores = OpenSetScores(
            novelty_fused=fused["novelty_fused"],
            threshold_applied=fused["threshold_applied"],
            band=float(cfg.openset.novelty_band),
            scoring_methods_used=selected_methods,
            msp_score=ref_src["msp_score"] if ref_src else None,
            energy_score=ref_src["energy_score"] if ref_src else None,
            knn_cosine_dist=ref_src["knn_cosine_dist"] if ref_src else None,
            mahalanobis_dist=ref_src["mahalanobis_dist"] if ref_src else None,
        )

        prelim_prio = round(
            float(
                np.clip(
                    fused["novelty_fused"] if outcome.state in {"potential_unknown", "ambiguous"} else 0.15, 0.0, 1.0
                )
            ),
            4,
        )
        explanation = (
            f"State {outcome.state} ({outcome.reason}; conf={outcome.confidence:.2f}). {fused['plausibility_text']}"
        )

        pred = ObservationPrediction(
            obs_id=str(grp["group_key"]),
            timestamp=str(ref_row.get("timestamp") or "2026-01-01T00:00:00"),
            site=str(ref_row.get("site") or "unknown_site"),
            device=str(ref_row.get("device") or "unknown_device"),
            split=str(ref_row.get("split") or "unlabeled"),
            lat=float(ref_row.get("lat")) if pd.notna(ref_row.get("lat")) else 11.41,
            lon=float(ref_row.get("lon")) if pd.notna(ref_row.get("lon")) else 76.69,
            true_species=str(ref_row["species_label"]) if pd.notna(ref_row.get("species_label")) else None,
            pair_note=grp["link_reason"],
            state=outcome.state,
            species=outcome.species,
            confidence=outcome.confidence,
            investigation_priority=prelim_prio,
            priority_breakdown=None,
            cluster_id=None,
            missing_modality_flags=MissingModalityFlags(
                audio_missing=a_row is None,
                image_missing=v_row is None,
                audio_unreadable=False,
                image_unreadable=False,
                video_missing=True,
                single_modality_fallback=(a_row is None) ^ (v_row is None),
            ),
            audio=audio_detail,
            image=image_detail,
            habitat=fused["habitat_context"],
            fusion=FusionDetail(
                state=outcome.state,
                species=outcome.species,
                candidate=outcome.candidate,
                confidence=outcome.confidence,
                modalities_used=fused["modalities_used"],
                association_type=fused.get("association_type", "single_modality"),
                association_reason=fused.get("association_reason"),
                associated_taxa=fused.get("associated_taxa") or [],
                missing_optional_modality_note=fused.get("missing_optional_modality_note"),
                conflict=fused["conflict"],
                conflict_detail=fused["conflict_detail"],
                plausibility=fused["habitat_context"].plausibility,
                openset_scores=os_scores,
            ),
            cluster=ClusterInfo(),
            evidence=evidence,
            explanation=explanation,
        )
        predictions.append(pred.model_dump())

    preds_path = cfg.paths.resolve(cfg.paths.predictions_json, root=root)
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    preds_path.write_text(json.dumps(predictions, indent=2), encoding="utf-8")

    eval_report = {
        "stage": "stage_4_openset_fusion_ecology",
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_predictions": len(predictions),
        "state_counts": state_counts,
        "conflicts_detected": conflict_count,
        "openset": openset_eval,
        "noise_vs_bio": noise_eval,
        "drop_modality": drop_mod_eval,
        "withheld_experiment": withheld_exp,
        "predictions_json": str(preds_path),
    }

    eval_out_path = cfg.paths.resolve(cfg.paths.outputs_dir, root=root) / "openset_eval.json"
    eval_out_path.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

    metrics_path = cfg.paths.resolve(cfg.paths.metrics_json, root=root)
    m_json = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    m_json["stage_4"] = eval_report
    metrics_path.write_text(json.dumps(m_json, indent=2), encoding="utf-8")

    exp_path = cfg.paths.resolve(cfg.models.experiments_md, root=root)
    _append_stage4_experiments(
        exp_path, command_str or "python -m src.openset.run --config configs/default.yaml", eval_report
    )

    return eval_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 open-set, fusion & ecology runner using cached embeddings.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    rep = run_stage4(cfg, project_root=ROOT, command_str="python -m src.openset.run --config configs/default.yaml")
    # Print concise summary without dumping giant prediction lists.
    concise = {k: v for k, v in rep.items() if k != "predictions_json"}
    concise["predictions_json"] = rep["predictions_json"]
    print(json.dumps(concise, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
