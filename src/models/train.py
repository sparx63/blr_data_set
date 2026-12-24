"""Stage 3 training & evaluation CLI: extract/load cached embeddings, fit & calibrate heads, save metrics."""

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

from scripts.extract_embeddings import extract_manifest_embeddings
from src.config_loader import AppConfig, ensure_dirs, load_config
from src.models.heads import (
    ModalityHeadArtifact,
    evaluate_predictions,
    predict_head_probs,
    train_and_calibrate_head,
)
from src.vision.embed import active_vision_backend

_EXCLUDE_KNOWN_LABELS = {"", "noise", "empty", "unknown", "background", "person", "vehicle", "none", "nan"}


def _collect_split_arrays(
    manifest_df: pd.DataFrame,
    records: dict[str, dict[str, Any]],
    modalities: set[str],
    held_out: set[str],
    split_name: str,
    known_only: bool = True,
    require_classes: set[str] | None = None,
) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    """Collect (X, labels, qualities, obs_ids) for a manifest split & modality group."""
    xs: list[np.ndarray] = []
    ys: list[str] = []
    qs: list[float] = []
    ids: list[str] = []

    sub = manifest_df[(manifest_df["split"] == split_name) & (manifest_df["modality"].isin(modalities))]
    for _, row in sub.iterrows():
        obs_id = str(row["obs_id"])
        rec = records.get(obs_id)
        if rec is None:
            continue
        lbl = str(row.get("species_label") or "").strip().lower()
        is_lbl = bool(row.get("is_labelled", False))
        if known_only:
            if not is_lbl or lbl in _EXCLUDE_KNOWN_LABELS or lbl in held_out:
                continue
            if require_classes is not None and lbl not in require_classes:
                continue
        xs.append(np.asarray(rec["embedding"], dtype=np.float32))
        ys.append(lbl)
        qs.append(float(rec.get("quality", rec.get("quality_score", 0.5))))
        ids.append(obs_id)

    if not xs:
        return np.zeros((0, 0), dtype=np.float32), [], np.zeros(0, dtype=np.float32), []
    return np.stack(xs, axis=0), ys, np.asarray(qs, dtype=np.float32), ids


def _evaluate_gate_on_splits(
    manifest_df: pd.DataFrame,
    records: dict[str, dict[str, Any]],
    modalities: set[str],
) -> dict[str, Any]:
    """Measure biological gate / detector accuracy on test_noise vs biological test_known+test_unknown."""
    bio_rows = manifest_df[
        manifest_df["split"].isin(["test_known", "test_unknown"]) & manifest_df["modality"].isin(modalities)
    ]
    noise_rows = manifest_df[(manifest_df["split"] == "test_noise") & manifest_df["modality"].isin(modalities)]

    bio_passed = 0
    bio_total = 0
    for _, r in bio_rows.iterrows():
        rec = records.get(str(r["obs_id"]))
        if rec is None:
            continue
        bio_total += 1
        if bool(rec.get("bio_gate_passed")):
            bio_passed += 1

    noise_flagged = 0
    noise_total = 0
    ambig_empty = 0
    for _, r in noise_rows.iterrows():
        rec = records.get(str(r["obs_id"]))
        if rec is None:
            continue
        noise_total += 1
        if bool(rec.get("is_noise")):
            noise_flagged += 1
        if bool(rec.get("untrusted_empty")):
            ambig_empty += 1

    return {
        "bio_pass_rate": round(bio_passed / bio_total, 4) if bio_total else None,
        "bio_total": bio_total,
        "noise_catch_rate": round(noise_flagged / noise_total, 4) if noise_total else None,
        "noise_total": noise_total,
        "untrusted_empty_marked_ambiguous": ambig_empty,
    }


def _append_experiments_md(
    exp_path: Path,
    command_str: str,
    report: dict[str, Any],
) -> None:
    """Write or append an auditable Stage 3 experiment entry in docs/EXPERIMENTS.md."""
    exp_path.parent.mkdir(parents=True, exist_ok=True)
    header = "# Experiments & Benchmarks Log\n\nEvery metric below is `VERIFIED` from a recorded CLI run with explicit split and command.\n\n"
    if not exp_path.exists():
        exp_path.write_text(header, encoding="utf-8")

    lines = [
        f"## Stage 3 Run ({report['timestamp_utc']})",
        f"- **Command:** `{command_str}`",
        f"- **Data mode:** `{'proxy' if report['is_proxy_data'] else 'official'}` (`{report['manifest_rows']}` rows)",
        f"- **Models:** audio=`{report['models']['audio_primary']}`, audio_secondary=`{report['models']['audio_secondary']}`, vision_detector=`{report['models']['vision_detector']}`, vision_encoder=`{report['models']['vision_encoder']}`",
        f"- **Measured Latency:** audio_window=`{report['latency']['mean_audio_window_ms']} ms/window` (`{report['latency']['mean_audio_clip_ms']} ms/clip`), vision=`{report['latency']['mean_image_ms']} ms/image`",
    ]
    for mod in ("audio", "vision"):
        m = report["modalities"].get(mod)
        if not m or m.get("status") != "trained":
            lines.append(
                f"- **{mod.title()} Head:** skipped ({m.get('reason', 'insufficient_classes') if m else 'missing'})"
            )
            continue
        comp = m["head_selection"]
        cal = m["calibration_calib_split"]
        vk = m["eval"]["val_known"]
        tk = m["eval"]["test_known"]
        gt = m["gate_eval"]
        lines.extend(
            [
                f"- **{mod.title()} Head (`{m['head_type']}`):** val_known LR acc=`{comp['logreg_val_accuracy']}` / F1=`{comp['logreg_val_macro_f1']}`, MLP acc=`{comp['mlp_val_accuracy']}` / F1=`{comp['mlp_val_macro_f1']}`",
                f"  - `calib` temperature scaling (`T={cal['temperature']}`): ECE before=`{cal['ece_before']}` -> after=`{cal['ece_after']}` (NLL `{cal['nll_before']}` -> `{cal['nll_after']}`)",
                f"  - `val_known` (n={vk['n_samples']}): acc=`{vk['accuracy']}`, macro_F1=`{vk['macro_f1']}`, ECE=`{vk['ece']}`, clean_acc=`{vk['clean_subset']['accuracy']}` (n={vk['clean_subset']['n']}), low_q_acc=`{vk['low_quality_subset']['accuracy']}` (n={vk['low_quality_subset']['n']})",
                f"  - `test_known` (n={tk['n_samples']}): acc=`{tk['accuracy']}`, macro_F1=`{tk['macro_f1']}`, ECE=`{tk['ece']}`, per_class_recall=`{tk['per_class_recall']}`, clean_acc=`{tk['clean_subset']['accuracy']}` (n={tk['clean_subset']['n']}), low_q_acc=`{tk['low_quality_subset']['accuracy']}` (n={tk['low_quality_subset']['n']})",
                f"  - Gate (`test_known+test_unknown` / `test_noise`): bio_pass=`{gt['bio_pass_rate']}` (n={gt['bio_total']}), noise_catch=`{gt['noise_catch_rate']}` (n={gt['noise_total']}), untrusted_empty_ambiguous=`{gt['untrusted_empty_marked_ambiguous']}`",
            ]
        )
    lines.append("")

    existing = exp_path.read_text(encoding="utf-8")
    exp_path.write_text(existing.rstrip() + "\n\n" + "\n".join(lines), encoding="utf-8")


def run_stage3_training(
    cfg: AppConfig,
    project_root: Path | None = None,
    command_str: str = "python -m src.models.train --config configs/default.yaml",
    save_media: bool = False,
    overwrite_cache: bool = False,
) -> dict[str, Any]:
    """Run Stage 3 feature extraction/cache lookup, train & calibrate known heads, evaluate, save outputs."""
    root = project_root or ROOT
    ensure_dirs(cfg, root=root)

    manifest_path = cfg.paths.resolve(cfg.paths.manifest_parquet, root=root)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}. Run `python -m src.data.build` first.")
    manifest_df = pd.read_parquet(manifest_path)

    ext = extract_manifest_embeddings(
        manifest_df,
        cfg,
        project_root=root,
        save_media=save_media,
        overwrite=overwrite_cache,
    )
    records_by_mod = {"audio": ext["audio"], "vision": ext["vision"]}
    held_out = {s.strip().lower() for s in cfg.data.splits.held_out_unknown_species}

    trained_artifacts: dict[str, ModalityHeadArtifact] = {}
    modality_reports: dict[str, Any] = {}

    modality_map = {"audio": {"audio"}, "vision": {"image", "video"}}
    for mod_key, mod_set in modality_map.items():
        recs = records_by_mod[mod_key]
        X_tr, y_tr, _, _ = _collect_split_arrays(manifest_df, recs, mod_set, held_out, "train")
        unique_classes = sorted(set(y_tr))
        if len(unique_classes) < 2 or len(X_tr) < 4:
            modality_reports[mod_key] = {
                "status": "skipped",
                "reason": f"insufficient_training_classes ({unique_classes})",
            }
            continue

        cls_set = set(unique_classes)
        X_cal, y_cal, _, _ = _collect_split_arrays(
            manifest_df, recs, mod_set, held_out, "calib", require_classes=cls_set
        )
        X_val, y_val, q_val, _ = _collect_split_arrays(
            manifest_df, recs, mod_set, held_out, "val_known", require_classes=cls_set
        )
        X_tst, y_tst, q_tst, _ = _collect_split_arrays(
            manifest_df, recs, mod_set, held_out, "test_known", require_classes=cls_set
        )

        artifact = train_and_calibrate_head(mod_key, X_tr, y_tr, X_cal, y_cal, X_val, y_val, cfg)
        trained_artifacts[mod_key] = artifact
        cls_to_idx = {c: i for i, c in enumerate(artifact.classes)}

        eval_results: dict[str, Any] = {}
        for sname, X_ev, y_ev, q_ev in (
            ("val_known", X_val, y_val, q_val),
            ("test_known", X_tst, y_tst, q_tst),
        ):
            if len(X_ev) > 0:
                probs, _ = predict_head_probs(artifact, X_ev)
                y_idx = np.array([cls_to_idx[y] for y in y_ev], dtype=np.int64)
                eval_results[sname] = evaluate_predictions(
                    probs,
                    y_idx,
                    artifact.classes,
                    qualities=q_ev,
                    low_quality_threshold=float(cfg.models.low_quality_threshold),
                    n_bins=int(cfg.models.ece_bins),
                )
            else:
                eval_results[sname] = evaluate_predictions(
                    np.zeros((0, len(artifact.classes))),
                    np.zeros(0, dtype=np.int64),
                    artifact.classes,
                )

        modality_reports[mod_key] = {
            "status": "trained",
            "head_type": artifact.head_type,
            "classes": artifact.classes,
            "train_samples": len(X_tr),
            "head_selection": artifact.selection_comparison,
            "calibration_calib_split": artifact.calib_summary,
            "eval": eval_results,
            "gate_eval": _evaluate_gate_on_splits(manifest_df, recs, mod_set),
        }

    bundle_path = cfg.paths.resolve(cfg.models.bundle_path, root=root)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "version": cfg.project.version,
            "seed": cfg.project.seed,
            "vision_backend": active_vision_backend(cfg)[0],
            "audio_backend": cfg.audio.primary.backend,
            "artifacts": trained_artifacts,
        },
        bundle_path,
    )

    vis_backend, vis_model_id = active_vision_backend(cfg)
    report: dict[str, Any] = {
        "stage": "stage_3_audio_vision_heads",
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "is_proxy_data": bool(manifest_df["is_proxy"].all()) if "is_proxy" in manifest_df.columns else False,
        "manifest_rows": len(manifest_df),
        "seed": int(cfg.project.seed),
        "models": {
            "audio_primary": f"{cfg.audio.primary.backend}-{cfg.audio.primary.runtime}-{cfg.audio.primary.precision}",
            "audio_secondary": cfg.audio.secondary.backend if cfg.audio.secondary.enabled else "disabled",
            "vision_detector": f"{cfg.vision.detector.backend}-{cfg.vision.detector.model_variant}",
            "vision_encoder": f"{vis_backend} ({vis_model_id})",
        },
        "latency": ext["stats"],
        "modalities": modality_reports,
        "bundle_path": str(bundle_path),
    }

    metrics_path = cfg.paths.resolve(cfg.paths.metrics_json, root=root)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    exp_path = cfg.paths.resolve(cfg.models.experiments_md, root=root)
    _append_experiments_md(exp_path, command_str, report)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train & calibrate Stage 3 known-species heads.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--fallback-vision", action="store_true", help="Use fast vision fallback (dinov2_small).")
    parser.add_argument("--secondary-audio", action="store_true", help="Enable secondary audio embedder (CLAP/PANNs).")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed.")
    parser.add_argument("--save-media", action="store_true", help="Also export spectrograms & crops.")
    parser.add_argument("--overwrite-cache", action="store_true", help="Recompute cached embeddings.")
    args = parser.parse_args()

    overrides: dict[str, Any] = {}
    if args.fallback_vision:
        overrides.setdefault("vision", {}).setdefault("encoder", {})["use_fast_fallback"] = True
    if args.secondary_audio:
        overrides.setdefault("audio", {}).setdefault("secondary", {})["enabled"] = True
    if args.seed is not None:
        overrides.setdefault("project", {})["seed"] = int(args.seed)

    cfg = load_config(args.config, overrides=overrides or None)
    cmd = " ".join(sys.argv)
    report = run_stage3_training(
        cfg,
        project_root=ROOT,
        command_str=cmd,
        save_media=args.save_media,
        overwrite_cache=args.overwrite_cache,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
