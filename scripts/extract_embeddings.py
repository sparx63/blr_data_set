#!/usr/bin/env python3
"""Bulk audio & visual embedding extractor — identical locally (CPU) or on Colab/Kaggle.

Writes content-hash keyed .npz files to cache/audio/ and cache/vision/ (gitignored).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio.embed import embed_audio_observation, unload_audio_models
from src.config_loader import AppConfig, ensure_dirs, load_config
from src.vision.detect import unload_megadetector
from src.vision.embed import embed_visual_observation, unload_vision_encoders


def _resolve_media_path(raw_path: str, project_root: Path) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (project_root / p)


def extract_manifest_embeddings(
    manifest_df: pd.DataFrame,
    cfg: AppConfig,
    project_root: Path | None = None,
    save_media: bool = False,
    overwrite: bool = False,
    unload_after: bool = True,
) -> dict[str, Any]:
    """Extract and cache embeddings + quality + gate metadata for every row in manifest_df."""
    root = project_root or ROOT
    ensure_dirs(cfg, root=root)

    audio_records: dict[str, dict[str, Any]] = {}
    vision_records: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []

    audio_latencies_ms: list[float] = []
    audio_windows_total = 0
    audio_cache_hits = 0

    vision_latencies_ms: list[float] = []
    vision_cache_hits = 0

    t_start = time.perf_counter()

    # Run audio pass first, then free memory before loading vision models.
    audio_rows = manifest_df[manifest_df["modality"].astype(str).str.lower() == "audio"]
    vision_rows = manifest_df[manifest_df["modality"].astype(str).str.lower().isin({"image", "video"})]

    for _, row in audio_rows.iterrows():
        obs_id = str(row["obs_id"])
        file_rel = str(row.get("file_path") or "")
        chash = str(row.get("content_hash") or "") or None
        if not file_rel:
            continue
        media_path = _resolve_media_path(file_rel, root)
        if not media_path.exists():
            failures.append({"obs_id": obs_id, "modality": "audio", "error": f"missing_file:{media_path}"})
            continue
        try:
            res = embed_audio_observation(
                media_path,
                cfg,
                content_hash=chash,
                obs_id=obs_id,
                save_spectrogram=save_media,
                root=root,
                force_recompute=overwrite,
            )
            audio_records[obs_id] = res
            audio_latencies_ms.append(float(res["latency_ms"]))
            audio_windows_total += int(res["windows"])
            if res.get("cache_hit"):
                audio_cache_hits += 1
        except (OSError, ValueError, RuntimeError) as exc:
            failures.append({"obs_id": obs_id, "modality": "audio", "error": repr(exc)})

    if unload_after:
        unload_audio_models()
        gc.collect()

    for _, row in vision_rows.iterrows():
        obs_id = str(row["obs_id"])
        modality = str(row["modality"]).lower()
        file_rel = str(row.get("file_path") or "")
        chash = str(row.get("content_hash") or "") or None
        if not file_rel:
            continue
        media_path = _resolve_media_path(file_rel, root)
        if not media_path.exists():
            failures.append({"obs_id": obs_id, "modality": modality, "error": f"missing_file:{media_path}"})
            continue
        try:
            trigger_hint = str(row.get("device") or "")
            res = embed_visual_observation(
                media_path,
                cfg,
                content_hash=chash,
                explicit_trigger=trigger_hint,
                modality=modality,
                obs_id=obs_id,
                save_crop=save_media,
                root=root,
                force_recompute=overwrite,
            )
            vision_records[obs_id] = res
            vision_latencies_ms.append(float(res["latency_ms"]))
            if res.get("cache_hit"):
                vision_cache_hits += 1
        except (OSError, ValueError, RuntimeError) as exc:
            failures.append({"obs_id": obs_id, "modality": modality, "error": repr(exc)})

    if unload_after:
        unload_megadetector()
        unload_vision_encoders()
        gc.collect()

    total_s = time.perf_counter() - t_start
    mean_audio_clip_ms = round(sum(audio_latencies_ms) / len(audio_latencies_ms), 2) if audio_latencies_ms else None
    mean_audio_window_ms = (
        round(sum(audio_latencies_ms) / max(1, audio_windows_total), 2) if audio_windows_total > 0 else None
    )
    mean_image_ms = round(sum(vision_latencies_ms) / len(vision_latencies_ms), 2) if vision_latencies_ms else None

    stats = {
        "total_wall_s": round(total_s, 2),
        "audio_count": len(audio_records),
        "audio_windows_total": audio_windows_total,
        "audio_cache_hits": audio_cache_hits,
        "mean_audio_clip_ms": mean_audio_clip_ms,
        "mean_audio_window_ms": mean_audio_window_ms,
        "vision_count": len(vision_records),
        "vision_cache_hits": vision_cache_hits,
        "mean_image_ms": mean_image_ms,
        "failures_count": len(failures),
        "failures": failures[:20],
    }
    return {"audio": audio_records, "vision": vision_records, "stats": stats}


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract and cache audio/vision embeddings (.npz).")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--manifest", type=str, default=None, help="Override path to manifest parquet/csv")
    parser.add_argument("--fallback-vision", action="store_true", help="Use fast vision fallback (dinov2_small).")
    parser.add_argument("--secondary-audio", action="store_true", help="Enable secondary audio embedder (CLAP/PANNs).")
    parser.add_argument("--save-media", action="store_true", help="Also render spectrogram PNGs and animal crop JPGs.")
    parser.add_argument("--overwrite", action="store_true", help="Ignore existing cache/*.npz files.")
    args = parser.parse_args()

    overrides: dict[str, Any] = {}
    if args.fallback_vision:
        overrides.setdefault("vision", {}).setdefault("encoder", {})["use_fast_fallback"] = True
    if args.secondary_audio:
        overrides.setdefault("audio", {}).setdefault("secondary", {})["enabled"] = True

    cfg = load_config(args.config, overrides=overrides or None)
    manifest_path = Path(args.manifest) if args.manifest else cfg.paths.resolve(cfg.paths.manifest_parquet, root=ROOT)
    df = pd.read_parquet(manifest_path) if manifest_path.suffix.lower() == ".parquet" else pd.read_csv(manifest_path)

    out = extract_manifest_embeddings(
        df,
        cfg,
        project_root=ROOT,
        save_media=args.save_media,
        overwrite=args.overwrite,
    )
    print(json.dumps(out["stats"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
