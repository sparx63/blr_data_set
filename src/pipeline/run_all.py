#!/usr/bin/env python3
"""One-command full rebuild:
python -m src.pipeline.run_all --config configs/default.yaml --root <folder>

Chains:
1. Stage 2 Data Build (discover -> audit -> clean -> manifest -> splits)
2. Stage 3 Embedding Extraction + Calibrated Heads (re-using content-hash cache/*.npz)
3. Stage 4 Open-Set Scoring + Support-Masked Fusion + Ecological Prior
4. Stage 5 Per-Modality Discovery Clustering + Priority Breakdown + Explanations
5. Stage 6 Curated Dashboard Media Bundle (<= 40 MB)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_media_bundle import build_media_bundle
from src.audio.events import enrich_predictions_with_events
from src.config_loader import load_config
from src.data.build import run_data_build
from src.discovery.run import run_stage5
from src.models.train import run_stage3_training
from src.openset.run import run_stage4
from src.review.store import append_audit_trail


def run_all(
    *,
    config_path: str | Path = "configs/default.yaml",
    data_root: str | Path | None = None,
    project_root: Path | None = None,
    skip_data_build: bool = False,
    skip_media_bundle: bool = False,
    save_media: bool = False,
) -> dict[str, Any]:
    """Run every pipeline stage in order from raw data (or existing manifest) through API outputs."""
    root = project_root or ROOT
    cfg_p = Path(config_path)
    cfg_abs = cfg_p if cfg_p.is_absolute() else (root / cfg_p)
    cfg = load_config(cfg_abs)
    cmd = f"python -m src.pipeline.run_all --config {config_path}"
    summary: dict[str, Any] = {"config": str(config_path), "stages": {}}

    if not skip_data_build:
        scan_root = Path(data_root) if data_root is not None else cfg.paths.resolve("data/raw/working", root=root)
        if not scan_root.is_absolute():
            scan_root = root / scan_root
        summary["stages"]["data_build"] = run_data_build(data_root=scan_root, cfg=cfg, project_root=root)

    summary["stages"]["models_train"] = run_stage3_training(
        cfg=cfg,
        project_root=root,
        command_str=cmd,
        save_media=save_media,
    )
    summary["stages"]["openset_fusion"] = run_stage4(
        cfg=cfg,
        project_root=root,
        command_str=cmd,
    )
    summary["stages"]["discovery_priority_explain"] = run_stage5(
        cfg=cfg,
        project_root=root,
        command_str=cmd,
    )
    if cfg.audio.events.enabled:
        summary["stages"]["acoustic_events"] = enrich_predictions_with_events(
            cfg=cfg,
            root=root,
        )
    summary["stages"]["audit_trail"] = append_audit_trail(cfg=cfg, root=root)

    if not skip_media_bundle:
        summary["stages"]["media_bundle"] = build_media_bundle(
            config_path=cfg_abs,
            project_root=root,
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="One-command rebuild for Beyond the Canopy v2")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--root", default=None, help="Root folder containing audio/images/video/tables")
    parser.add_argument("--skip-data-build", action="store_true", help="Reuse existing clean manifest/splits")
    parser.add_argument("--skip-media-bundle", action="store_true", help="Skip refreshing curated media/")
    args = parser.parse_args()
    out = run_all(
        config_path=args.config,
        data_root=args.root,
        project_root=ROOT,
        skip_data_build=args.skip_data_build,
        skip_media_bundle=args.skip_media_bundle,
    )
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
