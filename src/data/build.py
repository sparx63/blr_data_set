#!/usr/bin/env python3
"""One-command Stage 2 data layer runner: discover -> audit -> clean -> manifest -> splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import AppConfig, load_config
from src.data.audit import audit_discovered
from src.data.clean import clean_records
from src.data.discover import discover_dataset
from src.data.manifest import build_manifest, save_manifest
from src.data.splits import assign_splits, save_splits


def run_data_build(
    data_root: str | Path,
    cfg: AppConfig,
    project_root: Path = ROOT,
) -> dict[str, Any]:
    """Execute full Stage 2 pipeline and write all profile, audit, manifest, and split artefacts."""
    discovery = discover_dataset(data_root, cfg, project_root=project_root)
    is_proxy = bool(discovery["profile"].get("is_proxy_data", False))

    profile_path = cfg.paths.resolve(cfg.paths.data_profile_json, project_root)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(json.dumps(discovery["profile"], indent=2), encoding="utf-8")

    audited = audit_discovered(discovery, cfg)
    audit_json_path = cfg.paths.resolve(cfg.paths.audit_report_json, project_root)
    audit_json_path.parent.mkdir(parents=True, exist_ok=True)
    audit_json_path.write_text(json.dumps(audited["report"], indent=2), encoding="utf-8")

    audit_md_path = cfg.paths.resolve(cfg.paths.data_audit_md, project_root)
    audit_md_path.parent.mkdir(parents=True, exist_ok=True)
    audit_md_path.write_text(audited["markdown"], encoding="utf-8")

    cleaned = clean_records(audited["enriched_rows"], cfg, root=project_root)
    cleaning_log_path = cfg.paths.resolve(cfg.paths.cleaning_log_json, project_root)
    cleaning_log_path.parent.mkdir(parents=True, exist_ok=True)
    cleaning_log_path.write_text(
        json.dumps({"summary": cleaned["summary"], "events": cleaned["cleaning_log"]}, indent=2),
        encoding="utf-8",
    )

    manifest_df = build_manifest(cleaned["cleaned_rows"], is_proxy=is_proxy, cfg=cfg)
    manifest_df, splits_dict = assign_splits(
        manifest_df,
        cfg,
        near_duplicates=audited["report"].get("near_duplicates", []),
    )

    manifest_paths = save_manifest(manifest_df, cfg, root=project_root, is_proxy=is_proxy)
    splits_path = save_splits(splits_dict, cfg, root=project_root)

    return {
        "is_proxy_data": is_proxy,
        "profile_path": str(profile_path),
        "audit_report_path": str(audit_json_path),
        "data_audit_md_path": str(audit_md_path),
        "cleaning_log_path": str(cleaning_log_path),
        "manifest_paths": manifest_paths,
        "splits_path": str(splits_path),
        "split_counts": {k: len(v) for k, v in splits_dict.items()},
        "manifest_rows": len(manifest_df),
        "cleaning_summary": cleaned["summary"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Beyond the Canopy Stage 2 Data Layer Builder")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--root", type=str, required=True, help="Root folder containing audio/images/video/tables")
    parser.add_argument("--project-root", type=str, default=str(ROOT), help="Project root for resolving outputs")
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary = run_data_build(args.root, cfg, project_root=Path(args.project_root))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
