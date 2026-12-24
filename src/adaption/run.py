#!/usr/bin/env python3
"""CLI runner for Adaption AI integration steps: curate | adapt | audit | synthetic | all."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adaption.adapt_schema import run_adapt_schema
from src.adaption.audit_explanations import run_audit_explanations
from src.adaption.client import AdaptionClient
from src.adaption.curate import run_curate
from src.adaption.synthetic import run_synthetic
from src.config_loader import load_config


def run_steps(
    step: str,
    cfg_path: str | Path | None = None,
    dry_run: bool = False,
    root: Path = ROOT,
) -> dict[str, Any]:
    cfg = load_config(cfg_path)
    client = AdaptionClient(cfg, root=root, dry_run=dry_run)
    results: dict[str, Any] = {"step": step, "dry_run": client.dry_run}

    if step in {"curate", "all"}:
        results["curate"] = run_curate(client, cfg, root=root)
    if step in {"adapt", "all"}:
        results["adapt"] = run_adapt_schema(client, cfg, root=root)
    if step in {"audit", "all"}:
        results["audit"] = run_audit_explanations(client, cfg, root=root)
    if step in {"synthetic", "all"}:
        results["synthetic"] = run_synthetic(client, cfg, root=root)

    results["credits_spent"] = client.credits_spent
    results["usage_log"] = str(client.usage_log_path)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Beyond the Canopy — Adaption AI Integration CLI")
    parser.add_argument(
        "--step",
        required=True,
        choices=["curate", "adapt", "audit", "synthetic", "all"],
        help="Integration step to run",
    )
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--root", type=str, default=str(ROOT), help="Project root for outputs/logs")
    parser.add_argument("--dry-run", action="store_true", help="Log planned operations without calling live API")
    args = parser.parse_args()

    out = run_steps(args.step, cfg_path=args.config, dry_run=args.dry_run, root=Path(args.root).resolve())
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
