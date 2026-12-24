#!/usr/bin/env python3
"""Prefetch model weights for Beyond the Canopy v2 and report disk sizes.

Works identically locally (laptop CPU) and on Colab/Kaggle.
Supports --dry-run to inspect configured targets without downloading.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import load_config


def _fmt_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def _dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def prefetch_birdnet(precision: str, dry_run: bool) -> tuple[str, int]:
    if dry_run:
        est = 345_363_389 if precision == "fp32" else 173_871_766
        return f"birdnet 3.0 onnx ({precision}) [dry-run]", est
    import birdnet

    model = birdnet.load("acoustic", "3.0", "onnx", precision=precision)
    model_path = getattr(model, "model_path", None)
    size = Path(model_path).stat().st_size if model_path and Path(model_path).exists() else 0
    return f"birdnet 3.0 onnx ({precision}) -> {model_path}", size


def prefetch_hf_repo(repo_id: str, dry_run: bool) -> tuple[str, int]:
    clean_id = repo_id.removeprefix("hf-hub:")
    if dry_run:
        return f"huggingface {clean_id} [dry-run]", 0
    import os

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from huggingface_hub import snapshot_download

    # Download safetensors weights + config/tokenizer only to avoid redundant .bin duplicates.
    # max_workers=1 avoids Windows symlink check race in ThreadPoolExecutor.
    allow = ["*.json", "*.txt", "*.safetensors", "*.model"]
    local_dir = Path(snapshot_download(repo_id=clean_id, allow_patterns=allow, max_workers=1))
    return f"huggingface {clean_id} -> {local_dir}", _dir_size(local_dir)


def prefetch_megadetector(variant: str, dry_run: bool) -> tuple[str, int]:
    if dry_run:
        return f"megadetector {variant} [dry-run]", 0
    from megadetector.detection.run_detector import try_download_known_detector

    model_file = Path(try_download_known_detector(variant))
    return f"megadetector {variant} -> {model_file}", model_file.stat().st_size if model_file.exists() else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Prefetch Beyond the Canopy v2 model weights.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument(
        "--only", type=str, default="", help="Comma-separated subset: birdnet,bioclip2,megadetector,clap,dinov2"
    )
    parser.add_argument(
        "--include-optional", action="store_true", help="Also fetch disabled secondary/fallback models."
    )
    parser.add_argument("--dry-run", action="store_true", help="Print configured targets without downloading.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    selected = {x.strip().lower() for x in args.only.split(",") if x.strip()} if args.only else None

    def wanted(name: str, enabled_by_default: bool = True) -> bool:
        if selected is not None:
            return name in selected
        return enabled_by_default or args.include_optional

    results: list[tuple[str, str, int]] = []
    if wanted("birdnet", cfg.audio.primary.enabled):
        desc, size = prefetch_birdnet(cfg.audio.primary.precision, args.dry_run)
        results.append(("audio.primary", desc, size))

    if wanted("clap", cfg.audio.secondary.enabled):
        desc, size = prefetch_hf_repo(cfg.audio.secondary.model_id, args.dry_run)
        results.append(("audio.secondary", desc, size))

    if wanted("megadetector", cfg.vision.detector.enabled):
        desc, size = prefetch_megadetector(cfg.vision.detector.model_variant, args.dry_run)
        results.append(("vision.detector", desc, size))

    if wanted("bioclip2", cfg.vision.encoder.backend == "bioclip_2"):
        desc, size = prefetch_hf_repo(cfg.vision.encoder.model_id, args.dry_run)
        results.append(("vision.encoder", desc, size))

    if wanted("dinov2", False):
        desc, size = prefetch_hf_repo(cfg.vision.encoder.fallback_model_id, args.dry_run)
        results.append(("vision.fallback", desc, size))

    total = sum(s for _, _, s in results)
    for role, desc, size in results:
        print(f"[{role}] {desc} | size={_fmt_mb(size)}")
    print(f"Total reported size: {_fmt_mb(total)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
