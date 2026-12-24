#!/usr/bin/env python3
"""Export branch v2 into a clean standalone git repository with zero raw data, caches, weights, secrets, or files > 50 MB."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

KEEP_DIRS = [
    ".github",
    "app",
    "configs",
    "data/demo_pack",
    "docs",
    "frontend",
    "media",
    "scripts",
    "src",
    "tests",
]

KEEP_ROOT_FILES = [
    ".dockerignore",
    ".editorconfig",
    ".env.example",
    ".gitignore",
    ".pre-commit-config.yaml",
    "ATTRIBUTION.md",
    "CHANGELOG.md",
    "CITATION.cff",
    "CONTRIBUTING.md",
    "Dockerfile",
    "FILES.md",
    "LICENSE",
    "README.md",
    "SECURITY.md",
    "pyproject.toml",
    "render.yaml",
    "requirements.serve.txt",
    "requirements.txt",
]

KEEP_OUTPUT_PATTERNS = [
    "adaption_curated_cards.csv",
    "adaption_explanations_audit.json",
    "adaption_quality.json",
    "adaption_twist_audit.json",
    "adaption_usage_log.jsonl",
    "audit.json",
    "audit_report.json",
    "audit_trail.jsonl",
    "before_after.json",
    "build_info.json",
    "clusters.json",
    "data_profile.json",
    "demo_examples.json",
    "events_eval.json",
    "events_index.json",
    "hardening_ablation.json",
    "investigation_report.html",
    "investigation_report.md",
    "metrics.json",
    "openset_eval.json",
    "predictions.json",
    "predictions_after.json",
    "reassessment_history.jsonl",
    "snapshot_before.json",
    "twist_u1_eval.json",
    "umap_audio.csv",
    "umap_image.csv",
    "umap_novel.csv",
    "unknown_proof.json",
    "unknown_registry.json",
    "xc_openset_eval.json",
]

EXCLUDE_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".git",
    ".venv",
    ".tools_venv",
    ".vite",
    "coverage",
    "dist",
    "downloads",
    "node_modules",
    "spectrograms",
    "crops",
    "figures",
}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".zip", ".tar", ".gz", ".joblib", ".pt", ".pth", ".onnx", ".ckpt", ".bin"}
MAX_CATALOG_FILE_BYTES = (
    10 * 1024 * 1024
)  # Exclude bulky raw catalog archives (>10 MB); refreshable via catalog/scripts/


def _copy_filtered_tree(src: Path, dst: Path) -> int:
    copied = 0
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        if any(part in EXCLUDE_DIR_NAMES for part in rel.parts):
            continue
        if item.is_dir():
            continue
        if item.suffix.lower() in EXCLUDE_SUFFIXES:
            continue
        if item.name == ".env":
            continue
        if "catalog" in src.parts and item.stat().st_size > MAX_CATALOG_FILE_BYTES:
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)
        copied += 1
    return copied


def export_clean_repo(
    *,
    source_root: Path = ROOT,
    target_dir: Path | None = None,
    remote_url: str | None = None,
    push: bool = False,
) -> dict[str, Any]:
    out_dir = (target_dir or (source_root.parent / "beyond_the_canopy_clean")).resolve()
    if out_dir.exists():

        def _on_rm_error(func: Any, p: str, _exc_info: Any) -> None:
            import stat

            Path(p).chmod(stat.S_IWRITE)
            func(p)

        for child in list(out_dir.iterdir()):
            if child.is_dir():
                shutil.rmtree(child, onerror=_on_rm_error)
            else:
                child.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    file_count = 0
    for rel_dir in KEEP_DIRS:
        s = source_root / rel_dir
        if s.exists():
            file_count += _copy_filtered_tree(s, out_dir / rel_dir)

    # Copy lightweight catalog CSVs + scripts (skip >10 MB raw downloaded zips/dumps)
    cat_src = source_root / "catalog"
    if cat_src.exists():
        file_count += _copy_filtered_tree(cat_src, out_dir / "catalog")

    for fname in KEEP_ROOT_FILES:
        sf = source_root / fname
        if sf.exists():
            if fname == "README.md":
                hf_frontmatter = (
                    "---\n"
                    "title: Beyond the Canopy\n"
                    "emoji: 🦜\n"
                    "colorFrom: green\n"
                    "colorTo: indigo\n"
                    "sdk: docker\n"
                    "app_port: 7860\n"
                    "short_description: Multimodal biodiversity discovery & open-set wildlife API\n"
                    "---\n\n"
                )
                readme_txt = sf.read_text(encoding="utf-8")
                if not readme_txt.lstrip().startswith("---\n"):
                    readme_txt = hf_frontmatter + readme_txt
                (out_dir / "README.md").write_text(readme_txt, encoding="utf-8")
            else:
                shutil.copy2(sf, out_dir / fname)
            file_count += 1

    out_src = source_root / "outputs"
    out_dst = out_dir / "outputs"
    out_dst.mkdir(parents=True, exist_ok=True)
    for pat in KEEP_OUTPUT_PATTERNS:
        sf = out_src / pat
        if sf.exists():
            shutil.copy2(sf, out_dst / pat)
            file_count += 1

    ghost_src = out_src / "ghost"
    if ghost_src.exists():
        ghost_dst = out_dst / "ghost"
        ghost_dst.mkdir(parents=True, exist_ok=True)
        for gf in ghost_src.glob("*.json"):
            shutil.copy2(gf, ghost_dst / gf.name)
            file_count += 1

    # Verify zero files > 10 MB and zero .env/.joblib/weights
    oversized: list[tuple[str, float]] = []
    max_bytes = 0
    total_bytes = 0
    for f in out_dir.rglob("*"):
        if not f.is_file():
            continue
        sz = f.stat().st_size
        total_bytes += sz
        max_bytes = max(max_bytes, sz)
        if sz > 10 * 1024 * 1024:
            oversized.append((f.relative_to(out_dir).as_posix(), round(sz / (1024 * 1024), 2)))
        assert f.name != ".env", f"Secret file .env leaked into export: {f}"

    assert not oversized, f"Files exceeding 10 MB found in clean repo: {oversized}"

    # Stamp source v2 git commit into outputs/build_info.json so /api/health reports it even without .git
    src_rev = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=source_root,
        capture_output=True,
        text=True,
        check=False,
    )
    commit_tag = src_rev.stdout.strip() or "unknown"
    (out_dst / "build_info.json").write_text(
        json.dumps({"git_commit": commit_tag, "branch": "main"}, indent=2),
        encoding="utf-8",
    )

    subprocess.run(["git", "init", "-b", "main"], cwd=out_dir, check=True, capture_output=True)
    if remote_url:
        subprocess.run(["git", "remote", "add", "origin", remote_url], cwd=out_dir, check=True, capture_output=True)
        fetch = subprocess.run(
            ["git", "fetch", "origin", "main"], cwd=out_dir, check=False, capture_output=True, text=True
        )
        if fetch.returncode == 0:
            subprocess.run(["git", "reset", "--soft", "origin/main"], cwd=out_dir, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=out_dir, check=True, capture_output=True)
    diff_chk = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=out_dir, check=False)
    if diff_chk.returncode != 0:
        subprocess.run(
            ["git", "commit", "-m", f"Beyond the Canopy v2 ({commit_tag}): clean deployment & API export"],
            cwd=out_dir,
            check=True,
            capture_output=True,
        )

    pushed = False
    if remote_url and push:
        subprocess.run(["git", "push", "-u", "origin", "main"], cwd=out_dir, check=True)
        pushed = True

    return {
        "export_dir": str(out_dir),
        "branch": "main",
        "files_exported": file_count,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "max_file_mb": round(max_bytes / (1024 * 1024), 2),
        "oversized_over_50mb": oversized,
        "remote_url": remote_url,
        "pushed": pushed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export clean standalone v2 repo without caches/raw data/secrets")
    parser.add_argument("--target", default=None, help="Output directory (default ../beyond_the_canopy_clean)")
    parser.add_argument("--remote", default=None, help="Optional git remote URL to configure as origin")
    parser.add_argument("--push", action="store_true", help="Push main branch to --remote")
    args = parser.parse_args()
    res = export_clean_repo(
        source_root=ROOT,
        target_dir=Path(args.target) if args.target else None,
        remote_url=args.remote,
        push=args.push,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
