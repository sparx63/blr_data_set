"""Canonical observations manifest builder (Parquet + CSV)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.config_loader import DEFAULT_ROOT, AppConfig

_ESC_STEM_RE = re.compile(r"^\d+-(\d+)-[A-Z]-\d+$")

MANIFEST_COLUMNS = [
    "obs_id",
    "modality",
    "file_path",
    "content_hash",
    "species_label",
    "is_labelled",
    "is_noise",
    "site",
    "device",
    "timestamp",
    "habitat",
    "elevation",
    "lat",
    "lon",
    "source_dataset",
    "is_proxy",
    "quality_flags",
    "link_id",
    "group_id",
    "split",
]


def _derive_group_id(row: dict[str, Any]) -> str:
    """Compute leakage-resistant group key from explicit link, sequence, clip stem, or hash."""
    if row.get("link_id"):
        return f"link::{row['link_id']}"
    if row.get("sequence_id"):
        return f"seq::{row['sequence_id']}"
    stem = Path(row["rel_path"]).stem
    m = _ESC_STEM_RE.match(stem)
    if m:
        return f"esc_src::{m.group(1)}"
    if row.get("site") and row.get("device") and row.get("timestamp"):
        # Group same-camera/recorder captures within the same minute to keep burst frames together.
        ts_min = str(row["timestamp"])[:16]
        return f"burst::{row['site']}::{row['device']}::{ts_min}"
    if row.get("content_hash"):
        return f"hash::{row['content_hash']}"
    return f"path::{row['rel_path']}"


def build_manifest(
    cleaned_rows: list[dict[str, Any]],
    is_proxy: bool,
    cfg: AppConfig,
) -> pd.DataFrame:
    """Convert cleaned rows into the canonical Stage 2 observations manifest DataFrame."""
    seen_ids: set[str] = set()
    records: list[dict[str, Any]] = []

    for row in cleaned_rows:
        base_id = row.get("obs_id_raw")
        if not base_id:
            prefix = {"audio": "AUD", "image": "IMG", "video": "VID"}.get(row["modality"], "OBS")
            stem = Path(row["rel_path"]).stem
            base_id = f"{prefix}_{stem}"
        obs_id = base_id
        if obs_id in seen_ids:
            suffix = (row.get("content_hash") or "dup")[:6]
            obs_id = f"{base_id}_{suffix}"
            counter = 1
            while obs_id in seen_ids:
                obs_id = f"{base_id}_{suffix}_{counter}"
                counter += 1
        seen_ids.add(obs_id)

        src = row.get("source_dataset") or "unknown"
        if is_proxy and "proxy" not in src.lower():
            src = f"PROXY::{src}"

        flags_str = ";".join(sorted(set(row.get("quality_flags") or [])))
        records.append(
            {
                "obs_id": obs_id,
                "modality": row["modality"],
                "file_path": row["file_path"],
                "content_hash": row["content_hash"],
                "species_label": row["species_label"],
                "is_labelled": bool(row["is_labelled"]),
                "is_noise": bool(row["is_noise"]),
                "site": row["site"],
                "device": row["device"],
                "timestamp": row["timestamp"],
                "habitat": row["habitat"],
                "elevation": row["elevation"],
                "lat": row["lat"],
                "lon": row["lon"],
                "source_dataset": src,
                "is_proxy": bool(is_proxy),
                "quality_flags": flags_str,
                "link_id": row.get("link_id"),
                "group_id": _derive_group_id(row),
                "split": row.get("split_hint") or "unassigned",
            }
        )

    df = pd.DataFrame(records, columns=MANIFEST_COLUMNS)
    return df


def save_manifest(
    df: pd.DataFrame, cfg: AppConfig, root: Path = DEFAULT_ROOT, is_proxy: bool = False
) -> dict[str, str]:
    parquet_path = cfg.paths.resolve(cfg.paths.manifest_parquet, root)
    csv_path = cfg.paths.resolve(cfg.paths.manifest_csv, root)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)
    out = {"parquet": str(parquet_path), "csv": str(csv_path)}

    if is_proxy:
        proxy_pq = parquet_path.with_name(parquet_path.stem + "_proxy.parquet")
        proxy_csv = csv_path.with_name(csv_path.stem + "_proxy.csv")
        df.to_parquet(proxy_pq, index=False)
        df.to_csv(proxy_csv, index=False)
        out["proxy_parquet"] = str(proxy_pq)
        out["proxy_csv"] = str(proxy_csv)
    return out
