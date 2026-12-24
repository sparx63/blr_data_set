"""Leak-proof CAL vs BLIND split & SHA-256 frozen-parameter artifact manager."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.ghost.clean import CleanedGhostDataset


class BlindLeakageError(ValueError):
    """Raised immediately if any hidden BLIND site ID enters a CAL training/fitting path."""


@dataclass(frozen=True)
class GhostSplitSpec:
    cal_sites: list[str]
    blind_sites: list[str]
    regions: dict[str, dict[str, int]]


def build_cal_blind_split(cleaned: CleanedGhostDataset) -> GhostSplitSpec:
    cal_set = set(cleaned.reference_occupancy["site_id"].astype(str).str.strip().str.upper())
    all_set = set(cleaned.sites["site_id"].astype(str).str.strip().str.upper())
    if not cal_set.issubset(all_set):
        missing = sorted(cal_set - all_set)
        raise BlindLeakageError(f"reference_occupancy contains unknown sites: {missing}")
    cal_sites = sorted(cal_set)
    blind_sites = sorted(all_set - cal_set)
    assert set(cal_sites).isdisjoint(set(blind_sites))

    regions: dict[str, dict[str, int]] = {}
    for _, r in cleaned.sites.iterrows():
        reg = str(r["region"])
        sid = str(r["site_id"])
        bucket = regions.setdefault(reg, {"cal": 0, "blind": 0, "total": 0})
        bucket["total"] += 1
        if sid in cal_set:
            bucket["cal"] += 1
        else:
            bucket["blind"] += 1
    return GhostSplitSpec(cal_sites=cal_sites, blind_sites=blind_sites, regions=regions)


def assert_cal_only(
    df_or_site_ids: pd.DataFrame | list[str] | set[str],
    cal_sites: set[str] | list[str],
    *,
    context: str,
) -> None:
    """Fail immediately with BlindLeakageError if any non-CAL (BLIND) site ID appears during fit."""
    allowed = {str(s).strip().upper() for s in cal_sites}
    if isinstance(df_or_site_ids, pd.DataFrame):
        if "site_id" not in df_or_site_ids.columns:
            raise ValueError(f"{context}: DataFrame missing required 'site_id' column for leakage guard")
        seen = {str(s).strip().upper() for s in df_or_site_ids["site_id"].tolist()}
    else:
        seen = {str(s).strip().upper() for s in df_or_site_ids}
    forbidden = sorted(seen - allowed)
    if forbidden:
        raise BlindLeakageError(
            f"Leakage guard triggered in '{context}': BLIND/non-CAL site_ids found: {forbidden[:5]}"
        )


def filter_cal_table(
    df: pd.DataFrame,
    cal_sites: set[str] | list[str],
    *,
    context: str,
) -> pd.DataFrame:
    allowed = {str(s).strip().upper() for s in cal_sites}
    out = df[df["site_id"].astype(str).str.strip().str.upper().isin(allowed)].copy()
    assert_cal_only(out, allowed, context=context)
    return out


def filter_blind_table(df: pd.DataFrame, blind_sites: set[str] | list[str]) -> pd.DataFrame:
    target = {str(s).strip().upper() for s in blind_sites}
    return df[df["site_id"].astype(str).str.strip().str.upper().isin(target)].copy()


def _canonical_sha256(payload_without_hash: dict[str, Any]) -> str:
    encoded = json.dumps(payload_without_hash, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def save_frozen_params(params: dict[str, Any], path: Path) -> str:
    """Persist fitted CAL parameters alongside a canonical SHA-256 checksum."""
    core = {k: v for k, v in params.items() if k != "sha256_hash"}
    digest = _canonical_sha256(core)
    envelope = dict(core)
    envelope["sha256_hash"] = digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
    return digest


def load_frozen_params(path: Path, verify_hash: bool = True) -> dict[str, Any]:
    """Load frozen parameters and assert their SHA-256 hash matches the payload."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if verify_hash:
        expected = str(data.get("sha256_hash") or "")
        actual = _canonical_sha256({k: v for k, v in data.items() if k != "sha256_hash"})
        if not expected or expected != actual:
            raise ValueError(f"Frozen params integrity check failed for {path}: expected={expected}, actual={actual}")
    return data
