"""Config-driven cleaning, label normalization, deduplication, and reproducible audit logging."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from src.config_loader import DEFAULT_ROOT, AppConfig


def load_taxonomy_aliases(cfg: AppConfig, root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    alias_path = cfg.paths.resolve(cfg.paths.taxonomy_aliases_yaml, root)
    if not alias_path.exists():
        return {"synonyms": {}, "noise_labels": set(), "unlabelled_tokens": {"", "none", "null", "nan"}}
    raw = yaml.safe_load(alias_path.read_text(encoding="utf-8")) or {}
    synonyms = {str(k).strip().lower(): str(v).strip().lower() for k, v in (raw.get("synonyms") or {}).items()}
    synonyms.update({str(k).strip().lower(): str(v).strip().lower() for k, v in cfg.taxonomy.canonical_aliases.items()})
    noise_labels = {str(x).strip().lower() for x in (raw.get("noise_labels") or [])}
    unlabelled = {str(x).strip().lower() for x in (raw.get("unlabelled_tokens") or ["", "none", "null", "nan"])}
    return {"synonyms": synonyms, "noise_labels": noise_labels, "unlabelled_tokens": unlabelled}


def _norm_label(raw: Any, aliases: dict[str, Any]) -> tuple[str | None, bool, bool]:
    """Return (normalized_label, is_labelled, is_noise_from_label)."""
    if raw is None:
        return None, False, False
    s = re.sub(r"\s+", "_", str(raw).strip().lower())
    if s in aliases["unlabelled_tokens"]:
        return None, False, False
    s = aliases["synonyms"].get(s, s)
    if s in aliases["noise_labels"]:
        return "noise", True, True
    return s, True, False


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    return str(val).strip().lower() in {"1", "true", "yes", "y"}


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if s.lower() in {"", "nan", "none", "null", "na"}:
        return None
    return s


def _clean_float(val: Any) -> float | None:
    if val is None or str(val).strip().lower() in {"", "nan", "none", "null", "na"}:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def clean_records(
    enriched_rows: list[dict[str, Any]],
    cfg: AppConfig,
    root: Path = DEFAULT_ROOT,
) -> dict[str, Any]:
    """Apply config-driven cleaning rules and record every change in cleaning_log."""
    aliases = load_taxonomy_aliases(cfg, root=root)
    cleaning_log: list[dict[str, Any]] = []

    # Step 1: Normalize labels and metadata per row without silent imputation.
    normalized: list[dict[str, Any]] = []
    for row in enriched_rows:
        stats = row.get("media_stats") or {}
        readable = bool(stats.get("readable", False))
        raw_species = row.get("species_raw")
        norm_lbl, is_labelled, noise_from_lbl = _norm_label(raw_species, aliases)
        is_noise = _parse_bool(row.get("is_noise_raw")) or noise_from_lbl
        if is_noise and norm_lbl is None:
            norm_lbl = "noise"
            is_labelled = True

        if raw_species is not None and norm_lbl != str(raw_species).strip():
            cleaning_log.append(
                {
                    "step": "normalize_label",
                    "action": "map_label",
                    "file": row["rel_path"],
                    "content_hash": row["content_hash"],
                    "before": raw_species,
                    "after": norm_lbl,
                }
            )

        qflags: list[str] = []
        if not readable:
            qflags.append("corrupt")
            cleaning_log.append(
                {
                    "step": "integrity",
                    "action": "flag_corrupt",
                    "file": row["rel_path"],
                    "content_hash": row["content_hash"],
                    "before": "readable=true",
                    "after": stats.get("error", "unreadable"),
                }
            )
        if stats.get("is_silent"):
            qflags.append("silent_audio")
        if stats.get("is_all_black"):
            qflags.append("all_black")
        if stats.get("is_all_white"):
            qflags.append("all_white")
        if stats.get("is_low_contrast"):
            qflags.append("low_contrast")

        site = _clean_str(row.get("site"))
        device = _clean_str(row.get("device"))
        timestamp = _clean_str(row.get("timestamp"))
        habitat = _clean_str(row.get("habitat"))
        elevation = _clean_float(row.get("elevation"))
        lat = _clean_float(row.get("lat"))
        lon = _clean_float(row.get("lon"))

        for fname, fval in (
            ("site", site),
            ("device", device),
            ("timestamp", timestamp),
            ("habitat", habitat),
            ("elevation", elevation),
        ):
            if fval is None:
                qflags.append(f"missing_{fname}")

        normalized.append(
            {
                **row,
                "species_label": norm_lbl if readable else None,
                "is_labelled": bool(is_labelled and readable),
                "is_noise": bool(is_noise),
                "site": site,
                "device": device,
                "timestamp": timestamp,
                "habitat": habitat,
                "elevation": elevation,
                "lat": lat,
                "lon": lon,
                "quality_flags": qflags,
            }
        )

    # Step 2: Deduplicate & resolve annotation conflicts by content_hash.
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    no_hash_rows: list[dict[str, Any]] = []
    for r in normalized:
        if r["content_hash"]:
            by_hash[r["content_hash"]].append(r)
        else:
            no_hash_rows.append(r)

    cleaned_rows: list[dict[str, Any]] = []
    for chash in sorted(by_hash.keys()):
        group = by_hash[chash]
        if len(group) == 1:
            cleaned_rows.append(group[0])
            continue

        distinct_labels = {r["species_label"] for r in group if r["is_labelled"] and r["species_label"]}
        # Deterministic winner selection: labelled first, then table row first, then rel_path.
        group_sorted = sorted(
            group,
            key=lambda x: (
                0 if x["is_labelled"] else 1,
                0 if x.get("has_table_row") else 1,
                x["rel_path"],
            ),
        )
        winner = dict(group_sorted[0])
        winner["quality_flags"] = list(winner["quality_flags"])

        if len(distinct_labels) > 1:
            # Conflict across identical file bytes: withhold label so training isn't poisoned.
            winner["species_label"] = None
            winner["is_labelled"] = False
            if "annotation_conflict" not in winner["quality_flags"]:
                winner["quality_flags"].append("annotation_conflict")
            cleaning_log.append(
                {
                    "step": "conflict_resolution",
                    "action": "withhold_conflicting_label",
                    "file": winner["rel_path"],
                    "content_hash": chash,
                    "before": sorted(distinct_labels),
                    "after": None,
                }
            )

        for dup in group_sorted[1:]:
            cleaning_log.append(
                {
                    "step": "dedupe",
                    "action": "drop_exact_duplicate",
                    "file": dup["rel_path"],
                    "content_hash": chash,
                    "before": dup.get("obs_id_raw") or dup["rel_path"],
                    "after": f"kept:{winner['rel_path']}",
                }
            )
        cleaned_rows.append(winner)

    cleaned_rows.extend(no_hash_rows)
    cleaned_rows.sort(key=lambda r: (r["modality"], r["rel_path"], r["content_hash"]))
    cleaning_log.sort(key=lambda e: (e["step"], e["content_hash"], str(e["file"])))

    return {
        "cleaned_rows": cleaned_rows,
        "cleaning_log": cleaning_log,
        "summary": {
            "input_rows": len(enriched_rows),
            "output_rows": len(cleaned_rows),
            "duplicates_dropped": sum(1 for e in cleaning_log if e["action"] == "drop_exact_duplicate"),
            "labels_normalized": sum(1 for e in cleaning_log if e["action"] == "map_label"),
            "conflicts_withheld": sum(1 for e in cleaning_log if e["action"] == "withhold_conflicting_label"),
            "corrupt_flagged": sum(1 for e in cleaning_log if e["action"] == "flag_corrupt"),
        },
    }
