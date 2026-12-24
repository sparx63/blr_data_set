"""Recursive dataset discovery and schema/column-role inference for arbitrary folders."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.config_loader import AppConfig

_COL_NAME_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "obs_id": [re.compile(r"^(obs_?id|observation_?id|record_?id|sample_?id|id|uuid)$", re.IGNORECASE)],
    "audio_file": [re.compile(r"(audio|wav|sound|clip|recording).*(file|path|uri|name)?", re.IGNORECASE)],
    "image_file": [re.compile(r"(image|img|photo|frame|camera).*(file|path|uri|name)?", re.IGNORECASE)],
    "video_file": [re.compile(r"(video|mp4|movie).*(file|path|uri|name)?", re.IGNORECASE)],
    "file_path": [re.compile(r"^(file|filepath|file_path|path|filename|media_path|uri)$", re.IGNORECASE)],
    "species_label": [
        re.compile(r"^(species|label|class|category|taxon|scientific_name|common_name|target_name)$", re.IGNORECASE)
    ],
    "is_noise": [re.compile(r"^(is_?noise|noise|is_?empty|empty|blank)$", re.IGNORECASE)],
    "timestamp": [re.compile(r"(timestamp|datetime|date_time|captured_at|recorded_at|obs_time|^date$)", re.IGNORECASE)],
    "site": [re.compile(r"^(site|station|location|locality|forest|grid|transect|plot)$", re.IGNORECASE)],
    "device": [re.compile(r"^(device|sensor|recorder|camera_?id|aru|unit|deployment)$", re.IGNORECASE)],
    "habitat": [re.compile(r"^(habitat|biome|vegetation|land_?cover|ecosystem)$", re.IGNORECASE)],
    "elevation": [re.compile(r"^(elev|elevation|elevation_m|altitude|alt_m|dem)$", re.IGNORECASE)],
    "lat": [re.compile(r"^(lat|latitude|decimal_?latitude)$", re.IGNORECASE)],
    "lon": [re.compile(r"^(lon|lng|long|longitude|decimal_?longitude)$", re.IGNORECASE)],
    "link_id": [re.compile(r"^(link_?id|pair_?id|event_?id|co_?location_?id|group_?id)$", re.IGNORECASE)],
    "sequence_id": [re.compile(r"^(seq_?id|sequence_?id|burst_?id|event_?seq)$", re.IGNORECASE)],
    "source_dataset": [re.compile(r"^(source|source_dataset|dataset|origin)$", re.IGNORECASE)],
    "pair_note": [re.compile(r"^(pair_?note|note|notes|provenance)$", re.IGNORECASE)],
    "split": [re.compile(r"^(split|fold|partition)$", re.IGNORECASE)],
}

_ISO_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}")


def _read_table(path: Path) -> list[tuple[str, pd.DataFrame]]:
    """Read a table file into (sheet_label, DataFrame) pairs without raising."""
    ext = path.suffix.lower()
    if ext == ".csv":
        return [("default", pd.read_csv(path))]
    if ext == ".tsv":
        return [("default", pd.read_csv(path, sep="\t"))]
    if ext == ".parquet":
        return [("default", pd.read_parquet(path))]
    if ext == ".xlsx":
        xls = pd.ExcelFile(path, engine="openpyxl")
        return [(sheet, xls.parse(sheet)) for sheet in xls.sheet_names]
    if ext == ".jsonl":
        return [("default", pd.read_json(path, lines=True))]
    if ext == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [("default", pd.DataFrame(raw))]
        if isinstance(raw, dict):
            for key in ("records", "rows", "data", "annotations", "images", "observations"):
                if isinstance(raw.get(key), list):
                    return [(key, pd.DataFrame(raw[key]))]
            return [("default", pd.json_normalize(raw))]
    raise ValueError(f"Unsupported table extension: {ext}")


def _infer_column_role(
    col: str,
    series: pd.Series,
    audio_exts: set[str],
    image_exts: set[str],
    video_exts: set[str],
) -> tuple[str | None, str]:
    """Infer semantic role for a table column using name + value patterns."""
    # 1. Name-based match first, validated against obvious contradictions.
    for role, patterns in _COL_NAME_PATTERNS.items():
        if any(p.search(col) for p in patterns):
            return role, "column_name"

    # 2. Value-based inference on non-null samples.
    vals = series.dropna()
    if vals.empty:
        return None, "empty"
    sample = vals.head(50)

    if pd.api.types.is_bool_dtype(vals):
        return "is_noise", "bool_values"

    if pd.api.types.is_numeric_dtype(vals):
        med = float(vals.median())
        mn, mx = float(vals.min()), float(vals.max())
        if mn >= -90.0 and mx <= 90.0 and col.lower().startswith("y"):
            return "lat", "numeric_range"
        if (
            mn >= 0.0
            and mx <= 6000.0
            and ("alt" in col.lower() or "elev" in col.lower() or med > 180.0)
            and "id" not in col.lower()
            and "count" not in col.lower()
            and "num" not in col.lower()
        ):
            return "elevation", "numeric_range"
        return None, "numeric_unmapped"

    str_vals = sample.astype(str).str.strip()
    exts = {Path(v).suffix.lower() for v in str_vals if v and "." in v}
    if exts & audio_exts and not (exts & image_exts):
        return "audio_file", "value_extension"
    if exts & image_exts and not (exts & audio_exts):
        return "image_file", "value_extension"
    if exts & video_exts:
        return "video_file", "value_extension"
    if exts & (audio_exts | image_exts | video_exts):
        return "file_path", "value_extension"

    ts_hits = sum(1 for v in str_vals if _ISO_TS_RE.match(v))
    if ts_hits >= max(1, int(0.6 * len(str_vals))):
        return "timestamp", "value_timestamp"

    return None, "unmapped"


def _build_media_index(
    media_files: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    by_rel: dict[str, dict[str, Any]] = {}
    by_name: dict[str, list[dict[str, Any]]] = {}
    for item in media_files:
        rel = item["rel_path"].replace("\\", "/").lower()
        by_rel[rel] = item
        by_name.setdefault(Path(rel).name, []).append(item)
    return by_rel, by_name


def _resolve_media_ref(
    raw_ref: str,
    root_path: Path,
    by_rel: dict[str, dict[str, Any]],
    by_name: dict[str, list[dict[str, Any]]],
) -> dict[str, Any] | None:
    ref = str(raw_ref or "").strip().replace("\\", "/")
    if not ref or ref.lower() in {"nan", "none", "null"}:
        return None
    ref_low = ref.lstrip("./").lower()
    if ref_low in by_rel:
        return by_rel[ref_low]
    # Try matching suffix when table stores path relative to repo root rather than --root
    for rel_key, item in by_rel.items():
        if ref_low.endswith("/" + rel_key) or rel_key.endswith("/" + ref_low):
            return item
    # Unambiguous basename fallback
    matches = by_name.get(Path(ref_low).name, [])
    if len(matches) == 1:
        return matches[0]
    # Direct path check relative to root_path
    cand = (root_path / ref).resolve()
    if cand.is_file():
        return {"abs_path": str(cand), "rel_path": ref, "modality": None}
    return None


def discover_dataset(root: str | Path, cfg: AppConfig, project_root: Path | None = None) -> dict[str, Any]:
    """Scan a directory tree, infer table schemas, and collect all media & candidate rows."""
    root_path = Path(root).resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"Discovery root does not exist: {root_path}")

    proj_root = project_root.resolve() if project_root else root_path
    audio_exts = {e.lower() for e in cfg.input.supported_audio_ext}
    image_exts = {e.lower() for e in cfg.input.supported_image_ext}
    video_exts = {e.lower() for e in cfg.input.supported_video_ext}
    table_exts = {e.lower() for e in cfg.input.supported_table_ext}
    exclude_dirs = {d.lower() for d in cfg.data.exclude_dirs}

    audio_files: list[dict[str, Any]] = []
    image_files: list[dict[str, Any]] = []
    video_files: list[dict[str, Any]] = []
    table_files: list[Path] = []
    other_files: list[str] = []

    for path in sorted(root_path.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = [p.lower() for p in path.relative_to(root_path).parts[:-1]]
        if any(part in exclude_dirs or part.startswith(".") for part in rel_parts):
            continue
        ext = path.suffix.lower()
        rel_to_root = path.relative_to(root_path).as_posix()
        try:
            rel_to_proj = path.relative_to(proj_root).as_posix()
        except ValueError:
            rel_to_proj = str(path.resolve())

        info = {
            "abs_path": str(path.resolve()),
            "rel_path": rel_to_root,
            "project_path": rel_to_proj,
            "size_bytes": int(path.stat().st_size),
            "parent_folder": path.parent.name,
            "ext": ext,
        }
        if ext in audio_exts:
            audio_files.append({**info, "modality": "audio"})
        elif ext in image_exts:
            image_files.append({**info, "modality": "image"})
        elif ext in video_exts:
            video_files.append({**info, "modality": "video"})
        elif ext in table_exts:
            table_files.append(path)
        else:
            other_files.append(rel_to_root)

    all_media = audio_files + image_files + video_files
    by_rel, by_name = _build_media_index(all_media)

    table_profiles: list[dict[str, Any]] = []
    table_errors: list[dict[str, str]] = []
    candidate_rows: list[dict[str, Any]] = []
    referenced_abs: set[str] = set()
    rows_without_file: list[dict[str, Any]] = []

    for tpath in table_files:
        try:
            sheets = _read_table(tpath)
        except Exception as exc:  # noqa: BLE001
            table_errors.append({"file": str(tpath), "error": str(exc)})
            continue

        for sheet_name, df in sheets:
            mapped: dict[str, str] = {}
            inference_reasons: dict[str, str] = {}
            unmapped: list[str] = []
            for col in df.columns:
                role, reason = _infer_column_role(str(col), df[col], audio_exts, image_exts, video_exts)
                if role and role not in mapped:
                    mapped[role] = str(col)
                    inference_reasons[str(col)] = f"{role} ({reason})"
                elif role:
                    # Keep track if a second column maps to same role; don't overwrite primary.
                    inference_reasons[str(col)] = f"secondary_{role} ({reason})"
                    unmapped.append(str(col))
                else:
                    unmapped.append(str(col))

            table_profiles.append(
                {
                    "file": tpath.relative_to(root_path).as_posix(),
                    "sheet": sheet_name,
                    "rows": len(df),
                    "columns": [str(c) for c in df.columns],
                    "mapped_roles": mapped,
                    "inference_reasons": inference_reasons,
                    "unmapped_columns": unmapped,
                }
            )

            # Extract candidate rows only if table references media or observations.
            has_media_col = any(r in mapped for r in ("audio_file", "image_file", "video_file", "file_path"))
            if not has_media_col and "species_label" not in mapped:
                continue

            for idx, row in df.iterrows():

                def _val(role_name: str, _mapped: dict[str, str] = mapped, _row: Any = row) -> Any:
                    cname = _mapped.get(role_name)
                    if not cname or cname not in _row:
                        return None
                    v = _row[cname]
                    return None if pd.isna(v) else v

                obs_id_val = _val("obs_id")
                raw_link = _val("link_id")
                aud_ref = _val("audio_file")
                img_ref = _val("image_file")
                vid_ref = _val("video_file")
                gen_ref = _val("file_path")

                refs: list[tuple[str, str]] = []
                if aud_ref:
                    refs.append(("audio", str(aud_ref)))
                if img_ref:
                    refs.append(("image", str(img_ref)))
                if vid_ref:
                    refs.append(("video", str(vid_ref)))
                if gen_ref and not refs:
                    ext_g = Path(str(gen_ref)).suffix.lower()
                    mod_g = "audio" if ext_g in audio_exts else ("image" if ext_g in image_exts else "video")
                    refs.append((mod_g, str(gen_ref)))

                # Link only when explicit link_id exists or single obs_id spans multiple refs.
                explicit_link = str(raw_link).strip() if raw_link is not None and str(raw_link).strip() else None
                if not explicit_link and len(refs) > 1 and obs_id_val is not None:
                    explicit_link = str(obs_id_val).strip()

                base_meta = {
                    "obs_id_raw": str(obs_id_val).strip() if obs_id_val is not None else None,
                    "species_raw": str(_val("species_label")).strip() if _val("species_label") is not None else None,
                    "is_noise_raw": _val("is_noise"),
                    "timestamp": str(_val("timestamp")).strip() if _val("timestamp") is not None else None,
                    "site": str(_val("site")).strip() if _val("site") is not None else None,
                    "device": str(_val("device")).strip() if _val("device") is not None else None,
                    "habitat": str(_val("habitat")).strip() if _val("habitat") is not None else None,
                    "elevation": _val("elevation"),
                    "lat": _val("lat"),
                    "lon": _val("lon"),
                    "source_dataset": str(_val("source_dataset")).strip()
                    if _val("source_dataset") is not None
                    else tpath.stem,
                    "pair_note": str(_val("pair_note")).strip() if _val("pair_note") is not None else None,
                    "sequence_id": str(_val("sequence_id")).strip() if _val("sequence_id") is not None else None,
                    "split_hint": str(_val("split")).strip() if _val("split") is not None else None,
                    "link_id": explicit_link,
                    "source_table": f"{tpath.name}:{sheet_name}#row{idx}",
                }

                if not refs:
                    rows_without_file.append({**base_meta, "missing_file_ref": ""})
                    continue

                for mod, ref_str in refs:
                    resolved = _resolve_media_ref(ref_str, root_path, by_rel, by_name)
                    if resolved is None:
                        rows_without_file.append({**base_meta, "modality": mod, "missing_file_ref": ref_str})
                        continue
                    referenced_abs.add(resolved["abs_path"])
                    candidate_rows.append(
                        {
                            **base_meta,
                            "modality": resolved.get("modality") or mod,
                            "abs_path": resolved["abs_path"],
                            "file_path": resolved.get("project_path") or resolved["rel_path"],
                            "rel_path": resolved["rel_path"],
                            "has_table_row": True,
                        }
                    )

    # Carry forward unreferenced media files as unlabelled observations (or folder-hinted if configured).
    unlabelled_media: list[dict[str, Any]] = []
    for item in all_media:
        if item["abs_path"] in referenced_abs:
            continue
        folder_label = item["parent_folder"] if cfg.data.infer_label_from_parent_dir else None
        rec = {
            "obs_id_raw": None,
            "species_raw": folder_label,
            "is_noise_raw": None,
            "timestamp": None,
            "site": None,
            "device": None,
            "habitat": None,
            "elevation": None,
            "lat": None,
            "lon": None,
            "source_dataset": f"unpaired_media_{root_path.name}",
            "pair_note": None,
            "sequence_id": None,
            "split_hint": None,
            "link_id": None,
            "source_table": None,
            "modality": item["modality"],
            "abs_path": item["abs_path"],
            "file_path": item["project_path"],
            "rel_path": item["rel_path"],
            "has_table_row": False,
            "folder_hint": item["parent_folder"],
        }
        candidate_rows.append(rec)
        unlabelled_media.append(item["rel_path"])

    is_proxy = any(
        tag.lower() in str(r.get("source_dataset") or "").lower()
        or "working" in str(r.get("file_path") or "").lower()
        or "esc-50" in str(r.get("file_path") or "").lower()
        for r in candidate_rows
        for tag in cfg.data.proxy_source_tags
    )

    profile = {
        "root": str(root_path),
        "is_proxy_data": bool(is_proxy),
        "counts": {
            "audio_files": len(audio_files),
            "image_files": len(image_files),
            "video_files": len(video_files),
            "table_files": len(table_files),
            "other_files": len(other_files),
            "candidate_rows": len(candidate_rows),
            "unreferenced_media_files": len(unlabelled_media),
            "rows_without_existing_file": len(rows_without_file),
            "table_read_errors": len(table_errors),
        },
        "tables": table_profiles,
        "table_errors": table_errors,
        "other_files_sample": other_files[:50],
        "unreferenced_media_sample": unlabelled_media[:50],
        "rows_without_file": rows_without_file[:100],
    }
    return {
        "profile": profile,
        "media_files": all_media,
        "candidate_rows": candidate_rows,
        "rows_without_file": rows_without_file,
    }
