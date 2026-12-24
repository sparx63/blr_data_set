"""Comprehensive media & label integrity auditing -> audit_report.json + DATA_AUDIT.md."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf
from PIL import Image

from src.config_loader import AppConfig


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _image_ahash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
    mean = float(small.mean())
    bits = (small > mean).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return val


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def inspect_audio(path: Path, silence_rms_max: float) -> dict[str, Any]:
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if data.size == 0 or sr <= 0:
            return {"readable": False, "error": "empty audio stream"}
        mono = data.mean(axis=1)
        rms = float(np.sqrt(np.mean(mono**2)))
        peak = float(np.max(np.abs(mono)))
        dur = float(len(mono) / sr)
        return {
            "readable": True,
            "sample_rate_hz": int(sr),
            "channels": int(data.shape[1]),
            "duration_s": round(dur, 4),
            "rms": round(rms, 6),
            "peak": round(peak, 6),
            "is_silent": bool(rms <= silence_rms_max),
        }
    except Exception as exc:  # noqa: BLE001
        return {"readable": False, "error": str(exc)}


def inspect_image(path: Path, black_max: float, white_min: float) -> dict[str, Any]:
    try:
        with Image.open(path) as pil_im:
            pil_im.verify()
        im = cv2.imread(str(path))
        if im is None or im.size == 0:
            return {"readable": False, "error": "cv2.imread returned None"}
        h, w = im.shape[:2]
        ch = 1 if im.ndim == 2 else int(im.shape[2])
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if ch > 1 else im
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_val = float(gray.mean())
        std_val = float(gray.std())
        return {
            "readable": True,
            "width": int(w),
            "height": int(h),
            "channels": ch,
            "blur_var": round(blur_var, 2),
            "mean_brightness": round(mean_val, 2),
            "contrast_std": round(std_val, 2),
            "ahash": _image_ahash(gray),
            "is_all_black": bool(mean_val <= black_max),
            "is_all_white": bool(mean_val >= white_min),
            "is_low_contrast": bool(std_val < 5.0),
        }
    except Exception as exc:  # noqa: BLE001
        return {"readable": False, "error": str(exc)}


def inspect_video(path: Path) -> dict[str, Any]:
    cap = None
    try:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return {"readable": False, "error": "VideoCapture failed to open"}
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, _ = cap.read()
        if not ok or frames <= 0:
            return {"readable": False, "error": "No readable video frames"}
        dur = float(frames / fps) if fps > 0 else 0.0
        return {
            "readable": True,
            "frames": frames,
            "fps": round(fps, 2),
            "duration_s": round(dur, 3),
            "width": w,
            "height": h,
        }
    except Exception as exc:  # noqa: BLE001
        return {"readable": False, "error": str(exc)}
    finally:
        if cap is not None:
            cap.release()


def _summarize_numeric(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "median": None, "max": None, "mean": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(arr.min()), 4),
        "median": round(float(np.median(arr)), 4),
        "max": round(float(arr.max()), 4),
        "mean": round(float(arr.mean()), 4),
    }


def audit_discovered(discovery: dict[str, Any], cfg: AppConfig) -> dict[str, Any]:
    """Audit all candidate media records, returning enriched rows, JSON report, and Markdown."""
    rows = discovery["candidate_rows"]
    rows_without_file = discovery["rows_without_file"]
    is_proxy = bool(discovery["profile"].get("is_proxy_data", False))

    file_cache: dict[str, dict[str, Any]] = {}
    enriched_rows: list[dict[str, Any]] = []

    hash_to_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    hash_to_labels: dict[str, set[str]] = defaultdict(set)
    ahash_items: list[tuple[str, str, int]] = []  # (rel_path, content_hash, ahash)

    for rec in rows:
        abs_p = Path(rec["abs_path"])
        mod = rec["modality"]
        key = f"{mod}::{abs_p}"
        if key not in file_cache:
            chash = sha256_file(abs_p) if abs_p.is_file() else ""
            if mod == "audio":
                stats = inspect_audio(abs_p, cfg.data.audio_silence_rms_max)
            elif mod == "image":
                stats = inspect_image(abs_p, cfg.data.image_all_black_mean_max, cfg.data.image_all_white_mean_min)
            else:
                stats = inspect_video(abs_p)
            file_cache[key] = {"content_hash": chash, "media_stats": stats}

        cached = file_cache[key]
        chash = cached["content_hash"]
        stats = cached["media_stats"]
        enriched = {**rec, "content_hash": chash, "media_stats": stats}
        enriched_rows.append(enriched)

        if chash:
            hash_to_rows[chash].append(enriched)
            lbl = (rec.get("species_raw") or "").strip().lower()
            if lbl and lbl not in {"none", "null", "nan", "na"}:
                hash_to_labels[chash].add(lbl)
        if mod == "image" and stats.get("readable") and "ahash" in stats:
            ahash_items.append((rec["rel_path"], chash, int(stats["ahash"])))

    exact_duplicates = [
        {
            "content_hash": h,
            "count": len(items),
            "files": sorted({it["rel_path"] for it in items}),
        }
        for h, items in hash_to_rows.items()
        if len(items) > 1
    ]

    # Near-duplicates on unique readable images (different content hash, small aHash distance)
    unique_img_by_hash: dict[str, tuple[str, int]] = {}
    for rel_p, chash, ah in ahash_items:
        unique_img_by_hash.setdefault(chash, (rel_p, ah))
    unique_list = list(unique_img_by_hash.items())
    near_duplicates: list[dict[str, Any]] = []
    max_ham = cfg.data.near_dup_ahash_hamming_max
    for i in range(len(unique_list)):
        _h1, (p1, a1) = unique_list[i]
        for j in range(i + 1, len(unique_list)):
            _h2, (p2, a2) = unique_list[j]
            dist = _hamming(a1, a2)
            if dist <= max_ham:
                near_duplicates.append({"file_a": p1, "file_b": p2, "hamming": dist})

    annotation_conflicts = [
        {
            "content_hash": h,
            "labels": sorted(labels),
            "files": sorted({it["rel_path"] for it in hash_to_rows[h]}),
        }
        for h, labels in hash_to_labels.items()
        if len(labels) > 1
    ]

    # Per-modality summaries
    by_mod: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in enriched_rows:
        by_mod[r["modality"]].append(r)

    modality_summary: dict[str, Any] = {}
    for mod in ("audio", "image", "video"):
        items = by_mod.get(mod, [])
        corrupt = [it["rel_path"] for it in items if not it["media_stats"].get("readable")]
        readable_items = [it for it in items if it["media_stats"].get("readable")]
        entry: dict[str, Any] = {
            "count": len(items),
            "readable": len(readable_items),
            "corrupt_count": len(corrupt),
            "corrupt_files": corrupt[:50],
        }
        if mod == "audio":
            entry["sample_rates"] = dict(Counter(it["media_stats"]["sample_rate_hz"] for it in readable_items))
            entry["channels"] = dict(Counter(it["media_stats"]["channels"] for it in readable_items))
            entry["duration_s"] = _summarize_numeric([it["media_stats"]["duration_s"] for it in readable_items])
            entry["rms"] = _summarize_numeric([it["media_stats"]["rms"] for it in readable_items])
            silent = [it["rel_path"] for it in readable_items if it["media_stats"].get("is_silent")]
            entry["silent_audio_count"] = len(silent)
            entry["silent_audio_files"] = silent[:50]
        elif mod == "image":
            resolutions = Counter(
                f"{it['media_stats']['width']}x{it['media_stats']['height']}" for it in readable_items
            )
            entry["top_resolutions"] = dict(resolutions.most_common(10))
            entry["blur_var"] = _summarize_numeric([it["media_stats"]["blur_var"] for it in readable_items])
            entry["mean_brightness"] = _summarize_numeric(
                [it["media_stats"]["mean_brightness"] for it in readable_items]
            )
            black = [it["rel_path"] for it in readable_items if it["media_stats"].get("is_all_black")]
            white = [it["rel_path"] for it in readable_items if it["media_stats"].get("is_all_white")]
            entry["all_black_count"] = len(black)
            entry["all_black_files"] = black[:50]
            entry["all_white_count"] = len(white)
            entry["all_white_files"] = white[:50]
        else:
            entry["duration_s"] = _summarize_numeric([it["media_stats"]["duration_s"] for it in readable_items])
        modality_summary[mod] = entry

    # Metadata missingness & labels
    meta_fields = ("species_raw", "site", "device", "timestamp", "habitat", "elevation")
    missing_rates: dict[str, float] = {}
    n_total = max(1, len(enriched_rows))
    for field in meta_fields:
        miss = sum(1 for r in enriched_rows if r.get(field) in (None, "", "nan"))
        missing_rates[field] = round(miss / n_total * 100.0, 2)

    label_counts = Counter(
        (r["species_raw"].strip().lower() if r.get("species_raw") else "__unlabelled__") for r in enriched_rows
    )
    long_tail = {k: v for k, v in label_counts.items() if k != "__unlabelled__" and v <= 5}
    files_no_label = [r["rel_path"] for r in enriched_rows if not r.get("species_raw")]

    report = {
        "is_proxy_data": is_proxy,
        "dataset_label": "PROXY_PUBLIC_PACK (ESC-50 + Caltech Camera Traps)" if is_proxy else "FIELD_OR_CUSTOM_DATASET",
        "total_candidate_rows": len(enriched_rows),
        "modality_summary": modality_summary,
        "exact_duplicates_count": len(exact_duplicates),
        "exact_duplicates": exact_duplicates[:50],
        "near_duplicates_count": len(near_duplicates),
        "near_duplicates": near_duplicates[:50],
        "annotation_conflicts_count": len(annotation_conflicts),
        "annotation_conflicts": annotation_conflicts,
        "files_with_no_label_count": len(files_no_label),
        "files_with_no_label_sample": files_no_label[:50],
        "rows_with_no_file_count": len(rows_without_file),
        "rows_with_no_file_sample": rows_without_file[:50],
        "missing_metadata_pct": missing_rates,
        "label_distribution": dict(label_counts.most_common()),
        "long_tail_labels": long_tail,
    }

    md = _render_audit_markdown(report, discovery["profile"])
    return {"enriched_rows": enriched_rows, "report": report, "markdown": md}


def _render_audit_markdown(report: dict[str, Any], profile: dict[str, Any]) -> str:
    banner = (
        "> **PROXY DATA NOTICE:** This audit was generated on the baseline public proxy pack "
        "(`ESC-50` + `Caltech Camera Traps` subset). Sensor pairs are label-joined and GPS sites are synthetic demo assignments.\n\n"
        if report["is_proxy_data"]
        else ""
    )
    lines = [
        "# Beyond the Canopy — Data Audit Report",
        "",
        banner.rstrip(),
        f"- **Dataset Label:** `{report['dataset_label']}`",
        f"- **Source Root:** `{profile['root']}`",
        f"- **Total Candidate Media Rows:** `{report['total_candidate_rows']}`",
        f"- **Exact Duplicate Content Hashes:** `{report['exact_duplicates_count']}`",
        f"- **Near-Duplicate Image Pairs (aHash):** `{report['near_duplicates_count']}`",
        f"- **Annotation Conflicts (same file hash, different labels):** `{report['annotation_conflicts_count']}`",
        f"- **Files Without Label:** `{report['files_with_no_label_count']}`",
        f"- **Table Rows Without Existing File:** `{report['rows_with_no_file_count']}`",
        "",
        "## Per-Modality Integrity & Statistics",
        "",
        "| Modality | Count | Readable | Corrupt | Key Stats / Suspicious Items |",
        "|---|---:|---:|---:|---|",
    ]
    for mod in ("audio", "image", "video"):
        m = report["modality_summary"][mod]
        if mod == "audio":
            extra = f"SR={m['sample_rates']}, dur_med={m['duration_s']['median']}s, silent={m['silent_audio_count']}"
        elif mod == "image":
            blur_med = m["blur_var"]["median"]
            extra = f"top_res={list(m['top_resolutions'].keys())[:2]}, blur_med={blur_med if blur_med is not None else 'n/a'}, black={m['all_black_count']}, white={m['all_white_count']}"
        else:
            dur_med = m["duration_s"]["median"]
            extra = f"dur_med={f'{dur_med}s' if dur_med is not None else 'n/a'}"
        lines.append(f"| `{mod}` | {m['count']} | {m['readable']} | {m['corrupt_count']} | {extra} |")

    lines.extend(["", "## Missing Metadata Rates (%)", ""])
    for k, v in report["missing_metadata_pct"].items():
        lines.append(f"- `{k}`: **{v}%**")

    lines.extend(["", "## Label Distribution", "", "| Label | Count |", "|---|---:|"])
    for lbl, cnt in report["label_distribution"].items():
        lines.append(f"| `{lbl}` | {cnt} |")

    if report["annotation_conflicts"]:
        lines.extend(["", "## Annotation Conflicts", ""])
        for c in report["annotation_conflicts"]:
            lines.append(f"- Hash `{c['content_hash'][:12]}...`: labels={c['labels']}, files={c['files']}")

    lines.append("")
    return "\n".join(lines)
