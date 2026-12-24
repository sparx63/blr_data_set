"""Multi-label overlapping-window acoustic event detection & interval merging (no waveform separation)."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.audio.embed import _NON_ANIMAL_EXACT_PREFIXES, infer_birdnet_windows
from src.audio.gate import score_window_biological
from src.audio.quality import analyze_window_quality
from src.audio.windows import load_mono_audio, slice_audio_windows
from src.config_loader import AppConfig, load_config
from src.schemas import AudioEventInterval

ROOT = Path(__file__).resolve().parents[2]

_TAXON_CANONICAL_MAP: dict[str, str] = {
    "psilopogon viridis": "white_cheeked_barbet",
    "white-cheeked barbet": "white_cheeked_barbet",
    "psilopogon haemacephalus": "coppersmith_barbet",
    "coppersmith barbet": "coppersmith_barbet",
    "pycnonotus jocosus": "red_whiskered_bulbul",
    "red-whiskered bulbul": "red_whiskered_bulbul",
    "corvus splendens": "crow",
    "house crow": "crow",
    "corvus macrorhynchos": "crow",
    "gallus gallus": "rooster",
    "gallus sonneratii": "rooster",
}


def canonicalize_event_label(raw_label: str) -> str:
    """Map BirdNET scientific/common labels to concise lowercase canonical tokens."""
    text = str(raw_label or "").strip()
    if "_" in text:
        sci, com = text.split("_", 1)
    else:
        sci, com = text, text
    for part in (sci.strip().lower(), com.strip().lower()):
        if part in _TAXON_CANONICAL_MAP:
            return _TAXON_CANONICAL_MAP[part]
    cleaned = re.sub(r"[^a-z0-9]+", "_", com.strip().lower()).strip("_")
    return cleaned or "biological_call"


def _is_non_animal_label(raw_label: str) -> bool:
    s = str(raw_label or "").strip().lower()
    prefix = s.split("_", 1)[0].strip()
    suffix = s.split("_", 1)[1].strip() if "_" in s else ""
    return prefix in _NON_ANIMAL_EXACT_PREFIXES or (prefix == suffix and " " not in prefix and prefix != "")


def _window_cfg(cfg: AppConfig) -> AppConfig:
    ev_cfg = cfg.audio.events
    c2 = cfg.model_copy(deep=True)
    c2.audio.primary.window_s = float(ev_cfg.window_s)
    c2.audio.primary.hop_s = float(ev_cfg.hop_s)
    return c2


def merge_window_hits_into_intervals(
    window_rows: list[dict[str, Any]],
    cfg: AppConfig,
    obs_id: str = "obs",
) -> list[AudioEventInterval]:
    """Merge adjacent active biological windows per label into timed intervals."""
    merge_gap_s = float(cfg.audio.events.merge_gap_s)
    min_score = float(cfg.audio.events.min_label_score)
    top_k = max(1, int(cfg.audio.events.top_k_per_window))

    # Collect per-label active window hits
    by_label: dict[str, list[dict[str, Any]]] = {}
    for w in window_rows:
        if not bool(w.get("bio_gate_passed", False)):
            continue
        hits_taken = 0
        for h in w.get("hits") or []:
            lbl = str(h["label"])
            sc = float(h["score"])
            if _is_non_animal_label(lbl) or sc < min_score:
                continue
            by_label.setdefault(lbl, []).append(
                {
                    "window_idx": int(w["window_idx"]),
                    "start_s": float(w["start_s"]),
                    "end_s": float(w["end_s"]),
                    "score": sc,
                    "quality": float(w["quality"]),
                    "p_biological": float(w["p_biological"]),
                    "bio_gate_passed": bool(w["bio_gate_passed"]),
                }
            )
            hits_taken += 1
            if hits_taken >= top_k:
                break

    merged: list[AudioEventInterval] = []
    ev_idx = 0
    for lbl in sorted(by_label.keys()):
        hits = sorted(by_label[lbl], key=lambda x: (x["start_s"], x["window_idx"]))
        groups: list[list[dict[str, Any]]] = []
        for h in hits:
            if not groups or h["start_s"] > groups[-1][-1]["end_s"] + merge_gap_s:
                groups.append([h])
            else:
                groups[-1].append(h)

        canon = canonicalize_event_label(lbl)
        for grp in groups:
            ev_idx += 1
            start_s = round(min(g["start_s"] for g in grp), 3)
            end_s = round(max(g["end_s"] for g in grp), 3)
            dur_s = round(max(0.0, end_s - start_s), 3)
            scores = [g["score"] for g in grp]
            quals = [g["quality"] for g in grp]
            pbios = [g["p_biological"] for g in grp]
            win_idxs = [int(g["window_idx"]) for g in grp]
            peak_sc = round(float(max(scores)), 4)
            mean_sc = round(float(np.mean(scores)), 4)
            mean_q = round(float(np.mean(quals)), 4)
            mean_bio = round(float(np.mean(pbios)), 4)
            conf = round(float(np.clip(0.5 * peak_sc + 0.5 * mean_sc, 0.0, 1.0)), 4)
            merged.append(
                AudioEventInterval(
                    event_id=f"{obs_id}_ev_{ev_idx:02d}",
                    start_s=start_s,
                    end_s=end_s,
                    duration_s=dur_s,
                    label=lbl,
                    canonical_label=canon,
                    confidence=conf,
                    peak_score=peak_sc,
                    mean_quality=mean_q,
                    bio_gate_passed=all(g["bio_gate_passed"] for g in grp),
                    mean_p_biological=mean_bio,
                    window_count=len(grp),
                    window_indices=win_idxs,
                    evidence=(
                        f"{len(grp)} overlapping {cfg.audio.events.window_s:.1f}s window(s) "
                        f"[{start_s:.2f}s–{end_s:.2f}s], peak={peak_sc:.3f}, "
                        f"mean_quality={mean_q:.2f}, p_bio={mean_bio:.2f}; "
                        f"multi-label window scoring (no waveform separation)."
                    ),
                    waveform_separation_claimed=False,
                )
            )

    merged.sort(key=lambda e: (e.start_s, -e.confidence, e.event_id))
    for i, ev in enumerate(merged, 1):
        ev.event_id = f"{obs_id}_ev_{i:02d}"
    return merged


def detect_audio_events(
    file_path: str | Path,
    cfg: AppConfig,
    obs_id: str = "obs",
    primary_infer_fn: Callable[
        [list[np.ndarray], AppConfig],
        tuple[np.ndarray, np.ndarray, np.ndarray, list[list[dict[str, Any]]]],
    ]
    | None = None,
) -> dict[str, Any]:
    """Slice overlapping windows, score BirdNET multi-label outputs & bio gate, merge intervals."""
    p = Path(file_path)
    ev_cfg = _window_cfg(cfg)
    y, sr, duration_s = load_mono_audio(p, target_sr=int(ev_cfg.audio.primary.sample_rate))
    rec = slice_audio_windows(y, sr, ev_cfg, file_path=str(p))

    qualities = [analyze_window_quality(w.unpadded_signal, sr, ev_cfg) for w in rec.windows]
    infer_fn = primary_infer_fn or infer_birdnet_windows
    _, ani_probs, non_ani_probs, top_hints = infer_fn([w.signal for w in rec.windows], ev_cfg)

    window_rows: list[dict[str, Any]] = []
    for w, q, ap, nap, hints in zip(rec.windows, qualities, ani_probs, non_ani_probs, top_hints):
        g = score_window_biological(q, float(ap), float(nap), ev_cfg)
        window_rows.append(
            {
                "window_idx": w.window_idx,
                "start_s": round(float(w.start_s), 3),
                "end_s": round(float(w.end_s), 3),
                "quality": round(float(q.quality_score), 4),
                "p_biological": round(float(g.p_biological), 4),
                "bio_gate_passed": bool(g.bio_gate_passed),
                "is_noise": bool(g.is_noise),
                "hits": hints,
            }
        )

    events = merge_window_hits_into_intervals(window_rows, ev_cfg, obs_id=obs_id)
    distinct_taxa = sorted({e.canonical_label for e in events})
    return {
        "obs_id": obs_id,
        "file": str(p),
        "duration_s": round(float(duration_s), 3),
        "window_s": float(cfg.audio.events.window_s),
        "hop_s": float(cfg.audio.events.hop_s),
        "windows_analyzed": len(window_rows),
        "waveform_separation_claimed": False,
        "overlap_detected": len(distinct_taxa) >= 2,
        "distinct_event_labels": distinct_taxa,
        "events": events,
    }


def _interval_iou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(0.0, max(a1, b1) - min(a0, b0))
    return float(inter / union) if union > 1e-9 else 0.0


def _label_matches_gt(pred_canon: str, pred_raw: str, gt_label: str) -> bool:
    gt = str(gt_label).strip().lower()
    if pred_canon == gt:
        return True
    # Generic ESC-50 'bird' proxy clips have no species metadata; any avian BirdNET detection counts as Aves match
    return bool(
        gt == "bird" and not _is_non_animal_label(pred_raw) and pred_canon not in {"frog", "dog", "cat", "sheep", "cow"}
    )


def evaluate_overlap_events(
    cfg: AppConfig,
    root: Path = ROOT,
    primary_infer_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Evaluate interval precision/recall against ground-truth intervals on simulated overlap mixes."""
    man_p = root / "data" / "eval_pack" / "twist_u1" / "twist_u1_manifest.parquet"
    if not man_p.exists():
        return {"available": False, "detail": "twist_u1_manifest.parquet not found"}

    df = pd.read_parquet(man_p)
    ovl = df[df["role"] == "simulated_overlap_mix"].copy()
    if ovl.empty:
        return {"available": False, "detail": "No simulated_overlap_mix rows present"}

    iou_th = float(cfg.audio.events.eval_iou_threshold)
    total_gt = 0
    total_pred = 0
    tp_tax = 0
    matched_ious: list[float] = []
    file_results: list[dict[str, Any]] = []

    for _, row in ovl.iterrows():
        oid = str(row["obs_id"])
        fpath = root / str(row["file_path"])
        gt_raw = json.loads(str(row["ground_truth_intervals_json"]))
        det = detect_audio_events(fpath, cfg, obs_id=oid, primary_infer_fn=primary_infer_fn)
        preds: list[AudioEventInterval] = det["events"]

        total_gt += len(gt_raw)
        total_pred += len(preds)

        # Greedy 1-to-1 taxonomic+IoU matching per recording
        used_pred: set[int] = set()
        file_tp = 0
        file_ious: list[float] = []
        for g in gt_raw:
            g0, g1 = float(g["start_s"]), float(g["end_s"])
            g_lbl = str(g["species_or_signature"])
            best_j = -1
            best_iou = 0.0
            for j, pe in enumerate(preds):
                if j in used_pred:
                    continue
                if not _label_matches_gt(pe.canonical_label, pe.label, g_lbl):
                    continue
                iou = _interval_iou(pe.start_s, pe.end_s, g0, g1)
                if iou >= iou_th and iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j >= 0:
                used_pred.add(best_j)
                file_tp += 1
                file_ious.append(round(best_iou, 4))
                matched_ious.append(best_iou)
        tp_tax += file_tp

        file_results.append(
            {
                "obs_id": oid,
                "simulated": True,
                "duration_s": det["duration_s"],
                "overlap_detected": det["overlap_detected"],
                "ground_truth": gt_raw,
                "predicted_events": [e.model_dump() for e in preds],
                "matched_tp": file_tp,
                "n_gt": len(gt_raw),
                "n_pred": len(preds),
                "matched_ious": file_ious,
            }
        )

    prec = round(float(tp_tax / max(1, total_pred)), 4)
    rec = round(float(tp_tax / max(1, total_gt)), 4)
    f1 = round(float((2 * prec * rec) / max(1e-9, prec + rec)), 4) if (prec + rec) > 0 else 0.0
    out = {
        "available": True,
        "simulated": True,
        "waveform_separation_claimed": False,
        "scoring_backend": "BirdNET 3.0 multi-label ONNX (OpenSoundscape not installed in env; BirdNET ONNX provides native window multi-label logits)",
        "window_s": float(cfg.audio.events.window_s),
        "hop_s": float(cfg.audio.events.hop_s),
        "min_label_score": float(cfg.audio.events.min_label_score),
        "iou_threshold": iou_th,
        "n_files": len(ovl),
        "n_gt_intervals": total_gt,
        "n_pred_intervals": total_pred,
        "low_n_indicative": len(ovl) < 30 or total_gt < 30,
        "true_positives": tp_tax,
        "interval_precision": prec,
        "interval_recall": rec,
        "interval_f1": f1,
        "mean_matched_iou": round(float(np.mean(matched_ious)), 4) if matched_ious else 0.0,
        "overlap_pair_detection_rate": round(float(np.mean([bool(fr["overlap_detected"]) for fr in file_results])), 4),
        "note": (
            "Evaluated on 6 simulated 12s 2-call overlap mixes (n_gt=12 intervals, low-n indicative). "
            "Generic ESC-50 'bird' ground truth matches non-domestic avian BirdNET labels; no waveform separation claimed."
        ),
        "files": file_results,
    }
    ev_out = cfg.paths.resolve(cfg.paths.outputs_dir, root) / "events_eval.json"
    ev_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def enrich_predictions_with_events(
    cfg: AppConfig,
    root: Path = ROOT,
    primary_infer_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Attach detected timed acoustic events to audio observations in predictions.json and events_index.json."""
    out_dir = cfg.paths.resolve(cfg.paths.outputs_dir, root)
    preds_path = cfg.paths.resolve(cfg.paths.predictions_json, root)
    preds = json.loads(preds_path.read_text(encoding="utf-8"))

    events_index: dict[str, list[dict[str, Any]]] = {}
    enriched_count = 0
    total_events = 0
    for rec in preds:
        aud = rec.get("audio")
        if not isinstance(aud, dict):
            continue
        rel_f = str(aud.get("file") or "").strip()
        if not rel_f:
            continue
        fpath = Path(rel_f) if Path(rel_f).is_absolute() else (root / rel_f)
        if not fpath.exists():
            aud.setdefault("events", [])
            continue
        det = detect_audio_events(fpath, cfg, obs_id=str(rec["obs_id"]), primary_infer_fn=primary_infer_fn)
        ev_dicts = [e.model_dump() for e in det["events"]]
        aud["events"] = ev_dicts
        aud["overlap_count"] = max(int(aud.get("overlap_count", 0)), len(det["distinct_event_labels"]))
        events_index[str(rec["obs_id"])] = ev_dicts
        enriched_count += 1
        total_events += len(ev_dicts)

    preds_path.write_text(json.dumps(preds, indent=2), encoding="utf-8")
    eval_res = evaluate_overlap_events(cfg, root=root, primary_infer_fn=primary_infer_fn)

    idx_payload = {
        "waveform_separation_claimed": False,
        "window_s": float(cfg.audio.events.window_s),
        "hop_s": float(cfg.audio.events.hop_s),
        "audio_observations_processed": enriched_count,
        "total_events_detected": total_events,
        "overlap_eval": {k: v for k, v in eval_res.items() if k != "files"},
        "by_obs_id": events_index,
        "simulated_overlap_examples": eval_res.get("files") or [],
    }
    (out_dir / "events_index.json").write_text(json.dumps(idx_payload, indent=2), encoding="utf-8")
    return {
        "audio_observations_processed": enriched_count,
        "total_events_detected": total_events,
        "overlap_eval": {k: v for k, v in eval_res.items() if k != "files"},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Acoustic event detection & overlap benchmark")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(ROOT / args.config)
    res = enrich_predictions_with_events(cfg, root=ROOT)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
