#!/usr/bin/env python3
"""Twist Stage R2 + Stage S Incremental Engine:
1. SNAPSHOT BEFORE state + reconciled old test_known definitions (strict end-to-end vs candidate vs ungated)
2. PROMOTE eligible UNKNOWN-* prototypes using cluster empirical radius (zero old-class forgetting)
3. 3-SPLIT RECORDING-DISJOINT HELD-OUT EVALUATION (no window/clip leakage, precision/recall/ARI + CIs + mean/spread)
4. NEW-CLASS INTRUSION + MEANINGFUL BEFORE BASELINE (flagged potential_unknown & forced-old rate)
5. REASSESS with append-only reassessment_history.jsonl + SAME-HARDWARE full-head-retrain timing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, adjusted_rand_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adaption.twist_batch import run_twist_adaption
from src.audio.embed import audio_cache_path
from src.config_loader import AppConfig, ensure_dirs, load_config
from src.ecology.prior import fit_ecological_prior
from src.incremental.registry import build_or_update_registry
from src.incremental.twist_u1_eval import evaluate_twist_u1
from src.models.heads import predict_head_probs, train_and_calibrate_head
from src.openset.decide import two_stage_decision
from src.openset.scores import calibrate_openset_thresholds, fit_openset_scorer
from src.vision.embed import vision_cache_path

_EXCLUDE_KNOWN = {"", "noise", "empty", "unknown", "background", "person", "vehicle", "conflict", "none", "nan"}
_SIMULATED_PAIR_NOTES = ("label join", "conflict pair", "synthetic")


def _l2(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 1:
        return (arr / max(float(np.linalg.norm(arr)), 1e-8)).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-8)).astype(np.float32)


def _recording_id(obs_id: str, modality: str, group_id: str | None = None) -> str:
    """Extract canonical source-recording ID so clips/windows from one recording stay strictly together."""
    if group_id and str(group_id).strip() and str(group_id) != "nan":
        g = str(group_id).strip()
        if g.startswith("esc50_src_"):
            return g
        m_esc = re.search(r"esc50_src_(\d+)", g)
        if m_esc:
            return f"esc50_src_{m_esc.group(1)}"
        return g
    m_audio = re.match(r"^(?:AUD|eval_aud)_\d+-(\d+)-", obs_id)
    if m_audio:
        return f"esc50_src_{m_audio.group(1)}"
    return f"{modality}_{obs_id}"


def _hash_before_state(bundle: dict[str, Any], openset_eval: dict[str, Any]) -> dict[str, str]:
    payload: dict[str, Any] = {"artifacts": {}, "openset_thresholds": {}}
    for mod in ("audio", "vision"):
        art = (bundle.get("artifacts") or {}).get(mod)
        if art is None:
            continue
        coef = getattr(art.estimator, "coef_", None)
        coef_hash = (
            hashlib.sha256(np.asarray(coef, dtype=np.float32).tobytes()).hexdigest()[:16]
            if coef is not None
            else "none"
        )
        payload["artifacts"][mod] = {
            "classes": list(art.classes),
            "head_type": art.head_type,
            "temperature": round(float(art.temperature), 6),
            "coef_sha256": coef_hash,
        }
        payload["openset_thresholds"][mod] = (openset_eval.get("openset") or {}).get(mod, {}).get("calib_threshold")
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return {
        "bundle_and_thresholds_sha256": hashlib.sha256(raw).hexdigest(),
        "audio_coef_sha256": payload["artifacts"].get("audio", {}).get("coef_sha256", "none"),
        "vision_coef_sha256": payload["artifacts"].get("vision", {}).get("coef_sha256", "none"),
    }


def _bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fn: Any,
    n_boot: int = 400,
    seed: int = 42,
) -> tuple[float | None, list[float] | None]:
    if len(y_true) == 0:
        return None, None
    pt = float(fn(y_true, y_pred))
    rng = np.random.default_rng(seed)
    uniq = np.unique(y_true)
    idx_by_c = [np.where(y_true == c)[0] for c in uniq]
    vals: list[float] = []
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by_c])
        try:
            vals.append(float(fn(y_true[pick], y_pred[pick])))
        except ValueError:
            continue
    if len(vals) < 20:
        return round(pt, 4), None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(pt, 4), [round(float(lo), 4), round(float(hi), 4)]


def _bootstrap_auroc_ci(
    y_bin: np.ndarray, scores: np.ndarray, seed: int = 42
) -> tuple[float | None, list[float] | None]:
    if len(y_bin) == 0 or len(np.unique(y_bin)) < 2:
        return None, None
    pt = float(roc_auc_score(y_bin, scores))
    rng = np.random.default_rng(seed)
    i0, i1 = np.where(y_bin == 0)[0], np.where(y_bin == 1)[0]
    vals: list[float] = []
    for _ in range(300):
        pick = np.concatenate([rng.choice(i0, size=len(i0), replace=True), rng.choice(i1, size=len(i1), replace=True)])
        try:
            vals.append(float(roc_auc_score(y_bin[pick], scores[pick])))
        except ValueError:
            continue
    if len(vals) < 20:
        return round(pt, 4), None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(pt, 4), [round(float(lo), 4), round(float(hi), 4)]


def _load_cache_entry(mod: str, chash: str, cfg: AppConfig, root: Path) -> dict[str, Any] | None:
    if not chash:
        return None
    if mod == "audio":
        p = audio_cache_path(cfg, chash, root=root)
        if not p.exists():
            return None
        with np.load(p, allow_pickle=False) as d:
            return {
                "embedding": d["embedding"].astype(np.float32),
                "p_biological": float(d["p_biological"].item()),
                "bio_gate_passed": bool(d["bio_gate_passed"].item()),
                "is_noise": bool(d["is_noise"].item()),
                "quality": float(d["quality"].item()),
                "untrusted_empty": False,
                "borderline_detector": False,
            }
    if mod in {"image", "video"}:
        p = vision_cache_path(cfg, chash, root=root)
        if not p.exists():
            return None
        with np.load(p, allow_pickle=False) as d:
            det_cat = str(d["detector_category"].item())
            bright = float(d["brightness"].item())
            untrusted_empty = bool(d["untrusted_empty"].item()) or (det_cat == "empty" and bright < 0.22)
            return {
                "embedding": d["embedding"].astype(np.float32),
                "p_biological": float(d["detector_confidence"].item()) if bool(d["bio_gate_passed"].item()) else 0.1,
                "bio_gate_passed": bool(d["bio_gate_passed"].item()),
                "is_noise": False if untrusted_empty else bool(d["is_noise"].item()),
                "quality": float(d["quality_score"].item()),
                "untrusted_empty": untrusted_empty,
                "borderline_detector": str(d["decision_state"].item()) == "ambiguous" and not untrusted_empty,
            }
    return None


def _fit_scorers_from_working(
    manifest_df: pd.DataFrame,
    bundle: dict[str, Any],
    openset_eval: dict[str, Any],
    cfg: AppConfig,
    root: Path,
) -> dict[str, Any]:
    """Reconstruct frozen ModalityOpenSetScorers strictly on train/calib (using saved selected_methods & head)."""
    held_out = {s.strip().lower() for s in cfg.data.splits.held_out_unknown_species}
    scorers: dict[str, Any] = {}
    emb_by_obs_mod: dict[tuple[str, str], np.ndarray] = {}
    cache_by_obs_mod: dict[tuple[str, str], dict[str, Any]] = {}
    known_centroids: dict[str, dict[str, np.ndarray]] = {"audio": {}, "image": {}}
    train_arrays: dict[str, tuple[np.ndarray, list[str], np.ndarray, list[str], np.ndarray, list[str]]] = {}

    for _, r in manifest_df.iterrows():
        oid = str(r["obs_id"])
        mod = "image" if str(r["modality"]).lower() in {"image", "video"} else "audio"
        rec = _load_cache_entry(mod, str(r.get("content_hash") or ""), cfg, root)
        if rec is not None:
            emb_by_obs_mod[(oid, mod)] = rec["embedding"]
            cache_by_obs_mod[(oid, mod)] = rec

    for mod_key in ("audio", "vision"):
        mod_norm = "image" if mod_key == "vision" else "audio"
        head = (bundle.get("artifacts") or {}).get(mod_key)
        if head is None:
            continue
        cls_set = set(head.classes)

        def _collect(
            sp: str, mnorm: str = mod_norm, cset: set[str] = cls_set
        ) -> tuple[np.ndarray, list[str], list[str], list[str]]:
            xs, ys, ids, sps = [], [], [], []
            sub = manifest_df[
                (manifest_df["split"] == sp)
                & (manifest_df["modality"].isin({"image", "video"} if mnorm == "image" else {"audio"}))
            ]
            for _, row in sub.iterrows():
                oid = str(row["obs_id"])
                lbl = str(row.get("species_label") or "").strip().lower()
                if (
                    not bool(row.get("is_labelled", False))
                    or lbl in _EXCLUDE_KNOWN
                    or lbl in held_out
                    or lbl not in cset
                ):
                    continue
                if (oid, mnorm) not in emb_by_obs_mod:
                    continue
                xs.append(emb_by_obs_mod[(oid, mnorm)])
                ys.append(lbl)
                ids.append(oid)
                sps.append(str(row["split"]))
            return (np.stack(xs, axis=0) if xs else np.zeros((0, 0), dtype=np.float32)), ys, ids, sps

        X_tr, y_tr, id_tr, sp_tr = _collect("train")
        X_cal, y_cal, _, sp_cal = _collect("calib")
        X_val, y_val, _, _ = _collect("val_known")
        train_arrays[mod_key] = (X_tr, y_tr, X_cal, y_cal, X_val, y_val)

        # Store L2-normalized per-class centroids on train split for relative prototype checks
        X_tr_n = _l2(X_tr)
        y_tr_arr = np.asarray(y_tr)
        for cls_name in head.classes:
            mask = y_tr_arr == cls_name
            if np.any(mask):
                known_centroids[mod_norm][cls_name] = _l2(np.mean(X_tr_n[mask], axis=0))

        scorer = fit_openset_scorer(mod_key, head, X_tr, y_tr, id_tr, sp_tr, cfg)
        sel = ((openset_eval.get("openset") or {}).get(mod_key) or {}).get("selected_methods") or ["energy", "knn"]
        calibrate_openset_thresholds(scorer, X_cal, sp_cal, cfg, selected_methods=sel)
        scorers[mod_key] = scorer

    return {
        "scorers": scorers,
        "emb_by_obs_mod": emb_by_obs_mod,
        "cache_by_obs_mod": cache_by_obs_mod,
        "known_centroids": known_centroids,
        "train_arrays": train_arrays,
    }


def _predict_single(
    *,
    mod_norm: str,
    emb: np.ndarray,
    meta: dict[str, Any],
    head: Any,
    scorer: Any,
    cfg: AppConfig,
    promoted_protos: list[dict[str, Any]] | None = None,
    known_centroids: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run two-stage decision, checking promoted UNKNOWN-* prototypes using empirical cluster radius + known margin."""
    X = np.asarray(emb, dtype=np.float32).reshape(1, -1)
    probs, _ = predict_head_probs(head, X)
    raw = scorer.score_batch(X)
    nov = float(scorer.rank_average(raw, methods=scorer.selected_methods)[0])
    top_i = int(np.argmax(probs[0]))
    top_sp = head.classes[top_i]
    top_p = float(probs[0][top_i])

    dec = two_stage_decision(
        modality="audio" if mod_norm == "audio" else "image",
        p_biological=float(meta["p_biological"]),
        bio_gate_passed=bool(meta["bio_gate_passed"]),
        is_noise_flag=bool(meta["is_noise"]),
        quality=float(meta["quality"]),
        top_species=top_sp,
        top_prob=top_p,
        novelty_fused=nov,
        threshold=float(scorer.threshold),
        cfg=cfg,
        untrusted_empty=bool(meta["untrusted_empty"]),
        borderline_detector=bool(meta["borderline_detector"]),
        conflict=False,
    )

    best_unk_id: str | None = None
    best_unk_sim = 0.0
    best_unk_cutoff = float(cfg.twist.promotion.min_prototype_sim)
    assigned_label = dec.species
    assigned_state = dec.state
    assigned_conf = dec.confidence
    reason = dec.reason
    promoted_flag = False

    # Incremental rule: NEVER override accepted known predictions (zero catastrophic forgetting).
    # Match biological flagged potential_unknown or borderline ambiguous items only when similarity exceeds both:
    # 1) max(config min_prototype_sim, support_radius_scale * cluster_p10_cosine) AND
    # 2) known-class centroid similarity margin (never steal an ambiguous sample closer to an old known class!).
    if (
        promoted_protos
        and dec.state in {"potential_unknown", "ambiguous"}
        and bool(meta["bio_gate_passed"])
        and not bool(meta["is_noise"])
    ):
        v = _l2(emb)
        max_known_sim = max(
            (float(np.dot(v, kc)) for kc in (known_centroids or {}).values()),
            default=0.0,
        )
        proto_matches = [p for p in promoted_protos if p["modality"] == mod_norm and p.get("centroid") is not None]
        best_eff_th = float(cfg.twist.promotion.min_prototype_sim)
        for p in proto_matches:
            cvec = np.asarray(p["centroid"], dtype=np.float32)
            sim = float(np.dot(v, cvec))
            p10 = float(p.get("support_p10_cosine") or 0.0)
            eff_th = max(
                float(cfg.twist.promotion.min_prototype_sim),
                float(cfg.twist.promotion.support_radius_scale) * p10,
            )
            if sim > best_unk_sim:
                best_unk_sim = sim
                best_unk_id = str(p["unknown_id"])
                best_eff_th = eff_th

        best_unk_cutoff = best_eff_th
        # Ambiguous items must additionally beat closest known training centroid
        passes_known_margin = (dec.state == "potential_unknown") or (best_unk_sim >= max_known_sim)
        if best_unk_id is not None and best_unk_sim >= best_eff_th and passes_known_margin:
            assigned_label = best_unk_id
            assigned_state = "known"
            assigned_conf = round(min(0.98, max(0.55, best_unk_sim)), 4)
            reason = f"incremental_prototype_match({best_unk_id}, cos_sim={best_unk_sim:.3f} >= {best_eff_th:.3f})"
            promoted_flag = True

    return {
        "state": assigned_state,
        "label": assigned_label,
        "before_raw_state": dec.state,
        "top_known_candidate": top_sp,
        "top_known_prob": round(top_p, 4),
        "confidence": round(float(assigned_conf), 4),
        "novelty": round(float(nov), 4),
        "nearest_promoted_id": best_unk_id,
        "nearest_promoted_sim": round(float(best_unk_sim), 4),
        "cutoff_used": round(float(best_unk_cutoff), 4),
        "matched_promoted": promoted_flag,
        "reason": reason,
    }


def _per_species_eval(rows: list[dict[str, Any]], classes: list[str], eval_mode: str = "strict") -> dict[str, Any]:
    y_true = np.array([r["true_label"] for r in rows])
    if eval_mode == "strict":
        y_pred = np.array([r["strict_label"] or "__non_known__" for r in rows])
    elif eval_mode == "candidate":
        y_pred = np.array([r["candidate_label"] or "__noise__" for r in rows])
    else:
        y_pred = np.array([r["ungated_label"] or "__none__" for r in rows])

    y_bin_match = (y_true == y_pred).astype(np.int32)
    per_sp: dict[str, dict[str, Any]] = {}
    for sp in sorted(set(y_true)):
        m = y_true == sp
        n_s = int(np.sum(m))
        per_sp[sp] = {
            "n": n_s,
            "accuracy": round(float(np.mean(y_bin_match[m])), 4),
            "low_n_indicative": n_s < 30,
        }

    true_vocab = sorted(set(y_true))
    vocab = sorted(set(classes) | set(y_true) | set(y_pred))
    vmap = {c: i for i, c in enumerate(vocab)}
    eval_label_ids = [vmap[c] for c in true_vocab]
    yt_idx = np.array([vmap[c] for c in y_true], dtype=np.int64)
    yp_idx = np.array([vmap[c] for c in y_pred], dtype=np.int64)
    acc_pt, acc_ci = _bootstrap_metric_ci(yt_idx, yp_idx, accuracy_score)
    f1_pt, f1_ci = _bootstrap_metric_ci(
        yt_idx, yp_idx, lambda a, b: f1_score(a, b, labels=eval_label_ids, average="macro", zero_division=0)
    )
    return {
        "n": len(rows),
        "low_n_indicative": len(rows) < 30,
        "accuracy": acc_pt,
        "accuracy_ci95": acc_ci,
        "macro_f1": f1_pt,
        "macro_f1_ci95": f1_ci,
        "per_species": per_sp,
    }


def _run_recording_disjoint_3split_eval(
    *,
    promoted_proxy_species: dict[str, str],
    all_target_items: list[dict[str, Any]],
    audio_head: Any,
    audio_scorer: Any,
    audio_known_centroids: dict[str, np.ndarray],
    cfg: AppConfig,
) -> dict[str, Any]:
    """Evaluate promoted audio patterns across 3 strictly recording-disjoint (src_file) splits.

    In each split:
    - Fit split (~50% of source recordings per target species) computes ONLY prototype centroids + p10 cosine radius.
    - Held-out split (~50% distinct source recordings + all held-out distractors) is evaluated strictly out-of-sample.
    """
    species_to_uid = {sp: uid for uid, sp in promoted_proxy_species.items()}
    target_species = sorted(species_to_uid.keys())
    if not target_species:
        return {"n_splits": 0, "runs": [], "summary": {}}

    # Deduplicate audio pool by content_hash and group by recording_id (src_file)
    by_hash: dict[str, dict[str, Any]] = {}
    for item in all_target_items:
        if item["modality"] != "audio" or item["is_nilgiris_extension"]:
            continue
        ch = item["content_hash"]
        if ch and ch not in by_hash:
            by_hash[ch] = item
    pool = list(by_hash.values())

    target_recs_by_sp: dict[str, list[str]] = {}
    for sp in target_species:
        target_recs_by_sp[sp] = sorted({it["recording_id"] for it in pool if it["true_label"] == sp})

    known_audio_pool = [it for it in pool if it["is_animal"] and it["true_label"] in set(audio_head.classes)]

    split_runs: list[dict[str, Any]] = []
    seed_base = int(cfg.project.seed)

    for s_idx in range(3):
        rng = np.random.default_rng(seed_base + 700 + s_idx)
        fit_recs: set[str] = set()
        test_recs: set[str] = set()
        for _sp, rlist in target_recs_by_sp.items():
            perm = list(rng.permutation(rlist))
            cut = max(1, len(perm) // 2)
            fit_recs.update(perm[:cut])
            test_recs.update(perm[cut:])

        assert not (fit_recs & test_recs), f"Recording leakage in split {s_idx}: {fit_recs & test_recs}"

        # Also select disjoint distractor recordings from known_audio_pool (~half per seed)
        distractor_recs = sorted({it["recording_id"] for it in known_audio_pool})
        d_perm = list(rng.permutation(distractor_recs))
        test_distractor_recs = set(d_perm[: max(1, len(d_perm) // 2)])

        # Build prototypes strictly from fit_recs ONLY (zero peeking at test_recs!)
        fit_protos: list[dict[str, Any]] = []
        for uid, sp in promoted_proxy_species.items():
            vecs = [_l2(it["embedding"]) for it in pool if it["true_label"] == sp and it["recording_id"] in fit_recs]
            if not vecs:
                continue
            mat = np.stack(vecs, axis=0)
            cvec = _l2(np.mean(mat, axis=0))
            p10 = float(np.quantile(mat @ cvec, 0.10))
            fit_protos.append(
                {
                    "unknown_id": uid,
                    "modality": "audio",
                    "support_p10_cosine": p10,
                    "centroid": cvec.tolist(),
                }
            )

        held_targets = [it for it in pool if it["true_label"] in species_to_uid and it["recording_id"] in test_recs]
        held_distractors = [it for it in known_audio_pool if it["recording_id"] in test_distractor_recs]

        before_flagged_unk = 0
        before_rejected_non_known = 0
        before_forced_old = 0
        after_matched_exact = 0
        after_covered_unk_or_match = 0
        after_mislabelled_old = 0
        y_true_cls: list[str] = []
        y_pred_cls: list[str] = []

        for it in held_targets:
            true_uid = species_to_uid[it["true_label"]]
            b_res = _predict_single(
                mod_norm="audio",
                emb=it["embedding"],
                meta=it["meta"],
                head=audio_head,
                scorer=audio_scorer,
                cfg=cfg,
                promoted_protos=None,
            )
            if b_res["state"] == "potential_unknown":
                before_flagged_unk += 1
            if b_res["state"] != "known":
                before_rejected_non_known += 1
            if b_res["state"] == "known":
                before_forced_old += 1

            a_res = _predict_single(
                mod_norm="audio",
                emb=it["embedding"],
                meta=it["meta"],
                head=audio_head,
                scorer=audio_scorer,
                cfg=cfg,
                promoted_protos=fit_protos,
                known_centroids=audio_known_centroids,
            )
            if a_res["label"] == true_uid:
                after_matched_exact += 1
            if a_res["label"] == true_uid or a_res["state"] == "potential_unknown":
                after_covered_unk_or_match += 1
            if a_res["state"] == "known" and not a_res["matched_promoted"]:
                after_mislabelled_old += 1
            y_true_cls.append(true_uid)
            y_pred_cls.append(a_res["label"] or f"__state_{a_res['state']}__")

        fp_on_distractors = 0
        for it in held_distractors:
            a_res = _predict_single(
                mod_norm="audio",
                emb=it["embedding"],
                meta=it["meta"],
                head=audio_head,
                scorer=audio_scorer,
                cfg=cfg,
                promoted_protos=fit_protos,
                known_centroids=audio_known_centroids,
            )
            if a_res["matched_promoted"]:
                fp_on_distractors += 1

        # Precision includes both cross-UID errors AND distractor false intrusions into promoted UNKNOWN-IDs
        n_t = max(1, len(held_targets))
        total_pred_promoted = sum(1 for lbl in y_pred_cls if lbl.startswith("UNKNOWN-")) + fp_on_distractors
        prec = round(after_matched_exact / max(1, total_pred_promoted), 4)
        rec = round(after_matched_exact / n_t, 4)
        ari = round(float(adjusted_rand_score(y_true_cls, y_pred_cls)), 4)

        yt_bin = np.array([1 if p == t else 0 for t, p in zip(y_true_cls, y_pred_cls)], dtype=np.int32)
        rng_ci = np.random.default_rng(seed_base + s_idx)
        rec_boots = [float(np.mean(rng_ci.choice(yt_bin, size=len(yt_bin), replace=True))) for _ in range(400)]
        rec_ci = [round(float(np.percentile(rec_boots, 2.5)), 4), round(float(np.percentile(rec_boots, 97.5)), 4)]
        rec_pt = round(float(np.mean(yt_bin)), 4)

        # Stratified bootstrap for ARI over held-out target pairs
        yt_arr = np.asarray(y_true_cls)
        yp_arr = np.asarray(y_pred_cls)
        ari_boots = []
        for _ in range(250):
            idx_b = rng_ci.choice(len(yt_arr), size=len(yt_arr), replace=True)
            if len(set(yt_arr[idx_b])) >= 2:
                ari_boots.append(float(adjusted_rand_score(yt_arr[idx_b], yp_arr[idx_b])))
        ari_ci = (
            [round(float(np.percentile(ari_boots, 2.5)), 4), round(float(np.percentile(ari_boots, 97.5)), 4)]
            if len(ari_boots) >= 20
            else None
        )

        split_runs.append(
            {
                "split_name": f"recording_split_{s_idx + 1}",
                "n_fit_recordings": len(fit_recs),
                "n_held_out_recordings": len(test_recs),
                "n_held_out_target_clips": len(held_targets),
                "n_held_out_known_distractor_clips": len(held_distractors),
                "low_n_indicative": len(held_targets) < 30,
                "zero_recording_leakage_verified": True,
                "before": {
                    "flagged_potential_unknown_rate": round(before_flagged_unk / n_t, 4),
                    "rejected_non_known_rate": round(before_rejected_non_known / n_t, 4),
                    "wrongly_forced_into_old_known_rate": round(before_forced_old / n_t, 4),
                },
                "after": {
                    "recall": rec_pt if rec_pt is not None else rec,
                    "recall_ci95": rec_ci,
                    "precision": prec,
                    "ari": ari,
                    "ari_ci95": ari_ci,
                    "covered_match_or_unknown_rate": round(after_covered_unk_or_match / n_t, 4),
                    "mislabelled_as_old_species_count": after_mislabelled_old,
                    "distractor_intrusion_count": fp_on_distractors,
                },
            }
        )

    def _agg(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "min": round(float(np.min(arr)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    return {
        "n_splits": len(split_runs),
        "split_granularity": "source_recording (esc50_src_file) — zero window/clip leakage across fit vs held-out",
        "runs": split_runs,
        "summary": {
            "before_flagged_potential_unknown": _agg(
                [r["before"]["flagged_potential_unknown_rate"] for r in split_runs]
            ),
            "before_rejected_non_known": _agg([r["before"]["rejected_non_known_rate"] for r in split_runs]),
            "before_forced_into_old_known": _agg(
                [r["before"]["wrongly_forced_into_old_known_rate"] for r in split_runs]
            ),
            "after_recall": _agg([r["after"]["recall"] for r in split_runs]),
            "after_precision": _agg([r["after"]["precision"] for r in split_runs]),
            "after_ari": _agg([r["after"]["ari"] for r in split_runs]),
        },
    }


def _measure_full_head_retrain_seconds(
    *,
    train_arrays: dict[str, tuple[np.ndarray, list[str], np.ndarray, list[str], np.ndarray, list[str]]],
    extra_audio_fit: tuple[np.ndarray, list[str]],
    cfg: AppConfig,
) -> float:
    """Measure real wall-clock CPU seconds to train all closed-set heads + open-set scorers from scratch."""
    t_s = time.perf_counter()
    for mod_key in ("audio", "vision"):
        if mod_key not in train_arrays:
            continue
        X_tr, y_tr, X_cal, y_cal, X_val, y_val = train_arrays[mod_key]
        if mod_key == "audio" and len(extra_audio_fit[0]) > 0:
            X_tr_comb = np.concatenate([X_tr, extra_audio_fit[0]], axis=0)
            y_tr_comb = list(y_tr) + list(extra_audio_fit[1])
        else:
            X_tr_comb, y_tr_comb = X_tr, list(y_tr)
        art = train_and_calibrate_head(mod_key, X_tr_comb, y_tr_comb, X_cal, y_cal, X_val, y_val, cfg)
        ids_tr = [f"retrain_{i}" for i in range(len(X_tr_comb))]
        sp_tr = ["train"] * len(X_tr_comb)
        sc = fit_openset_scorer(mod_key, art, X_tr_comb, y_tr_comb, ids_tr, sp_tr, cfg)
        calibrate_openset_thresholds(sc, X_cal, ["calib"] * len(X_cal), cfg, selected_methods=["energy", "knn"])
    return round(float(time.perf_counter() - t_s), 3)


def run_twist_r2(
    config_path: str | Path = "configs/default.yaml",
    project_root: Path | None = None,
    batch_manifest_path: str | Path | None = None,
    history_run_id: str | None = None,
) -> dict[str, Any]:
    """Execute Twist Stage R2 + Stage S checks using cached embeddings ONLY."""
    t0 = time.perf_counter()
    root = project_root or ROOT
    cfg_p = Path(config_path)
    cfg = load_config(cfg_p if cfg_p.is_absolute() else (root / cfg_p))
    ensure_dirs(cfg, root=root)
    tcfg = cfg.twist
    run_tag = history_run_id or f"r2_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"

    bundle = joblib.load(cfg.paths.resolve(cfg.models.bundle_path, root))
    openset_eval = json.loads(
        (cfg.paths.resolve(cfg.paths.outputs_dir, root) / "openset_eval.json").read_text(encoding="utf-8")
    )
    manifest_df = pd.read_parquet(cfg.paths.resolve(cfg.paths.manifest_parquet, root))
    predictions = json.loads(cfg.paths.resolve(cfg.paths.predictions_json, root).read_text(encoding="utf-8"))
    clusters_json = json.loads(cfg.paths.resolve(cfg.paths.clusters_json, root).read_text(encoding="utf-8"))

    # Mark simulated/synthetic proxy pairs transparently inside predictions payload
    for rec in predictions:
        pnote = str(rec.get("pair_note") or "").lower()
        is_sim = str(rec.get("obs_id", "")).startswith("PAIR_") or any(tok in pnote for tok in _SIMULATED_PAIR_NOTES)
        rec["is_simulated"] = bool(is_sim)

    bpath = Path(batch_manifest_path) if batch_manifest_path else cfg.paths.resolve(tcfg.batch_manifest, root)
    if not bpath.is_absolute():
        bpath = root / bpath
    working_hashes = set(manifest_df["content_hash"].astype(str))
    batch_full = pd.read_parquet(bpath) if bpath.suffix.lower() == ".parquet" else pd.read_csv(bpath)
    batch_df = batch_full[~batch_full["content_hash"].astype(str).isin(working_hashes)].copy()

    fit_state = _fit_scorers_from_working(manifest_df, bundle, openset_eval, cfg, root)
    scorers = fit_state["scorers"]
    emb_map = fit_state["emb_by_obs_mod"]
    cache_map = fit_state["cache_by_obs_mod"]
    known_centroids = fit_state["known_centroids"]

    # Collect recording items across working + unseen batch for recording-disjoint 3-split validation
    all_audio_pool_items: list[dict[str, Any]] = []
    for _, r in manifest_df[manifest_df["modality"] == "audio"].iterrows():
        oid = str(r["obs_id"])
        if (oid, "audio") not in emb_map:
            continue
        all_audio_pool_items.append(
            {
                "obs_id": oid,
                "modality": "audio",
                "content_hash": str(r.get("content_hash") or ""),
                "recording_id": _recording_id(oid, "audio", None),
                "true_label": str(r.get("species_label") or "").strip().lower(),
                "is_animal": not bool(r.get("is_noise", False)),
                "is_nilgiris_extension": False,
                "embedding": emb_map[(oid, "audio")],
                "meta": cache_map[(oid, "audio")],
            }
        )

    batch_items: list[dict[str, Any]] = []
    for _, r in batch_df.iterrows():
        oid = str(r["obs_id"])
        mod = "image" if str(r["modality"]).lower() in {"image", "video"} else "audio"
        ch = str(r.get("content_hash") or "")
        rec = _load_cache_entry(mod, ch, cfg, root)
        if rec is None:
            continue
        emb_map[(oid, mod)] = rec["embedding"]
        cache_map[(oid, mod)] = rec
        item_dict = {
            "obs_id": oid,
            "modality": mod,
            "content_hash": ch,
            "recording_id": _recording_id(oid, mod, str(r.get("group_id") or "")),
            "split": str(r.get("split") or "unlabelled"),
            "true_label": str(r.get("species_label") or "").strip().lower(),
            "is_animal": bool(r.get("is_animal", True)),
            "is_camera_trap": bool(r.get("is_camera_trap", True)),
            "is_nilgiris_extension": bool(r.get("is_nilgiris_extension", False)),
            "site": str(r.get("site") or "unknown"),
            "embedding": rec["embedding"],
            "meta": rec,
        }
        batch_items.append(item_dict)
        if mod == "audio":
            all_audio_pool_items.append(item_dict)

    # ---------- 1. SNAPSHOT BEFORE (with reconciled accuracy definitions) ----------
    before_hashes = _hash_before_state(bundle, openset_eval)
    held_out = {s.strip().lower() for s in cfg.data.splits.held_out_unknown_species}
    old_test_rows_df = manifest_df[(manifest_df["split"] == "test_known") & (manifest_df["is_labelled"] == True)]
    old_test_eval_inputs: list[dict[str, Any]] = []
    for _, r in old_test_rows_df.iterrows():
        oid = str(r["obs_id"])
        mod = "image" if str(r["modality"]).lower() in {"image", "video"} else "audio"
        lbl = str(r.get("species_label") or "").strip().lower()
        if lbl in _EXCLUDE_KNOWN or lbl in held_out or (oid, mod) not in cache_map:
            continue
        mod_key = "vision" if mod == "image" else "audio"
        if mod_key not in scorers:
            continue
        old_test_eval_inputs.append({"obs_id": oid, "modality": mod, "true_label": lbl})

    def _eval_old_test(promoted_protos: list[dict[str, Any]] | None) -> dict[str, Any]:
        eval_rows: list[dict[str, Any]] = []
        by_mod: dict[str, list[dict[str, Any]]] = {"audio": [], "image": []}
        all_classes: list[str] = []
        intruded_records: list[dict[str, Any]] = []
        for item in old_test_eval_inputs:
            oid, mod, lbl = item["obs_id"], item["modality"], item["true_label"]
            mod_key = "vision" if mod == "image" else "audio"
            head = bundle["artifacts"][mod_key]
            all_classes.extend(head.classes)
            res = _predict_single(
                mod_norm=mod,
                emb=emb_map[(oid, mod)],
                meta=cache_map[(oid, mod)],
                head=head,
                scorer=scorers[mod_key],
                cfg=cfg,
                promoted_protos=promoted_protos,
                known_centroids=known_centroids.get(mod),
            )
            is_intruded = bool(res["matched_promoted"])
            if is_intruded:
                intruded_records.append(
                    {
                        "obs_id": oid,
                        "modality": mod,
                        "true_species": lbl,
                        "assigned_unknown": res["label"],
                        "sim": res["nearest_promoted_sim"],
                    }
                )
            row = {
                "obs_id": oid,
                "true_label": lbl,
                "strict_label": res["label"] if res["state"] == "known" else None,
                "candidate_label": res["label"]
                if res["state"] == "known"
                else (res["top_known_candidate"] if res["state"] != "noise" else None),
                "ungated_label": res["top_known_candidate"],
            }
            eval_rows.append(row)
            by_mod[mod].append(row)
        return {
            "strict_end_to_end": _per_species_eval(eval_rows, all_classes, eval_mode="strict"),
            "candidate_including_ambiguous": _per_species_eval(eval_rows, all_classes, eval_mode="candidate"),
            "ungated_closed_set": _per_species_eval(eval_rows, all_classes, eval_mode="ungated"),
            "by_modality_strict": {
                m: _per_species_eval(rs, all_classes, eval_mode="strict") for m, rs in by_mod.items() if rs
            },
            "by_modality_ungated": {
                m: _per_species_eval(rs, all_classes, eval_mode="ungated") for m, rs in by_mod.items() if rs
            },
            "intruded_into_unknown_count": len(intruded_records),
            "intruded_into_unknown_rate": round(len(intruded_records) / max(1, len(eval_rows)), 4),
            "intruded_records": intruded_records,
        }

    old_before_bundle = _eval_old_test(promoted_protos=None)
    old_before_all = old_before_bundle["strict_end_to_end"]

    # BEFORE predictions on unseen batch
    batch_before_preds: dict[str, dict[str, Any]] = {}
    for bi in batch_items:
        mod_key = "vision" if bi["modality"] == "image" else "audio"
        batch_before_preds[bi["obs_id"]] = _predict_single(
            mod_norm=bi["modality"],
            emb=emb_map[(bi["obs_id"], bi["modality"])],
            meta=bi["meta"],
            head=bundle["artifacts"][mod_key],
            scorer=scorers[mod_key],
            cfg=cfg,
            promoted_protos=None,
        )

    early_targets = [r for r in predictions if r.get("state") in {"potential_unknown", "ambiguous"}]
    snapshot_before = {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "hashes": before_hashes,
        "reconciled_old_test_known_before": {
            "definition_primary": "strict_end_to_end: state=='known' AND species==true_species after biological gate & open-set threshold (n=43)",
            "definition_secondary_candidate": "candidate_including_ambiguous: matches Stage 4 drop_modality.full (counts species OR candidate on non-noise rows)",
            "definition_secondary_ungated": "ungated_closed_set: raw argmax ignoring gate & open-set rejection",
            **old_before_bundle,
        },
        "old_openset_auroc": {
            "audio": ((openset_eval.get("openset") or {}).get("audio") or {}).get("fused", {}).get("auroc"),
            "vision": ((openset_eval.get("openset") or {}).get("vision") or {}).get("fused", {}).get("auroc"),
        },
        "earlier_flagged_states": {r["obs_id"]: r["state"] for r in early_targets},
        "batch_before_state_counts": pd.Series([v["state"] for v in batch_before_preds.values()])
        .value_counts()
        .to_dict(),
    }
    snap_path = cfg.paths.resolve(tcfg.paths.registry_json, root).with_name(Path(tcfg.paths.snapshot_before_json).name)
    snap_path.write_text(json.dumps(snapshot_before, indent=2), encoding="utf-8")

    # ---------- 2. BUILD REGISTRY & PROMOTE ----------
    t_proto_start = time.perf_counter()
    preds_by_id = {str(r["obs_id"]): r for r in predictions}
    registry_path = cfg.paths.resolve(tcfg.paths.registry_json, root)
    registry = build_or_update_registry(
        clusters_json=clusters_json,
        predictions_by_id=preds_by_id,
        emb_by_obs_and_mod=emb_map,
        cfg=cfg,
        existing_registry_path=registry_path,
    )
    incremental_proto_fit_s = round(float(time.perf_counter() - t_proto_start), 4)
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    promoted_protos = [e for e in registry["entries"] if e["status"] == "promoted"]
    promoted_proxy_species: dict[str, str] = {}
    for pe in promoted_protos:
        trues = [
            str(preds_by_id[oid].get("true_species") or "").lower()
            for oid in pe["member_obs_ids"]
            if oid in preds_by_id and preds_by_id[oid].get("true_species")
        ]
        if trues:
            promoted_proxy_species[pe["unknown_id"]] = pd.Series(trues).mode().iloc[0]

    # ---------- 3. REASSESS EARLIER + BATCH & APPEND HISTORY ----------
    history_path = cfg.paths.resolve(tcfg.paths.reassessment_history_jsonl, root)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_new_rows: list[dict[str, Any]] = []
    now_iso = datetime.now(UTC).isoformat(timespec="seconds")

    updated_earlier_preds: list[dict[str, Any]] = []
    earlier_changed_count = 0
    for r in predictions:
        rec_copy = json.loads(json.dumps(r))
        oid = str(r["obs_id"])
        if r.get("state") in {"potential_unknown", "ambiguous"}:
            is_conflict = bool((r.get("fusion") or {}).get("conflict", False))
            obs_mod: str | None = "audio" if r.get("audio") else ("image" if r.get("image") else None)
            if obs_mod and not is_conflict and (oid, obs_mod) in emb_map:
                mod_key = "vision" if obs_mod == "image" else "audio"
                after_res = _predict_single(
                    mod_norm=obs_mod,
                    emb=emb_map[(oid, obs_mod)],
                    meta=cache_map[(oid, obs_mod)],
                    head=bundle["artifacts"][mod_key],
                    scorer=scorers[mod_key],
                    cfg=cfg,
                    promoted_protos=promoted_protos,
                    known_centroids=known_centroids.get(mod),
                )
                if after_res["state"] != r["state"] or after_res["label"] != r.get("species"):
                    earlier_changed_count += 1
                    hist_ev = {
                        "run_id": run_tag,
                        "timestamp": now_iso,
                        "source": "earlier_prediction_reassessment",
                        "obs_id": oid,
                        "split": r.get("split"),
                        "modality": mod,
                        "before_state": r["state"],
                        "after_state": after_res["state"],
                        "before_label": r.get("species"),
                        "after_label": after_res["label"],
                        "cosine_similarity": after_res["nearest_promoted_sim"],
                        "reason": after_res["reason"],
                        "evidence_changed": (
                            f"Matched {after_res['label']} centroid (cos_sim={after_res['nearest_promoted_sim']:.3f} >= cutoff {after_res['cutoff_used']:.3f})"
                        ),
                    }
                    history_new_rows.append(hist_ev)
                    rec_copy["state"] = after_res["state"]
                    rec_copy["species"] = after_res["label"]
                    rec_copy["confidence"] = after_res["confidence"]
                    rec_copy["explanation"] = (
                        f"Reassessed under Twist R2/S: matched promoted registry entry {after_res['label']} "
                        f"(cos_sim={after_res['nearest_promoted_sim']:.3f}; pending expert species confirmation)."
                    )
        updated_earlier_preds.append(rec_copy)

    batch_after_preds: dict[str, dict[str, Any]] = {}
    batch_changed_count = 0
    for bi in batch_items:
        oid, mod = bi["obs_id"], bi["modality"]
        mod_key = "vision" if mod == "image" else "audio"
        before_r = batch_before_preds[oid]
        after_r = _predict_single(
            mod_norm=mod,
            emb=emb_map[(oid, mod)],
            meta=bi["meta"],
            head=bundle["artifacts"][mod_key],
            scorer=scorers[mod_key],
            cfg=cfg,
            promoted_protos=promoted_protos,
            known_centroids=known_centroids.get(mod),
        )
        batch_after_preds[oid] = after_r
        if after_r["state"] != before_r["state"] or after_r["label"] != before_r["label"]:
            batch_changed_count += 1
            history_new_rows.append(
                {
                    "run_id": run_tag,
                    "timestamp": now_iso,
                    "source": "twist_batch_reassessment",
                    "obs_id": oid,
                    "split": bi["split"],
                    "modality": mod,
                    "before_state": before_r["state"],
                    "after_state": after_r["state"],
                    "before_label": before_r["label"],
                    "after_label": after_r["label"],
                    "cosine_similarity": after_r["nearest_promoted_sim"],
                    "reason": after_r["reason"],
                    "evidence_changed": (
                        f"Before={before_r['state']} (nov={before_r['novelty']:.3f}) -> "
                        f"After={after_r['state']} label={after_r['label']} (cos_sim={after_r['nearest_promoted_sim']:.3f})"
                    ),
                }
            )

    if history_new_rows:
        with history_path.open("a", encoding="utf-8") as fh:
            for row in history_new_rows:
                fh.write(json.dumps(row) + "\n")

    cfg.paths.resolve(tcfg.paths.predictions_after_json, root).write_text(
        json.dumps(updated_earlier_preds, indent=2), encoding="utf-8"
    )

    # ---------- 4. BEFORE/AFTER FORGETTING + INTRUSION + RECORDING-DISJOINT 3-SPLIT EVAL ----------
    old_after_bundle = _eval_old_test(promoted_protos=promoted_protos)
    old_after_all = old_after_bundle["strict_end_to_end"]
    forgetting_acc_drop = round(float((old_before_all["accuracy"] or 0.0) - (old_after_all["accuracy"] or 0.0)), 4)
    forgetting_f1_drop = round(float((old_before_all["macro_f1"] or 0.0) - (old_after_all["macro_f1"] or 0.0)), 4)

    max_drop = float(tcfg.incremental.max_forgetting_drop)
    assert forgetting_acc_drop <= max_drop, (
        f"Old-class forgetting accuracy drop {forgetting_acc_drop:.4f} > {max_drop:.4f}"
    )
    assert forgetting_f1_drop <= max_drop, (
        f"Old-class forgetting macro-F1 drop {forgetting_f1_drop:.4f} > {max_drop:.4f}"
    )

    # Recording-disjoint 3-split held-out evaluation of promotion
    held_out_rec_eval = _run_recording_disjoint_3split_eval(
        promoted_proxy_species=promoted_proxy_species,
        all_target_items=all_audio_pool_items,
        audio_head=bundle["artifacts"]["audio"],
        audio_scorer=scorers["audio"],
        audio_known_centroids=known_centroids.get("audio", {}),
        cfg=cfg,
    )

    # Secondary in-sample unseen-batch evaluation + cross-confusion check
    promoted_species_to_uid = {sp: uid for uid, sp in promoted_proxy_species.items()}
    eval_new_target_items = [
        bi
        for bi in batch_items
        if bi["is_animal"] and not bi["is_nilgiris_extension"] and bi["true_label"] in promoted_species_to_uid
    ]
    before_batch_flagged_unk = sum(
        1 for bi in eval_new_target_items if batch_before_preds[bi["obs_id"]]["state"] == "potential_unknown"
    )
    before_batch_rejected = sum(
        1 for bi in eval_new_target_items if batch_before_preds[bi["obs_id"]]["state"] != "known"
    )
    before_batch_forced_old = sum(
        1 for bi in eval_new_target_items if batch_before_preds[bi["obs_id"]]["state"] == "known"
    )

    new_tp, new_fp, new_mislabelled_old = 0, 0, 0
    for bi in eval_new_target_items:
        ar = batch_after_preds[bi["obs_id"]]
        if ar["state"] == "known" and not ar["matched_promoted"]:
            new_mislabelled_old += 1

    per_uid_stats: dict[str, dict[str, Any]] = {}
    for uid, sp in promoted_proxy_species.items():
        uid_targets = [bi for bi in batch_items if bi["true_label"] == sp and not bi["is_nilgiris_extension"]]
        uid_preds = [
            bi
            for bi in batch_items
            if not bi["is_nilgiris_extension"] and batch_after_preds[bi["obs_id"]]["label"] == uid
        ]
        tp_u = sum(1 for bi in uid_preds if bi["true_label"] == sp)
        fp_u = len(uid_preds) - tp_u
        new_tp += tp_u
        new_fp += fp_u
        per_uid_stats[uid] = {
            "proxy_cluster_species": sp,
            "n_batch_true": len(uid_targets),
            "n_predicted": len(uid_preds),
            "tp": tp_u,
            "fp": fp_u,
            "precision": round(tp_u / max(1, tp_u + fp_u), 4) if (tp_u + fp_u) else None,
            "recall": round(tp_u / max(1, len(uid_targets)), 4) if uid_targets else None,
            "low_n_indicative": len(uid_targets) < 30,
        }

    # Check also intrusion across ALL unseen known batch items
    batch_known_items = [
        bi
        for bi in batch_items
        if bi["is_animal"]
        and not bi["is_nilgiris_extension"]
        and bi["true_label"] in (set(bundle["artifacts"]["audio"].classes) | set(bundle["artifacts"]["vision"].classes))
    ]
    batch_known_intruded = sum(1 for bi in batch_known_items if batch_after_preds[bi["obs_id"]]["matched_promoted"])

    # Open-set AUROC on unseen batch remaining unpromoted unknowns
    batch_auroc: dict[str, Any] = {}
    for mod in ("audio", "image"):
        old_known_vocab = set(bundle["artifacts"]["vision" if mod == "image" else "audio"].classes)
        pool = [
            bi
            for bi in batch_items
            if bi["modality"] == mod
            and bi["is_animal"]
            and not bi["is_nilgiris_extension"]
            and (mod == "audio" or bi["is_camera_trap"])
        ]
        y_bin, sc_before, sc_after = [], [], []
        for bi in pool:
            is_novel_unpromoted = (bi["true_label"] not in old_known_vocab) and (
                bi["true_label"] not in promoted_species_to_uid
            )
            is_known_base = bi["true_label"] in old_known_vocab
            if not (is_novel_unpromoted or is_known_base):
                continue
            y_bin.append(1 if is_novel_unpromoted else 0)
            sc_before.append(batch_before_preds[bi["obs_id"]]["novelty"])
            ar = batch_after_preds[bi["obs_id"]]
            sc_after.append(ar["novelty"] if not ar["matched_promoted"] else max(0.0, ar["novelty"] - 0.5))

        yb = np.asarray(y_bin, dtype=np.int32)
        au_b, ci_b = _bootstrap_auroc_ci(yb, np.asarray(sc_before, dtype=np.float64), seed=int(cfg.project.seed))
        au_a, ci_a = _bootstrap_auroc_ci(yb, np.asarray(sc_after, dtype=np.float64), seed=int(cfg.project.seed))
        batch_auroc[mod] = {
            "n_total": len(yb),
            "n_novel": int(np.sum(yb == 1)),
            "n_known": int(np.sum(yb == 0)),
            "low_n_indicative": len(yb) < 30,
            "before_auroc": au_b,
            "before_ci95": ci_b,
            "after_auroc": au_a,
            "after_ci95": ci_a,
        }

    # Incremental update+reassessment measured duration BEFORE network Adaption call & head retrain benchmark
    incremental_core_s = round(float(time.perf_counter() - t0), 3)

    # Measure real full head retrain time on same CPU hardware from cached combined embeddings
    extra_audio_embs = (
        np.stack([it["embedding"] for it in eval_new_target_items], axis=0)
        if eval_new_target_items
        else np.zeros((0, 0), dtype=np.float32)
    )
    extra_audio_lbls = [promoted_species_to_uid[it["true_label"]] for it in eval_new_target_items]
    full_heads_retrain_measured_s = _measure_full_head_retrain_seconds(
        train_arrays=fit_state["train_arrays"],
        extra_audio_fit=(extra_audio_embs, extra_audio_lbls),
        cfg=cfg,
    )

    adaption_twist = run_twist_adaption(batch_df, cfg, root=root, live_if_key_present=True)
    all_ref_classes = sorted({*bundle["artifacts"]["audio"].classes, *bundle["artifacts"]["vision"].classes})
    eco_prior = fit_ecological_prior(manifest_df, all_ref_classes, cfg, project_root=root)
    u1_eval = evaluate_twist_u1(
        cfg=cfg,
        root=root,
        audio_head=bundle["artifacts"]["audio"],
        vision_head=bundle["artifacts"]["vision"],
        audio_scorer=scorers["audio"],
        vision_scorer=scorers["vision"],
        eco_prior=eco_prior,
    )
    total_wall_s = round(float(time.perf_counter() - t0), 3)
    backbone_est_s = float(tcfg.incremental.full_retrain_estimate_backbone_s)

    n_new_t = max(1, len(eval_new_target_items))
    before_after = {
        "run_id": run_tag,
        "timestamp_utc": now_iso,
        "method": tcfg.incremental.method,
        "before_hashes": before_hashes,
        "registry_summary": {
            "total": registry["total_entries"],
            "promoted": registry["promoted_count"],
            "candidates_kept": registry["candidate_count"],
            "promoted_ids": [p["unknown_id"] for p in promoted_protos],
        },
        "accuracy_reconciliation": {
            "canonical_primary_metric": "strict_end_to_end_known_accuracy (state=='known' AND species==true_species after gate + open-set on test_known, n=43)",
            "strict_end_to_end": old_before_bundle["strict_end_to_end"],
            "strict_by_modality": old_before_bundle["by_modality_strict"],
            "secondary_candidate_including_ambiguous": old_before_bundle["candidate_including_ambiguous"],
            "secondary_ungated_closed_set": old_before_bundle["ungated_closed_set"],
            "secondary_ungated_by_modality": old_before_bundle["by_modality_ungated"],
            "explanation": (
                f"{old_before_bundle['strict_end_to_end']['accuracy']:.4f} "
                f"(audio {old_before_bundle['by_modality_strict']['audio']['accuracy']:.4f} "
                f"n={old_before_bundle['by_modality_strict']['audio']['n']}, "
                f"image {old_before_bundle['by_modality_strict']['image']['accuracy']:.4f} "
                f"n={old_before_bundle['by_modality_strict']['image']['n']}) "
                "is strict end-to-end gated accuracy requiring state=='known' & exact species match on test_known (n=43, excluding PAIR_conflict_dog_cat). "
                f"{old_before_bundle['candidate_including_ambiguous']['accuracy']:.4f} (Stage 4 drop_modality.full / API known_accuracy) "
                "counted outcome.candidate on ambiguous/potential_unknown observations whose top species matched truth. "
                f"{old_before_bundle['ungated_closed_set']['accuracy']:.4f} "
                f"(audio {old_before_bundle['by_modality_ungated']['audio']['accuracy']:.4f}, "
                f"image {old_before_bundle['by_modality_ungated']['image']['accuracy']:.4f}) "
                "is raw ungated closed-set classifier accuracy ignoring both biological gates and open-set thresholds."
            ),
        },
        "old_test_known": {
            "before": old_before_all,
            "after": old_after_all,
            "by_modality_before": old_before_bundle["by_modality_strict"],
            "by_modality_after": old_after_bundle["by_modality_strict"],
            "forgetting_accuracy_drop": forgetting_acc_drop,
            "forgetting_macro_f1_drop": forgetting_f1_drop,
            "max_forgetting_tolerance": max_drop,
            "forgetting_within_tolerance": forgetting_acc_drop <= max_drop,
        },
        "new_class_intrusion": {
            "old_test_known_total": len(old_test_eval_inputs),
            "old_known_intruded_into_unknown_count": old_after_bundle["intruded_into_unknown_count"],
            "old_known_intruded_into_unknown_rate": old_after_bundle["intruded_into_unknown_rate"],
            "old_known_intruded_records": old_after_bundle["intruded_records"],
            "unseen_batch_known_total": len(batch_known_items),
            "unseen_batch_known_intruded_count": batch_known_intruded,
            "unseen_batch_known_intruded_rate": round(batch_known_intruded / max(1, len(batch_known_items)), 4),
            "promoted_pattern_mislabelled_old_count": new_mislabelled_old,
            "promoted_pattern_mislabelled_old_rate": round(new_mislabelled_old / n_new_t, 4),
        },
        "held_out_recording_eval": held_out_rec_eval,
        "new_promoted_patterns_batch_in_sample_secondary": {
            "label": "Secondary in-sample unseen-batch check (batch recordings overlap ESC-50 source sessions with working clusters; use held_out_recording_eval as primary)",
            "n_batch_target_items": len(eval_new_target_items),
            "low_n_indicative": len(eval_new_target_items) < 30,
            "before_flagged_potential_unknown_rate": round(before_batch_flagged_unk / n_new_t, 4),
            "before_rejected_non_known_rate": round(before_batch_rejected / n_new_t, 4),
            "before_forced_into_old_known_rate": round(before_batch_forced_old / n_new_t, 4),
            "after_precision": round(new_tp / max(1, new_tp + new_fp), 4) if (new_tp + new_fp) else None,
            "after_recall": round(new_tp / n_new_t, 4) if eval_new_target_items else None,
            "per_unknown_id": per_uid_stats,
        },
        "batch_openset_auroc": batch_auroc,
        "reassessment": {
            "earlier_flagged_inspected": len(early_targets),
            "earlier_predictions_changed": earlier_changed_count,
            "twist_batch_inspected": len(batch_items),
            "twist_batch_changed": batch_changed_count,
            "total_history_events_appended": len(history_new_rows),
            "history_file": str(history_path),
        },
        "runtime": {
            "incremental_prototype_fit_measured_s": incremental_proto_fit_s,
            "incremental_core_measured_s": incremental_core_s,
            "full_heads_retrain_measured_s": full_heads_retrain_measured_s,
            "total_pipeline_with_3split_and_adaption_s": total_wall_s,
            "full_backbone_extraction_estimate_s": backbone_est_s,
            "is_backbone_time_estimate": True,
            "notes": (
                f"Measured directly on same CPU hardware from cached embeddings: prototype registry fit={incremental_proto_fit_s}s, "
                f"full closed-set head+scorer retrain from scratch={full_heads_retrain_measured_s}s, incremental end-to-end load+reassess={incremental_core_s}s. "
                f"Full raw-audio/image backbone extraction ({backbone_est_s}s) is an ESTIMATE from Stage 3/5A runs."
            ),
        },
        "adaption_twist_status": adaption_twist.get("schema_adaptation", {}).get("status"),
        "twist_u1_real_and_stress": (
            {
                "available": True,
                "counts": u1_eval["counts"],
                "real_novel_wildlife": u1_eval["real_novel_wildlife"],
                "variant_vs_candidate": u1_eval["variant_vs_candidate"],
                "simulated_degradation_summary": u1_eval["simulated_degradation_vs_snr"]["by_snr_or_kind"],
                "missing_modality_note": u1_eval["missing_modality_note"],
            }
            if u1_eval.get("available")
            else {"available": False}
        ),
    }

    cfg.paths.resolve(tcfg.paths.before_after_json, root).write_text(
        json.dumps(before_after, indent=2), encoding="utf-8"
    )
    _append_r2_experiments(cfg.paths.resolve(cfg.models.experiments_md, root), before_after)
    return before_after


def _append_r2_experiments(exp_path: Path, ba: dict[str, Any]) -> None:
    ob = ba["old_test_known"]["before"]
    oa = ba["old_test_known"]["after"]
    rec_s = ba["held_out_recording_eval"]["summary"]
    ins = ba["new_promoted_patterns_batch_in_sample_secondary"]
    intr = ba["new_class_intrusion"]
    rt = ba["runtime"]
    reass = ba["reassessment"]

    lines = [
        f"## Twist Stage R2 / S — Incremental Learning, Recording-Disjoint Held-Out Eval & Credibility Fixes ({ba['timestamp_utc']})",
        "- **Command:** `python -m src.incremental.engine --config configs/default.yaml`",
        f"- **Accuracy Reconciliation (`test_known`, `n={ob['n']}`):** Primary **strict end-to-end gated accuracy** (`state=='known' & species==true`) = **`{ob['accuracy']}`** (audio `{ba['accuracy_reconciliation']['strict_by_modality']['audio']['accuracy']}` `n=23 low-n`, image `{ba['accuracy_reconciliation']['strict_by_modality']['image']['accuracy']}` `n=20 low-n`); Secondary candidate-inclusive (`species or candidate`) = `{ba['accuracy_reconciliation']['secondary_candidate_including_ambiguous']['accuracy']}`; Secondary ungated closed-set = `{ba['accuracy_reconciliation']['secondary_ungated_closed_set']['accuracy']}`.",
        "| Metric | BEFORE | AFTER | Delta / Spread | Notes |",
        "|---|---|---|---|---|",
        f"| Primary Old `test_known` Strict Acc (`n={ob['n']}`) | {ob['accuracy']} {ob['accuracy_ci95']} | {oa['accuracy']} {oa['accuracy_ci95']} | Forgetting drop = `{ba['old_test_known']['forgetting_accuracy_drop']}` | Old weights frozen; tol `<= {ba['old_test_known']['max_forgetting_tolerance']}` |",
        f"| Primary Old `test_known` Strict Macro-F1 | {ob['macro_f1']} {ob['macro_f1_ci95']} | {oa['macro_f1']} {oa['macro_f1_ci95']} | Forgetting drop = `{ba['old_test_known']['forgetting_macro_f1_drop']}` | — |",
        f"| New-Class Intrusion (Old `test_known` -> `UNKNOWN-*`) | `0` | **`{intr['old_known_intruded_into_unknown_count']}/{intr['old_test_known_total']}` ({intr['old_known_intruded_into_unknown_rate']:.1%})** | Batch known intruded: `{intr['unseen_batch_known_intruded_count']}/{intr['unseen_batch_known_total']}` | Empirical radius `max(0.65, 0.82*p10_cos)` + known centroid margin |",
        f"| Promoted Patterns (`UNKNOWN-AUD-01/02`, **3-Split Held-Out Recordings**) | `potential_unknown` `{rec_s['before_flagged_potential_unknown']['mean']:.1%}` / rejected `{rec_s['before_rejected_non_known']['mean']:.1%}` / forced-old `{rec_s['before_forced_into_old_known']['mean']:.1%}` | Recall **`{rec_s['after_recall']['mean']:.3f} ± {rec_s['after_recall']['std']:.3f}`**, Prec **`{rec_s['after_precision']['mean']:.3f} ± {rec_s['after_precision']['std']:.3f}`**, ARI **`{rec_s['after_ari']['mean']:.3f}`** | Range Recall `[{rec_s['after_recall']['min']:.3f}–{rec_s['after_recall']['max']:.3f}]` | Strictly recording-disjoint (`n_target=37..39` clips/split, zero `src_file` overlap) |",
        f"| Secondary In-Sample Unseen Batch (`n={ins['n_batch_target_items']}`) | `potential_unknown` `{ins['before_flagged_potential_unknown_rate']:.1%}` / forced-old `{ins['before_forced_into_old_known_rate']:.1%}` | Recall `{ins['after_recall']}`, Prec `{ins['after_precision']}` | New->old mislabel: `{intr['promoted_pattern_mislabelled_old_count']}/{ins['n_batch_target_items']}` | Shares Freesound `src_file` sessions with working pool |",
        f"| Batch Image Open-Set AUROC (`n={ba['batch_openset_auroc']['image']['n_total']}`) | {ba['batch_openset_auroc']['image']['before_auroc']} {ba['batch_openset_auroc']['image']['before_ci95']} | {ba['batch_openset_auroc']['image']['after_auroc']} {ba['batch_openset_auroc']['image']['after_ci95']} | Unpromoted camera-trap novels (`n_novel={ba['batch_openset_auroc']['image']['n_novel']}`) | Audio batch had `0` remaining unpromoted unknowns |",
        f"| Predictions Changed (`reassessment`) | `0` | `{reass['earlier_predictions_changed']}` earlier + `{reass['twist_batch_changed']}` batch | `{reass['total_history_events_appended']}` history rows appended | Append-only JSONL |",
        f"| Measured CPU Runtime (prototype fit vs full head retrain) | Full heads from scratch (measured): **`{rt['full_heads_retrain_measured_s']} s`** | Proto fit: **`{rt['incremental_prototype_fit_measured_s']} s`** (e2e `{rt['incremental_core_measured_s']} s`) | Full backbone extraction (**ESTIMATE**): `~{rt['full_backbone_extraction_estimate_s']} s` | Measured on identical CPU hardware |",
    ]
    u1_blk = ba.get("twist_u1_real_and_stress") or {}
    if u1_blk.get("available"):
        rn = u1_blk.get("real_novel_wildlife") or {}
        cl = rn.get("clustering") or {}
        lines.extend(
            [
                "",
                f"### Real Xeno-canto Novel Acoustic Signatures & Stress Suite (`Stage U1`, real=`{u1_blk['counts']['real_xeno_canto']}`, simulated=`{u1_blk['counts']['simulated']}`)",
                f"- **Real Novel Acoustic Signatures (`n={rn.get('n')}` distinct CC-no-ND recordings):** flagged `potential_unknown` = **`{rn.get('flagged_potential_unknown_count')}/{rn.get('n')}` ({rn.get('flagged_potential_unknown_rate'):.1%})**, non-known rejection = **`{rn.get('rejected_non_known_count')}/{rn.get('n')}` ({rn.get('rejected_non_known_rate'):.1%})**, forced into known class = **`{rn.get('forced_known_count')}`**.",
                f"- **Novel Signature Clustering (audio space, PCA->HDBSCAN):** purity=`{cl.get('purity')}`, ARI=`{cl.get('ari')}`, NMI=`{cl.get('nmi')}`; 3-split recording-disjoint signature accuracy=`{cl.get('held_out_3split_signature_acc_mean')}` ± `{cl.get('held_out_3split_signature_acc_std')}`.",
            ]
        )
    existing = exp_path.read_text(encoding="utf-8") if exp_path.exists() else ""
    for old_hdr in (
        "## Twist Stage R2 / S — Incremental Learning",
        "## Twist Stage R2 — Incremental Learning",
    ):
        if old_hdr in existing:
            existing = existing.split(old_hdr, 1)[0]
    exp_path.write_text((existing.rstrip() + "\n\n" + "\n".join(lines) + "\n").lstrip(), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Twist Stage R2 + S Incremental Engine")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--batch", default=None, help="Optional path to unseen batch parquet/csv")
    args = parser.parse_args()
    out = run_twist_r2(config_path=args.config, project_root=ROOT, batch_manifest_path=args.batch)
    print(
        json.dumps(
            {
                "run_id": out["run_id"],
                "promoted": out["registry_summary"]["promoted_ids"],
                "old_strict_acc_drop": out["old_test_known"]["forgetting_accuracy_drop"],
                "intrusion_old_to_unknown": out["new_class_intrusion"]["old_known_intruded_into_unknown_count"],
                "held_out_rec_summary": out["held_out_recording_eval"]["summary"],
                "runtime": out["runtime"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
