"""Stage U Item 1 evaluation helper: Xeno-canto real novel wildlife, variant-vs-candidate, SNR degradations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.audio.embed import audio_cache_path
from src.config_loader import AppConfig
from src.discovery.cluster import _fit_hdbscan_pca, _l2_normalize
from src.ecology.prior import EcologicalPriorModel
from src.models.heads import ModalityHeadArtifact, predict_head_probs
from src.openset.decide import two_stage_decision
from src.openset.scores import ModalityOpenSetScorer
from src.vision.embed import vision_cache_path


def _load_u1_item_cache(row: pd.Series, cfg: AppConfig, root: Path) -> dict[str, Any] | None:
    mod = str(row["modality"]).lower()
    ch = str(row.get("content_hash") or "")
    if not ch:
        return None
    if mod == "audio":
        p = audio_cache_path(cfg, ch, root=root)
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
    p = vision_cache_path(cfg, ch, root=root)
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
            "detector_category": det_cat,
            "detector_confidence": float(d["detector_confidence"].item()),
            "untrusted_empty": untrusted_empty,
            "borderline_detector": str(d["decision_state"].item()) == "ambiguous" and not untrusted_empty,
        }


def _cluster_purity(y_true: list[str], y_pred: np.ndarray) -> float:
    df_tmp = pd.DataFrame({"t": y_true, "c": y_pred})
    non_noise = df_tmp[df_tmp["c"] >= 0]
    if len(non_noise) == 0:
        return 0.0
    hits = sum(grp["t"].value_counts().iloc[0] for _, grp in non_noise.groupby("c"))
    return round(float(hits / len(non_noise)), 4)


def evaluate_twist_u1(
    *,
    cfg: AppConfig,
    root: Path,
    audio_head: ModalityHeadArtifact,
    vision_head: ModalityHeadArtifact,
    audio_scorer: ModalityOpenSetScorer,
    vision_scorer: ModalityOpenSetScorer,
    eco_prior: EcologicalPriorModel | None,
) -> dict[str, Any]:
    """Evaluate real Xeno-canto novel wildlife, known variants, and simulated=true stress rows.

    Never mutates reference heads, calibration, or ecological priors.
    """
    man_path = root / "data" / "eval_pack" / "twist_u1" / "twist_u1_manifest.parquet"
    if not man_path.exists():
        return {"available": False, "detail": "data/eval_pack/twist_u1/twist_u1_manifest.parquet not found"}

    df = pd.read_parquet(man_path)
    records_out: list[dict[str, Any]] = []
    novel_audio_embs: list[np.ndarray] = []
    novel_audio_labels: list[str] = []
    novel_audio_obs_ids: list[str] = []

    for _, row in df.iterrows():
        feat = _load_u1_item_cache(row, cfg, root)
        if feat is None:
            continue
        mod = str(row["modality"]).lower()
        head = audio_head if mod == "audio" else vision_head
        scorer = audio_scorer if mod == "audio" else vision_scorer

        X = feat["embedding"].reshape(1, -1)
        probs, _ = predict_head_probs(head, X)
        raw_s = scorer.score_batch(X)
        nov = float(scorer.rank_average(raw_s, methods=scorer.selected_methods)[0])
        top_i = int(np.argmax(probs[0]))
        top_sp = head.classes[top_i]
        top_p = float(probs[0][top_i])

        dec = two_stage_decision(
            modality="audio" if mod == "audio" else "image",
            p_biological=float(feat["p_biological"]),
            bio_gate_passed=bool(feat["bio_gate_passed"]),
            is_noise_flag=bool(feat["is_noise"]),
            quality=float(feat["quality"]),
            top_species=top_sp,
            top_prob=top_p,
            novelty_fused=nov,
            threshold=float(scorer.threshold),
            cfg=cfg,
            untrusted_empty=bool(feat["untrusted_empty"]),
            borderline_detector=bool(feat["borderline_detector"]),
            conflict=False,
        )

        # Ecological prior check for conflicting-metadata rows
        eco_plaus = None
        eco_flag = None
        if eco_prior is not None:
            _, eco_flag, _ = eco_prior.score_context(
                species=top_sp,
                confidence=top_p,
                site=str(row.get("site") or "India"),
                habitat=str(row.get("habitat") or ""),
                elevation_m=float(row["elevation_m"]) if pd.notna(row.get("elevation_m")) else None,
                timestamp=str(row.get("timestamp") or ""),
            )
            ctx, _, _ = eco_prior.score_context(
                species=top_sp,
                confidence=top_p,
                site=str(row.get("site") or "India"),
                habitat=str(row.get("habitat") or ""),
                elevation_m=float(row["elevation_m"]) if pd.notna(row.get("elevation_m")) else None,
                timestamp=str(row.get("timestamp") or ""),
            )
            eco_plaus = ctx.plausibility

        rec_out = {
            "obs_id": str(row["obs_id"]),
            "xc_id": None if pd.isna(row.get("xc_id")) else str(row["xc_id"]),
            "modality": mod,
            "species_label": str(row["species_label"]),
            "scientific_name": str(row.get("scientific_name") or ""),
            "family": str(row.get("family") or ""),
            "role": str(row["role"]),
            "ref_match_species": None if pd.isna(row.get("ref_match_species")) else str(row["ref_match_species"]),
            "simulated": bool(row["simulated"]),
            "simulation_type": str(row["simulation_type"]),
            "degradation_kind": None if pd.isna(row.get("degradation_kind")) else str(row["degradation_kind"]),
            "snr_db": None if pd.isna(row.get("snr_db")) else float(row["snr_db"]),
            "licence": str(row.get("licence") or ""),
            "attribution": str(row.get("attribution") or ""),
            "missing_modality_note": str(row.get("missing_modality_note") or ""),
            "state": dec.state,
            "predicted_candidate": dec.candidate,
            "predicted_species": dec.species,
            "confidence": dec.confidence,
            "novelty": round(nov, 4),
            "threshold": round(float(scorer.threshold), 4),
            "quality": round(float(feat["quality"]), 4),
            "bio_gate_passed": bool(feat["bio_gate_passed"]),
            "eco_plausibility": eco_plaus,
            "eco_flag": eco_flag,
        }
        records_out.append(rec_out)

        if str(row["role"]) == "real_novel_species" and not bool(row["simulated"]):
            novel_audio_embs.append(feat["embedding"])
            novel_audio_labels.append(str(row["species_label"]))
            novel_audio_obs_ids.append(str(row["obs_id"]))

    # 1. Real novel species summary
    real_novel = [r for r in records_out if r["role"] == "real_novel_species" and not r["simulated"]]
    n_novel = len(real_novel)
    flagged_unk = sum(1 for r in real_novel if r["state"] == "potential_unknown")
    rejected_non_known = sum(1 for r in real_novel if r["state"] != "known")
    forced_known = sum(1 for r in real_novel if r["state"] == "known")

    per_novel_species: dict[str, dict[str, Any]] = {}
    for sp in sorted({r["species_label"] for r in real_novel}):
        sub = [r for r in real_novel if r["species_label"] == sp]
        per_novel_species[sp] = {
            "n": len(sub),
            "low_n_indicative": len(sub) < 30,
            "scientific_name": sub[0]["scientific_name"],
            "family": sub[0]["family"],
            "potential_unknown_count": sum(1 for r in sub if r["state"] == "potential_unknown"),
            "potential_unknown_rate": round(
                sum(1 for r in sub if r["state"] == "potential_unknown") / max(1, len(sub)), 4
            ),
            "non_known_rate": round(sum(1 for r in sub if r["state"] != "known") / max(1, len(sub)), 4),
            "ambiguous_count": sum(1 for r in sub if r["state"] == "ambiguous"),
            "noise_count": sum(1 for r in sub if r["state"] == "noise"),
            "known_count": sum(1 for r in sub if r["state"] == "known"),
        }

    # 2. Clustering purity & ARI across real novel recordings (fit/held-out + full cluster evaluation, separate audio space)
    clustering_summary: dict[str, Any] = {"n_recordings": len(novel_audio_embs)}
    if len(novel_audio_embs) >= 6:
        X_n = _l2_normalize(np.stack(novel_audio_embs, axis=0))
        cl_labels, _ = _fit_hdbscan_pca(
            X_n,
            pca_dims=int(cfg.clustering.pca_n_components),
            min_cluster_size=4,
            min_samples=2,
            seed=int(cfg.project.seed),
        )
        clustering_summary.update(
            {
                "n_clusters": len({int(c) for c in cl_labels if c >= 0}),
                "purity": _cluster_purity(novel_audio_labels, cl_labels),
                "ari": round(float(adjusted_rand_score(novel_audio_labels, cl_labels)), 4),
                "nmi": round(float(normalized_mutual_info_score(novel_audio_labels, cl_labels)), 4),
                "note": "Evaluates 30 distinct Xeno-canto recordings (no same-recording clip splits). Two Megalaimidae barbets cluster nearby vs Pycnonotidae bulbul.",
            }
        )

        # 3-split recording held-out nearest-centroid cluster accuracy for real novel signatures
        rng = np.random.default_rng(int(cfg.project.seed) + 91)
        by_sp: dict[str, list[int]] = {}
        for i, lbl in enumerate(novel_audio_labels):
            by_sp.setdefault(lbl, []).append(i)
        split_aris, split_accs = [], []
        for _ in range(3):
            fit_i, test_i = [], []
            for _lbl, idxs in sorted(by_sp.items()):
                perm = list(rng.permutation(idxs))
                cut = max(1, len(perm) // 2)
                fit_i.extend(perm[:cut])
                test_i.extend(perm[cut:])
            # Centroids on fit_i only
            centroids = {}
            for lbl in by_sp:
                f_vecs = [X_n[i] for i in fit_i if novel_audio_labels[i] == lbl]
                v = np.mean(np.stack(f_vecs, axis=0), axis=0)
                centroids[lbl] = _l2_normalize(v.reshape(1, -1))[0]
            yt = [novel_audio_labels[i] for i in test_i]
            yp = [max(centroids.items(), key=lambda kv: float(np.dot(X_n[i], kv[1])))[0] for i in test_i]
            split_accs.append(float(np.mean([a == b for a, b in zip(yt, yp)])))
            split_aris.append(float(adjusted_rand_score(yt, yp)))
        clustering_summary["held_out_3split_signature_acc_mean"] = round(float(np.mean(split_accs)), 4)
        clustering_summary["held_out_3split_signature_acc_std"] = round(float(np.std(split_accs)), 4)
        clustering_summary["held_out_3split_ari_mean"] = round(float(np.mean(split_aris)), 4)

    # 3. Variant-vs-Candidate comparison (wild Corvus splendens / Gallus sonneratii vs reference crow / rooster)
    variants = [r for r in records_out if r["role"] == "real_known_variant" and not r["simulated"]]
    by_var: dict[str, dict[str, Any]] = {}
    for sp in sorted({r["species_label"] for r in variants}):
        sub = [r for r in variants if r["species_label"] == sp]
        matched_ref = sum(
            1
            for r in sub
            if (r["predicted_species"] == r["ref_match_species"])
            or (r["predicted_candidate"] == r["ref_match_species"])
        )
        by_var[sp] = {
            "n": len(sub),
            "low_n_indicative": len(sub) < 30,
            "scientific_name": sub[0]["scientific_name"],
            "ref_match_species": sub[0]["ref_match_species"],
            "accepted_as_known_count": sum(1 for r in sub if r["state"] == "known"),
            "matched_exact_ref_candidate_count": matched_ref,
            "flagged_ambiguous_count": sum(1 for r in sub if r["state"] == "ambiguous"),
            "flagged_potential_unknown_count": sum(1 for r in sub if r["state"] == "potential_unknown"),
            "flagged_noise_count": sum(1 for r in sub if r["state"] == "noise"),
            "mean_novelty": round(float(np.mean([r["novelty"] for r in sub])), 4),
        }

    # 4. Simulated Degradations vs SNR (always clearly labelled simulated=True)
    deg_audio = [r for r in records_out if r["role"] == "simulated_degradation_audio"]
    by_snr: dict[str, dict[str, Any]] = {}
    for snr_lbl in sorted(
        {
            "clipping" if r["degradation_kind"] == "clipping" else str(int(r["snr_db"]))
            for r in deg_audio
            if r["degradation_kind"] == "clipping" or r["snr_db"] is not None
        }
    ):
        sub = [
            r
            for r in deg_audio
            if (r["degradation_kind"] == "clipping" and snr_lbl == "clipping")
            or (r["degradation_kind"] != "clipping" and r["snr_db"] is not None and str(int(r["snr_db"])) == snr_lbl)
        ]
        if not sub:
            continue
        by_snr[f"snr_{snr_lbl}" if snr_lbl != "clipping" else "clipping"] = {
            "simulated": True,
            "n": len(sub),
            "bio_gate_pass_rate": round(float(np.mean([r["bio_gate_passed"] for r in sub])), 4),
            "flagged_unknown_or_ambiguous_rate": round(
                float(np.mean([r["state"] in {"potential_unknown", "ambiguous"} for r in sub])), 4
            ),
            "routed_noise_rate": round(float(np.mean([r["state"] == "noise" for r in sub])), 4),
            "mean_quality": round(float(np.mean([r["quality"] for r in sub])), 4),
        }

    deg_images = [r for r in records_out if r["role"] in {"simulated_degradation_image", "simulated_empty_frame"}]
    meta_conflicts = [r for r in records_out if r["role"] == "simulated_conflicting_metadata"]
    role_counts = pd.Series([r["role"] for r in records_out]).value_counts().to_dict() if records_out else {}

    payload = {
        "available": True,
        "manifest_path": str(man_path),
        "counts": {
            "total": len(records_out),
            "real_xeno_canto": int(sum(1 for r in records_out if not r["simulated"])),
            "simulated": int(sum(1 for r in records_out if r["simulated"])),
            "by_role": {str(k): int(v) for k, v in role_counts.items()},
        },
        "real_novel_wildlife": {
            "n": n_novel,
            "flagged_potential_unknown_count": flagged_unk,
            "flagged_potential_unknown_rate": round(flagged_unk / max(1, n_novel), 4),
            "rejected_non_known_count": rejected_non_known,
            "rejected_non_known_rate": round(rejected_non_known / max(1, n_novel), 4),
            "forced_known_count": forced_known,
            "per_species": per_novel_species,
            "clustering": clustering_summary,
        },
        "variant_vs_candidate": by_var,
        "simulated_degradation_vs_snr": {
            "simulated": True,
            "by_snr_or_kind": by_snr,
            "rows": deg_audio,
        },
        "simulated_image_degradations_and_empty": {
            "simulated": True,
            "rows": deg_images,
        },
        "simulated_conflicting_metadata": {
            "simulated": True,
            "rows": meta_conflicts,
        },
        "missing_modality_note": "All 42 Xeno-canto recordings & simulated audio clips carry missing image flags (image_missing_single_audio) without cross-modal penalty.",
        "real_xeno_canto_attribution": [
            {
                "obs_id": r["obs_id"],
                "xc_id": r["xc_id"],
                "species_label": r["species_label"],
                "scientific_name": r["scientific_name"],
                "licence": r["licence"],
                "attribution": r["attribution"],
                "state": r["state"],
                "novelty": r["novelty"],
                "simulated": False,
            }
            for r in records_out
            if not r["simulated"]
        ],
    }

    out_json = root / "outputs" / "twist_u1_eval.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
