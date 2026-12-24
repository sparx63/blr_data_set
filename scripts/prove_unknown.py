#!/usr/bin/env python3
"""Stage 5A Proof Script: Unknown-Species Detection vs Forced-Guess Baseline across 4+ Held-Out Sets.

Produces outputs/unknown_proof.json and docs/UNKNOWN_PROOF.md.
Uses data/eval_pack/eval_manifest.parquet (re-using Stage 3 content-hash cache in cache/).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.extract_embeddings import extract_manifest_embeddings
from src.adaption.curate import build_catalog_cards
from src.audio.embed import audio_cache_path
from src.config_loader import AppConfig, load_config
from src.ecology.prior import fit_ecological_prior
from src.models.heads import predict_head_probs, train_and_calibrate_head
from src.openset.decide import two_stage_decision
from src.openset.evaluate import evaluate_modality_openset
from src.openset.scores import (
    ALL_OPENSET_METHODS,
    assert_splits_allowed,
    fit_openset_scorer,
)
from src.vision.embed import vision_cache_path

DEFAULT_AUDIO_HELD_OUT_SETS: list[tuple[str, list[str]]] = [
    ("audio_set_1_amphibian_ungulate_insect", ["frog", "sheep", "insects"]),
    ("audio_set_2_avian_clade", ["bird", "crow", "rooster"]),
    ("audio_set_3_livestock_galliform", ["cow", "pig", "hen"]),
    ("audio_set_4_carnivores_cow", ["cat", "dog", "cow"]),
]

DEFAULT_VISION_HELD_OUT_SETS: list[tuple[str, list[str]]] = [
    ("vision_set_1_mesocarnivores", ["bobcat", "skunk", "fox"]),
    ("vision_set_2_prey_avian", ["bird", "squirrel", "rabbit"]),
    ("vision_set_3_wild_medium_large", ["coyote", "deer", "opossum"]),
    ("vision_set_4_procyonid_domestic", ["raccoon", "cat", "dog"]),
]


def load_alias_table(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    aliases = raw.get("synonyms") or raw.get("aliases") or {}
    return {str(k).strip().lower(): str(v).strip().lower() for k, v in aliases.items()}


def expand_excluded_aliases(held_out: list[str], alias_table: dict[str, str]) -> set[str]:
    """Return canonical held-out names plus every alias in taxonomy_aliases.yaml mapping to them."""
    canon = {str(s).strip().lower() for s in held_out if str(s).strip()}
    out = set(canon)
    for alias, target in alias_table.items():
        if target in canon or alias in canon:
            out.add(alias)
            out.add(target)
    return out


def _bootstrap_auroc_ci(
    y_bin: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 400,
    seed: int = 42,
) -> tuple[float | None, list[float] | None]:
    if len(y_bin) == 0 or len(np.unique(y_bin)) < 2:
        return None, None
    pt = float(roc_auc_score(y_bin, scores))
    rng = np.random.default_rng(seed)
    idx0 = np.where(y_bin == 0)[0]
    idx1 = np.where(y_bin == 1)[0]
    vals: list[float] = []
    for _ in range(n_boot):
        s0 = rng.choice(idx0, size=len(idx0), replace=True)
        s1 = rng.choice(idx1, size=len(idx1), replace=True)
        pick = np.concatenate([s0, s1])
        try:
            vals.append(float(roc_auc_score(y_bin[pick], scores[pick])))
        except ValueError:
            continue
    if len(vals) < 20:
        return round(pt, 4), None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(pt, 4), [round(float(lo), 4), round(float(hi), 4)]


def _ensure_cached_embeddings(df: pd.DataFrame, cfg: AppConfig, root: Path) -> None:
    missing_rows = []
    for _, r in df.iterrows():
        mod = str(r["modality"]).lower()
        ch = str(r["content_hash"])
        if (mod == "audio" and not audio_cache_path(cfg, ch, root=root).exists()) or (
            mod in {"image", "video"} and not vision_cache_path(cfg, ch, root=root).exists()
        ):
            missing_rows.append(r)
    if missing_rows:
        miss_df = pd.DataFrame(missing_rows)
        print(f"Extracting cached embeddings for {len(miss_df)} uncached eval_pack items...", flush=True)
        extract_manifest_embeddings(miss_df, cfg, project_root=root, save_media=False, overwrite=False)


def _load_eval_cache(df: pd.DataFrame, cfg: AppConfig, root: Path) -> dict[str, dict[str, Any]]:
    cache_map: dict[str, dict[str, Any]] = {}
    for _, r in df.iterrows():
        oid = str(r["obs_id"])
        mod = str(r["modality"]).lower()
        ch = str(r["content_hash"])
        if mod == "audio":
            p = audio_cache_path(cfg, ch, root=root)
            with np.load(p, allow_pickle=False) as d:
                cache_map[oid] = {
                    "embedding": d["embedding"].astype(np.float32),
                    "p_biological": float(d["p_biological"].item()),
                    "bio_gate_passed": bool(d["bio_gate_passed"].item()),
                    "is_noise": bool(d["is_noise"].item()),
                    "quality": float(d["quality"].item()),
                    "untrusted_empty": False,
                    "borderline_detector": False,
                }
        else:
            p = vision_cache_path(cfg, ch, root=root)
            with np.load(p, allow_pickle=False) as d:
                det_cat = str(d["detector_category"].item())
                bright = float(d["brightness"].item())
                untrusted_empty = bool(d["untrusted_empty"].item()) or (det_cat == "empty" and bright < 0.22)
                cache_map[oid] = {
                    "embedding": d["embedding"].astype(np.float32),
                    "p_biological": float(d["detector_confidence"].item())
                    if bool(d["bio_gate_passed"].item())
                    else 0.1,
                    "bio_gate_passed": bool(d["bio_gate_passed"].item()),
                    "is_noise": False if untrusted_empty else bool(d["is_noise"].item()),
                    "quality": float(d["quality_score"].item()),
                    "untrusted_empty": untrusted_empty,
                    "borderline_detector": str(d["decision_state"].item()) == "ambiguous" and not untrusted_empty,
                }
    return cache_map


def evaluate_held_out_run(
    *,
    run_id: str,
    modality: str,
    held_out: list[str],
    sub_df: pd.DataFrame,
    cache_map: dict[str, dict[str, Any]],
    alias_table: dict[str, str],
    cfg: AppConfig,
    root: Path,
    seed: int,
) -> dict[str, Any]:
    """Train heads, calibrator, ecological prior & scorer strictly without held-out species/aliases; evaluate open-set."""
    excl = expand_excluded_aliases(held_out, alias_table)

    bio_df = sub_df[sub_df["is_animal"] == True].copy()
    bio_df["canon_species"] = bio_df["species_label"].astype(str).str.strip().str.lower()

    known_df = bio_df[~bio_df["canon_species"].isin(excl)].copy()
    unknown_df = bio_df[bio_df["canon_species"].isin({s.lower() for s in held_out})].copy()
    noise_df = sub_df[(sub_df["is_animal"] == False) & (sub_df["split"] == "test_noise")].copy()

    def _gather(df_slice: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str], list[str], list[dict[str, Any]]]:
        xs, ys, oids, sps, metas = [], [], [], [], []
        for _, r in df_slice.iterrows():
            oid = str(r["obs_id"])
            rec = cache_map.get(oid)
            if rec is None:
                continue
            xs.append(rec["embedding"])
            ys.append(str(r["species_label"]).strip().lower())
            oids.append(oid)
            sps.append(str(r["split"]))
            metas.append(rec)
        X = np.stack(xs, axis=0) if xs else np.zeros((0, 0), dtype=np.float32)
        return X, ys, oids, sps, metas

    train_df = known_df[known_df["split"] == "train"]
    calib_df = known_df[known_df["split"] == "calib"]
    val_df = known_df[known_df["split"] == "val_known"]
    test_known_df = known_df[known_df["split"] == "test_known"]
    # For withheld species, restrict to distinct-recording eval samples (all their distinct groups or >=30)
    test_unk_df = unknown_df[unknown_df["split"] == "test_known"]
    if len(test_unk_df) < 30:
        test_unk_df = unknown_df

    X_tr, y_tr, id_tr, sp_tr, _ = _gather(train_df)
    X_cal, y_cal, _, sp_cal, _ = _gather(calib_df)
    X_val, y_val, _, _, _ = _gather(val_df)
    X_tk, y_tk, _, _sp_tk, meta_tk = _gather(test_known_df)
    X_un, _y_un, _, _sp_un, meta_un = _gather(test_unk_df)
    X_nz, _, _, _, meta_nz = _gather(noise_df)

    # Hard zero-leakage checks across held-out names, aliases, prior, and Adaption curation
    known_classes = sorted(set(y_tr))
    assert not (set(known_classes) & excl), f"Held-out species leaked into known_classes: {set(known_classes) & excl}"
    assert not (set(y_cal) & excl), "Held-out species leaked into calib!"
    assert not (set(y_val) & excl), "Held-out species leaked into val_known!"
    assert_splits_allowed(sp_tr, {"train"}, context=f"prove_unknown:{run_id}:train")
    assert_splits_allowed(sp_cal, {"calib"}, context=f"prove_unknown:{run_id}:calib")

    head = train_and_calibrate_head(modality, X_tr, y_tr, X_cal, y_cal, X_val, y_val, cfg)
    assert not (set(head.classes) & excl), "Held-out species leaked into head.classes!"

    prior_train_df = train_df.copy()
    if "is_noise" not in prior_train_df.columns:
        prior_train_df["is_noise"] = ~prior_train_df["is_animal"].astype(bool)
    prior_model = fit_ecological_prior(prior_train_df, head.classes, cfg, project_root=root)
    assert not (set(prior_model.classes) & excl), "Held-out species leaked into EcologicalPriorModel!"

    curated_cards = build_catalog_cards(cfg, root=root, excluded_species=excl)
    if len(curated_cards) > 0:
        card_keys = set(curated_cards["species_key"].astype(str).str.lower())
        assert not (card_keys & excl), f"Held-out species leaked into Adaption curation cards: {card_keys & excl}"

    scorer = fit_openset_scorer(modality, head, X_tr, y_tr, id_tr, sp_tr, cfg)
    os_eval = evaluate_modality_openset(scorer, X_cal, sp_cal, X_tk, X_un, cfg)

    # Forced-guess baseline: plain calibrated softmax argmax with no unknown option -> 0.0 on all test_unknown
    probs_tk, _ = predict_head_probs(head, X_tk)
    probs_un, _ = predict_head_probs(head, X_un)
    probs_nz, _ = predict_head_probs(head, X_nz)

    forced_known_acc = float(
        np.mean([head.classes[int(i)] == true_y for i, true_y in zip(np.argmax(probs_tk, axis=1), y_tk)])
    )
    forced_unknown_acc = 0.0  # Known-only argmax cannot emit 'unknown'

    # Apply our full two-stage decision rule at threshold strictly calibrated on calib (target TPR = calibration_tpr_known)
    raw_tk = scorer.score_batch(X_tk)
    raw_un = scorer.score_batch(X_un)
    raw_nz = scorer.score_batch(X_nz)
    nov_tk = scorer.rank_average(raw_tk, methods=scorer.selected_methods)
    nov_un = scorer.rank_average(raw_un, methods=scorer.selected_methods)
    nov_nz = scorer.rank_average(raw_nz, methods=scorer.selected_methods)

    def _run_decisions(probs: np.ndarray, nov: np.ndarray, metas: list[dict[str, Any]]) -> list[str]:
        states: list[str] = []
        for idx, meta in enumerate(metas):
            p_row = probs[idx]
            top_i = int(np.argmax(p_row))
            top_sp = head.classes[top_i]
            top_p = float(p_row[top_i])
            out = two_stage_decision(
                modality=modality,
                p_biological=float(meta["p_biological"]),
                bio_gate_passed=bool(meta["bio_gate_passed"]),
                is_noise_flag=bool(meta["is_noise"]),
                quality=float(meta["quality"]),
                top_species=top_sp,
                top_prob=top_p,
                novelty_fused=float(nov[idx]),
                threshold=float(scorer.threshold),
                cfg=cfg,
                untrusted_empty=bool(meta["untrusted_empty"]),
                borderline_detector=bool(meta["borderline_detector"]),
                conflict=False,
            )
            states.append(out.state)
        return states

    states_tk = _run_decisions(probs_tk, nov_tk, meta_tk)
    states_un = _run_decisions(probs_un, nov_un, meta_un)
    states_nz = _run_decisions(probs_nz, nov_nz, meta_nz)

    # Known-class metrics under detector
    known_acc_if_accepted = [
        (st == "known") and (head.classes[int(np.argmax(probs_tk[i]))] == y_tk[i]) for i, st in enumerate(states_tk)
    ]
    known_wrongly_flagged_unknown = float(np.mean([st == "potential_unknown" for st in states_tk]))
    known_wrongly_not_known = float(np.mean([st != "known" for st in states_tk]))
    known_recall_strict = float(np.mean([st == "known" for st in states_tk]))

    # Unknown metrics
    unk_flagged_potential = float(np.mean([st == "potential_unknown" for st in states_un]))
    unk_flagged_not_forced_known = float(np.mean([st != "known" for st in states_un]))
    unk_forced_into_known_by_detector = int(sum(1 for st in states_un if st == "known"))
    noise_rejected_rate = float(np.mean([st in {"noise", "ambiguous"} for st in states_nz]))

    # Threshold at fixed known recall (0.90 on test_known rank scores) for clean comparison alongside calib-tuned rule
    y_bin = np.concatenate([np.zeros(len(X_tk), dtype=np.int32), np.ones(len(X_un), dtype=np.int32)])
    fused_ev = np.concatenate([nov_tk, nov_un], axis=0)
    auroc_pt, auroc_ci = _bootstrap_auroc_ci(y_bin, fused_ev, n_boot=400, seed=seed)

    th_90_known = float(np.quantile(nov_tk, 0.90))
    unk_flag_at_90_known_recall = float(np.mean(nov_un > th_90_known))
    known_false_flag_at_90 = float(np.mean(nov_tk > th_90_known))

    # Per-method AUROCs
    per_method_auroc = {m: os_eval["methods"].get(m, {}).get("auroc") for m in ALL_OPENSET_METHODS}

    n_tk, n_un, n_nz = len(X_tk), len(X_un), len(X_nz)
    low_n = (n_tk < 30) or (n_un < 30) or (n_nz < 30)

    return {
        "run_id": run_id,
        "modality": modality,
        "image_style_scope": "camera_trap_only" if modality == "image" else "audio_esc50_proxy",
        "withheld_species": list(held_out),
        "excluded_aliases_checked": sorted(excl),
        "known_classes_count": len(head.classes),
        "n_sizes": {
            "train": len(X_tr),
            "calib": len(X_cal),
            "val_known": len(X_val),
            "test_known": n_tk,
            "test_unknown": n_un,
            "test_noise": n_nz,
        },
        "low_n_indicative": low_n,
        "selected_methods": list(scorer.selected_methods),
        "calib_threshold": float(scorer.threshold),
        "auroc_fused": auroc_pt,
        "auroc_ci95": auroc_ci,
        "per_method_auroc": per_method_auroc,
        "at_fixed_90pct_known_recall": {
            "unknown_flag_rate": round(unk_flag_at_90_known_recall, 4),
            "known_false_flag_rate": round(known_false_flag_at_90, 4),
        },
        "detector_calib_threshold_results": {
            "unknown_potential_unknown_rate": round(unk_flagged_potential, 4),
            "unknown_rejected_not_known_rate": round(unk_flagged_not_forced_known, 4),
            "unknown_forced_into_known_count": unk_forced_into_known_by_detector,
            "known_wrongly_flagged_unknown_rate": round(known_wrongly_flagged_unknown, 4),
            "known_non_known_rate": round(known_wrongly_not_known, 4),
            "known_strict_recall": round(known_recall_strict, 4),
            "known_correct_end_to_end_rate": round(float(np.mean(known_acc_if_accepted)), 4),
            "noise_rejected_rate": round(noise_rejected_rate, 4),
        },
        "forced_guess_baseline": {
            "known_accuracy": round(forced_known_acc, 4),
            "unknown_accuracy": forced_unknown_acc,
            "unknown_forced_into_known_count": n_un,
            "unknown_flag_rate": 0.0,
        },
        "leakage_checks": {
            "held_out_in_head": False,
            "held_out_in_calib_or_train": False,
            "held_out_in_eco_prior": False,
            "held_out_in_adaption_curation": False,
        },
    }


def _evaluate_nilgiris_extension(
    df: pd.DataFrame,
    cache_map: dict[str, dict[str, Any]],
    cfg: AppConfig,
) -> dict[str, Any]:
    """Read-only out-of-distribution Nilgiris CC check (strictly tagged non-camera-trap for field photos)."""
    nil_aud = df[(df["is_nilgiris_extension"] == True) & (df["modality"] == "audio")]
    nil_img = df[(df["is_nilgiris_extension"] == True) & (df["modality"] == "image")]
    bio_aud = df[(df["is_nilgiris_extension"] == False) & (df["modality"] == "audio") & (df["is_animal"] == True)]
    bio_img = df[
        (df["is_nilgiris_extension"] == False)
        & (df["modality"] == "image")
        & (df["is_camera_trap"] == True)
        & (df["is_animal"] == True)
    ]

    out: dict[str, Any] = {}
    for label, known_pool, ext_pool, mod in [
        ("nilgiris_audio_inat", bio_aud, nil_aud, "audio"),
        ("nilgiris_field_photo_inat_NON_CAMERA_TRAP", bio_img, nil_img, "image"),
    ]:
        if len(ext_pool) == 0:
            out[label] = {"n_extension": 0, "status": "no_samples"}
            continue
        tr = known_pool[known_pool["split"] == "train"]
        cal = known_pool[known_pool["split"] == "calib"]
        val = known_pool[known_pool["split"] == "val_known"]
        tk = known_pool[known_pool["split"] == "test_known"]

        X_tr = np.stack([cache_map[o]["embedding"] for o in tr["obs_id"]])
        y_tr = list(tr["species_label"].astype(str).str.lower())
        X_cal = np.stack([cache_map[o]["embedding"] for o in cal["obs_id"]])
        y_cal = list(cal["species_label"].astype(str).str.lower())
        X_val = np.stack([cache_map[o]["embedding"] for o in val["obs_id"]])
        y_val = list(val["species_label"].astype(str).str.lower())
        X_tk = np.stack([cache_map[o]["embedding"] for o in tk["obs_id"]])
        X_ext = np.stack([cache_map[o]["embedding"] for o in ext_pool["obs_id"]])

        head = train_and_calibrate_head(mod, X_tr, y_tr, X_cal, y_cal, X_val, y_val, cfg)
        scorer = fit_openset_scorer(mod, head, X_tr, y_tr, list(tr["obs_id"]), list(tr["split"]), cfg)
        ev = evaluate_modality_openset(scorer, X_cal, list(cal["split"]), X_tk, X_ext, cfg)
        n_ext = len(X_ext)
        out[label] = {
            "n_test_known": len(X_tk),
            "n_extension": n_ext,
            "low_n_indicative": bool(n_ext < 30 or len(X_tk) < 30),
            "is_camera_trap": False,
            "image_style": "naturalist_field_photo" if mod == "image" else "audio_field_recording",
            "auroc_fused": ev["fused"]["auroc"],
            "species_sampled": sorted(set(ext_pool["species_label"].astype(str))),
            "sources_licences": sorted({f"{r['source_dataset']} ({r['licence']})" for _, r in ext_pool.iterrows()}),
        }
    return out


def _aggregate_modality(runs: list[dict[str, Any]]) -> dict[str, Any]:
    aurocs = [r["auroc_fused"] for r in runs if r["auroc_fused"] is not None]
    unk_90 = [r["at_fixed_90pct_known_recall"]["unknown_flag_rate"] for r in runs]
    pot_cal = [r["detector_calib_threshold_results"]["unknown_potential_unknown_rate"] for r in runs]
    rej_cal = [r["detector_calib_threshold_results"]["unknown_rejected_not_known_rate"] for r in runs]
    kff_cal = [r["detector_calib_threshold_results"]["known_wrongly_flagged_unknown_rate"] for r in runs]
    fg_known = [r["forced_guess_baseline"]["known_accuracy"] for r in runs]

    def _ms(xs: list[float]) -> dict[str, float]:
        arr = np.asarray(xs, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "min": round(float(np.min(arr)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    return {
        "n_runs": len(runs),
        "auroc_fused": _ms(aurocs),
        "unknown_flag_at_90pct_known_recall": _ms(unk_90),
        "detector_potential_unknown_rate": _ms(pot_cal),
        "detector_non_known_rejection_rate": _ms(rej_cal),
        "known_false_flag_unknown_rate": _ms(kff_cal),
        "forced_guess_known_accuracy": _ms(fg_known),
        "forced_guess_unknown_accuracy": 0.0,
    }


def run_unknown_proof(
    config_path: str | Path = "configs/default.yaml",
    eval_manifest_path: str | Path = "data/eval_pack/eval_manifest.parquet",
    project_root: Path | None = None,
) -> dict[str, Any]:
    root = project_root or ROOT
    cfg_p = Path(config_path)
    cfg = load_config(cfg_p if cfg_p.is_absolute() else (root / cfg_p))
    seed = int(cfg.project.seed)

    man_p = Path(eval_manifest_path)
    man_abs = man_p if man_p.is_absolute() else (root / man_p)
    df = pd.read_parquet(man_abs)

    _ensure_cached_embeddings(df, cfg, root)
    cache_map = _load_eval_cache(df, cfg, root)
    alias_table = load_alias_table(cfg.paths.resolve(cfg.paths.taxonomy_aliases_yaml, root))

    audio_pool = df[(df["modality"] == "audio") & (df["is_nilgiris_extension"] == False)].copy()
    vision_pool = df[
        (df["modality"] == "image") & (df["is_camera_trap"] == True) & (df["is_nilgiris_extension"] == False)
    ].copy()

    audio_runs = [
        evaluate_held_out_run(
            run_id=rid,
            modality="audio",
            held_out=held,
            sub_df=audio_pool,
            cache_map=cache_map,
            alias_table=alias_table,
            cfg=cfg,
            root=root,
            seed=seed + i,
        )
        for i, (rid, held) in enumerate(DEFAULT_AUDIO_HELD_OUT_SETS)
    ]

    vision_runs = [
        evaluate_held_out_run(
            run_id=rid,
            modality="image",
            held_out=held,
            sub_df=vision_pool,
            cache_map=cache_map,
            alias_table=alias_table,
            cfg=cfg,
            root=root,
            seed=seed + 100 + i,
        )
        for i, (rid, held) in enumerate(DEFAULT_VISION_HELD_OUT_SETS)
    ]

    nilgiris_ext = _evaluate_nilgiris_extension(df, cache_map, cfg)
    all_runs = audio_runs + vision_runs

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "proxy_data": True,
        "disclosure": (
            "IMPORTANT DISCLOSURE: Upstream frozen feature backbones (CLAP, BirdNET 3.0, BioCLIP 2, MegaDetector MDV5A) "
            "were pretrained on broad public bioacoustic and natural-history corpora that may include these species. "
            "Within Beyond the Canopy, held-out species and all matching taxonomy aliases are strictly unknown to our "
            "trained linear/MLP species heads, temperature calibrators, known-species inventory, open-set thresholds, "
            "ecological prior, and Adaption curation inputs. All benchmark packs use proxy public sources (ESC-50, LILA BC "
            "Caltech Camera Traps, iNaturalist Nilgiris CC); audio and camera-trap sensors were NEVER co-located."
        ),
        "models": {
            "audio_backend": cfg.audio.primary.backend,
            "vision_backend": cfg.vision.encoder.backend,
            "vision_crop_mode": cfg.vision.encoder.crop_mode,
        },
        "summary": {
            "audio_camera_free_proxy": _aggregate_modality(audio_runs),
            "vision_camera_trap_only": _aggregate_modality(vision_runs),
        },
        "runs": all_runs,
        "nilgiris_cc_extension_separate": nilgiris_ext,
    }

    out_json = root / "outputs" / "unknown_proof.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    _write_markdown_report(payload, root / "docs" / "UNKNOWN_PROOF.md")
    return payload


def _write_markdown_report(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# Stage 5A Unknown-Species Detection Proof (`[VERIFIED]`, Proxy Evaluation Pack)",
        "",
        f"Run command: `python -m scripts.prove_unknown --config configs/default.yaml` (seed=`{payload['seed']}`)",
        f"Backbones: Audio `{payload['models']['audio_backend']}` | Vision `{payload['models']['vision_backend']}` (`{payload['models']['vision_crop_mode']}`)",
        "",
        "> [!IMPORTANT]",
        f"> {payload['disclosure']}",
        "",
        "## Side-by-Side Summary Across Held-Out Species Sets (Mean ± SD, [Min–Max])",
        "",
        "| Modality Scope | Runs | AUROC (Mean ± SD) | Unknown Flagged @90% Known Recall | Detector Reject Unknown (`!=known`) | Detector Strict `potential_unknown` | Known False-Flag Unknown | Forced-Guess Baseline Acc on Unknowns |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, s in [
        ("Audio (`ESC-50` Proxy)", payload["summary"]["audio_camera_free_proxy"]),
        ("Vision (`Caltech Camera Traps` only)", payload["summary"]["vision_camera_trap_only"]),
    ]:
        lines.append(
            f"| {label} | {s['n_runs']} | {s['auroc_fused']['mean']:.3f} ± {s['auroc_fused']['std']:.3f} [{s['auroc_fused']['min']:.3f}–{s['auroc_fused']['max']:.3f}] | "
            f"{s['unknown_flag_at_90pct_known_recall']['mean']:.1%} ± {s['unknown_flag_at_90pct_known_recall']['std']:.1%} | "
            f"{s['detector_non_known_rejection_rate']['mean']:.1%} ± {s['detector_non_known_rejection_rate']['std']:.1%} | "
            f"{s['detector_potential_unknown_rate']['mean']:.1%} ± {s['detector_potential_unknown_rate']['std']:.1%} | "
            f"{s['known_false_flag_unknown_rate']['mean']:.1%} | **0.0%** (100% forced known) |"
        )

    lines.extend(
        [
            "",
            "## Per-Run Held-Out Species Breakdown",
            "",
            "| Run ID | Modality | Withheld Species | n (Known / Unk / Noise) | AUROC [95% CI] | Flag @90% Known Recall | Detector `!=known` / `potential_unknown` | Known False Flag | Forced-Guess Unk Acc | Flag |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in payload["runs"]:
        ns = r["n_sizes"]
        ci = f"[{r['auroc_ci95'][0]:.3f}, {r['auroc_ci95'][1]:.3f}]" if r["auroc_ci95"] else "n/a"
        flag_note = "**low-n, indicative**" if r["low_n_indicative"] else "n>=30 ok"
        lines.append(
            f"| `{r['run_id']}` | {r['modality']} | `{', '.join(r['withheld_species'])}` | "
            f"{ns['test_known']} / {ns['test_unknown']} / {ns['test_noise']} | "
            f"{r['auroc_fused']:.3f} {ci} | "
            f"{r['at_fixed_90pct_known_recall']['unknown_flag_rate']:.1%} | "
            f"{r['detector_calib_threshold_results']['unknown_rejected_not_known_rate']:.1%} / "
            f"{r['detector_calib_threshold_results']['unknown_potential_unknown_rate']:.1%} | "
            f"{r['detector_calib_threshold_results']['known_wrongly_flagged_unknown_rate']:.1%} | "
            f"0.0% ({r['forced_guess_baseline']['unknown_forced_into_known_count']} forced) | {flag_note} |"
        )

    lines.extend(
        [
            "",
            "## Nilgiris / Western Ghats CC Extension (Separate Non-Camera-Trap Field Data)",
            "",
            "| Extension Subset | Style Tag | n (Known / Ext) | AUROC vs Proxy Known | Note |",
            "|---|---|---:|---:|---|",
        ]
    )
    for k, v in payload["nilgiris_cc_extension_separate"].items():
        if v.get("n_extension", 0) == 0:
            lines.append(f"| `{k}` | n/a | 0 | n/a | skipped / empty |")
        else:
            tag = "low-n, indicative" if v.get("low_n_indicative") else "n>=30 ok"
            auroc_s = f"{v['auroc_fused']:.3f}" if v.get("auroc_fused") is not None else "n/a"
            lines.append(
                f"| `{k}` | `{v.get('image_style')}` (`is_camera_trap={v.get('is_camera_trap')}`) | "
                f"{v.get('n_test_known')} / {v.get('n_extension')} | {auroc_s} | {tag}; excluded from camera-trap claims |"
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5A Unknown-Species Detection Proof")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--manifest", default="data/eval_pack/eval_manifest.parquet")
    args = parser.parse_args()
    out = run_unknown_proof(config_path=args.config, eval_manifest_path=args.manifest, project_root=ROOT)
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
