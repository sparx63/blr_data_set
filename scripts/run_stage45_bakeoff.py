#!/usr/bin/env python3
"""Stage 4.5 Diagnose & Bake-Off: identical-split comparison across Audio & Vision embedders with 95% CIs."""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import librosa
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio.embed import audio_cache_path
from src.audio.gate import calibrate_audio_gate_threshold, compute_biological_score
from src.audio.windows import load_mono_audio
from src.config_loader import AppConfig, load_config
from src.fusion.fuse import fuse_observation_group
from src.models.heads import predict_head_probs, train_and_calibrate_head
from src.openset.evaluate import evaluate_modality_openset
from src.openset.scores import ALL_OPENSET_METHODS, fit_openset_scorer
from src.vision.embed import _load_bioclip2, _load_dinov2, vision_cache_path

_EXCLUDE = {"", "noise", "empty", "unknown", "background", "person", "vehicle", "conflict", "none", "nan"}


def _l2(v: np.ndarray) -> np.ndarray:
    a = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(a))
    return (a / max(n, 1e-8)).astype(np.float32)


def _bootstrap_ci(
    y_a: np.ndarray,
    y_b: np.ndarray,
    metric_fn: Any,
    n_boot: int = 500,
    seed: int = 42,
    stratified_by_class: bool = True,
) -> tuple[float | None, list[float] | None]:
    """Compute point estimate and 95% stratified bootstrap CI."""
    if len(y_a) == 0:
        return None, None
    pt = float(metric_fn(y_a, y_b))
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    uniq = np.unique(y_a)
    cls_idx = [np.where(y_a == c)[0] for c in uniq] if stratified_by_class else [np.arange(len(y_a))]

    for _ in range(n_boot):
        if stratified_by_class:
            sample_idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in cls_idx])
        else:
            sample_idx = rng.choice(len(y_a), size=len(y_a), replace=True)
        try:
            v = float(metric_fn(y_a[sample_idx], y_b[sample_idx]))
            if not np.isnan(v):
                vals.append(v)
        except ValueError:
            continue
    if len(vals) < 20:
        return round(pt, 4), None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(pt, 4), [round(float(lo), 4), round(float(hi), 4)]


# ---------- Embedder extractors (all cached by content_hash in cache/bakeoff/) ----------


def _extract_handcrafted_audio(wav_path: Path) -> np.ndarray:
    """Original master fallback handcrafted audio embedding (168-dim log-mel + MFCC + noise stats)."""
    y, sr, _ = load_mono_audio(wav_path, target_sr=48000)
    win_n, hop_n = 48000 * 3, int(48000 * 1.5)
    if len(y) < win_n:
        y = np.pad(y, (0, win_n - len(y)))
    wins = [y[i : i + win_n] for i in range(0, max(1, len(y) - win_n + 1), hop_n)]
    vecs = []
    for w in wins:
        mel = librosa.feature.melspectrogram(y=w, sr=sr, n_mels=64)
        logmel = librosa.power_to_db(mel)
        mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=20)
        spec = np.abs(librosa.stft(w, n_fft=1024))
        feat = np.concatenate(
            [
                logmel.mean(axis=1),
                logmel.std(axis=1),
                mfcc.mean(axis=1),
                mfcc.std(axis=1),
                [
                    float(np.sqrt(np.mean(w**2))),
                    float(librosa.feature.spectral_flatness(S=spec).mean()),
                    float(librosa.feature.spectral_centroid(S=spec, sr=sr).mean()),
                    float(librosa.feature.zero_crossing_rate(w).mean()),
                ],
            ]
        ).astype(np.float32)
        vecs.append(_l2(feat))
    return _l2(np.mean(vecs, axis=0))


def _load_or_build_audio_bakeoff(m: pd.DataFrame, cfg: AppConfig, cache_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    aud_df = m[m["modality"] == "audio"]
    out: dict[str, dict[str, np.ndarray]] = {
        "birdnet_3_0": {},
        "clap": {},
        "birdnet_plus_clap": {},
        "baseline_handcrafted": {},
    }

    # 1. BirdNET 3.0 from Stage 3 cache
    cfg_bn = cfg.model_copy(deep=True)
    cfg_bn.audio.primary.backend = "birdnet_3_0"
    for _, r in aud_df.iterrows():
        oid, ch = str(r["obs_id"]), str(r["content_hash"])
        d = np.load(audio_cache_path(cfg_bn, ch, root=ROOT), allow_pickle=False)
        out["birdnet_3_0"][oid] = _l2(d["embedding"].astype(np.float32))

    # 2. Handcrafted baseline
    hc_file = cache_dir / "audio_baseline_handcrafted.npz"
    if hc_file.exists():
        with np.load(hc_file, allow_pickle=False) as d:
            for oid in d.files:
                out["baseline_handcrafted"][oid] = d[oid].astype(np.float32)
    else:
        for _, r in aud_df.iterrows():
            oid = str(r["obs_id"])
            out["baseline_handcrafted"][oid] = _extract_handcrafted_audio(ROOT / str(r["file_path"]))
        np.savez_compressed(hc_file, **out["baseline_handcrafted"])

    # 3. CLAP (laion/clap-htsat-unfused)
    clap_file = cache_dir / "audio_clap.npz"
    if clap_file.exists():
        with np.load(clap_file, allow_pickle=False) as d:
            for oid in d.files:
                out["clap"][oid] = d[oid].astype(np.float32)
    else:
        from transformers import ClapModel, ClapProcessor

        try:
            proc = ClapProcessor.from_pretrained(cfg.audio.secondary.model_id, local_files_only=True)
            model = ClapModel.from_pretrained(cfg.audio.secondary.model_id, local_files_only=True).eval()
        except OSError:
            proc = ClapProcessor.from_pretrained(cfg.audio.secondary.model_id)
            model = ClapModel.from_pretrained(cfg.audio.secondary.model_id).eval()
        sr_c = int(cfg.audio.secondary.sample_rate)
        win_n = int(round(3.0 * sr_c))
        for _, r in aud_df.iterrows():
            oid = str(r["obs_id"])
            y, _, _ = load_mono_audio(ROOT / str(r["file_path"]), target_sr=sr_c)
            if len(y) < win_n:
                y = np.pad(y, (0, win_n - len(y)))
            wins = [y[i : i + win_n] for i in range(0, max(1, len(y) - win_n + 1), int(1.5 * sr_c))][:6]
            inp = proc(audios=wins, sampling_rate=sr_c, return_tensors="pt", padding=True)
            with torch.no_grad():
                emb = model.get_audio_features(**inp).mean(dim=0).cpu().numpy().astype(np.float32)
            out["clap"][oid] = _l2(emb)
        np.savez_compressed(clap_file, **out["clap"])
        del model, proc
        gc.collect()

    # 4. Concatenated BirdNET + CLAP
    for oid in out["birdnet_3_0"]:
        if oid in out["clap"]:
            out["birdnet_plus_clap"][oid] = _l2(np.concatenate([out["birdnet_3_0"][oid], out["clap"][oid]]))

    return out


def _three_crops(img: Image.Image) -> list[Image.Image]:
    w, h = img.size
    return [
        img,
        img.crop((0, 0, max(4, int(w * 0.7)), max(4, int(h * 0.7)))),
        img.crop((int(w * 0.3), int(h * 0.3), w, h)),
    ]


def _load_or_build_vision_bakeoff(m: pd.DataFrame, cfg: AppConfig, cache_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    vis_df = m[m["modality"] == "image"]
    out: dict[str, dict[str, np.ndarray]] = {
        "bioclip_2_crops": {},
        "bioclip_2_whole": {},
        "dinov2_small": {},
        "baseline_resnet18": {},
    }

    # 1. BioCLIP 2 crops (from Stage 3 cache; support legacy filename bioclip_2_<hash>.npz or bioclip_2_crop_<hash>.npz)
    cfg_crop = cfg.model_copy(deep=True)
    cfg_crop.vision.encoder.crop_mode = "crop"
    cfg_crop.vision.encoder.use_fast_fallback = False
    for _, r in vis_df.iterrows():
        oid, ch = str(r["obs_id"]), str(r["content_hash"])
        c_p = vision_cache_path(cfg_crop, ch, root=ROOT)
        if not c_p.exists():
            c_p = ROOT / "cache" / "vision" / f"bioclip_2_{ch}.npz"
        d = np.load(c_p, allow_pickle=False)
        out["bioclip_2_crops"][oid] = _l2(d["embedding"].astype(np.float32))

    # 2. DINOv2-small (3-crop pooling, matches master config)
    dino_file = cache_dir / "vision_dinov2_small.npz"
    if dino_file.exists():
        with np.load(dino_file, allow_pickle=False) as d:
            for oid in d.files:
                out["dinov2_small"][oid] = d[oid].astype(np.float32)
    else:
        model, proc = _load_dinov2(cfg.vision.encoder.fallback_model_id)
        for _, r in vis_df.iterrows():
            oid = str(r["obs_id"])
            with Image.open(ROOT / str(r["file_path"])) as im:
                crops = _three_crops(im.convert("RGB"))
            inp = proc(images=crops, return_tensors="pt")
            with torch.no_grad():
                hid = model(**inp).last_hidden_state[:, 0]
                hid = torch.nn.functional.normalize(hid, dim=-1).mean(0)
            out["dinov2_small"][oid] = _l2(hid.cpu().numpy().astype(np.float32))
        np.savez_compressed(dino_file, **out["dinov2_small"])
        del model, proc
        gc.collect()

    # 3. ResNet18 baseline (master fallback)
    res_file = cache_dir / "vision_baseline_resnet18.npz"
    if res_file.exists():
        with np.load(res_file, allow_pickle=False) as d:
            for oid in d.files:
                out["baseline_resnet18"][oid] = d[oid].astype(np.float32)
    else:
        from torchvision import models, transforms

        weights = models.ResNet18_Weights.DEFAULT
        net = models.resnet18(weights=weights)
        net.fc = torch.nn.Identity()
        net.eval()
        tfm = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
            ]
        )
        for _, r in vis_df.iterrows():
            oid = str(r["obs_id"])
            with Image.open(ROOT / str(r["file_path"])) as im:
                tensors = torch.stack([tfm(c) for c in _three_crops(im.convert("RGB"))])
            with torch.no_grad():
                feat = torch.nn.functional.normalize(net(tensors), dim=-1).mean(0)
            out["baseline_resnet18"][oid] = _l2(feat.cpu().numpy().astype(np.float32))
        np.savez_compressed(res_file, **out["baseline_resnet18"])
        del net
        gc.collect()

    # 4. BioCLIP 2 whole frames (uncropped!)
    bcw_file = cache_dir / "vision_bioclip_2_whole.npz"
    if bcw_file.exists():
        with np.load(bcw_file, allow_pickle=False) as d:
            for oid in d.files:
                out["bioclip_2_whole"][oid] = d[oid].astype(np.float32)
    else:
        model, preprocess = _load_bioclip2(cfg.vision.encoder.model_id)
        for _, r in vis_df.iterrows():
            oid = str(r["obs_id"])
            with Image.open(ROOT / str(r["file_path"])) as im:
                t_im = preprocess(im.convert("RGB")).unsqueeze(0)
            with torch.no_grad():
                feat = model.encode_image(t_im).squeeze(0).cpu().numpy().astype(np.float32)
            out["bioclip_2_whole"][oid] = _l2(feat)
        np.savez_compressed(bcw_file, **out["bioclip_2_whole"])
        del model
        gc.collect()

    return out


# ---------- Identical-split Bake-Off Evaluation ----------


def _evaluate_candidate(
    modality: str,
    name: str,
    emb_map: dict[str, np.ndarray],
    m: pd.DataFrame,
    cfg: AppConfig,
) -> dict[str, Any]:
    mod_set = {"audio"} if modality == "audio" else {"image"}
    held_out = {s.strip().lower() for s in cfg.data.splits.held_out_unknown_species}

    def split_xy(split: str, *, held_only: bool = False) -> tuple[np.ndarray, list[str], list[str], list[str]]:
        xs, ys, ids, sps = [], [], [], []
        sub = m[(m["split"] == split) & (m["modality"].isin(mod_set))]
        for _, r in sub.iterrows():
            oid = str(r["obs_id"])
            lbl = str(r.get("species_label") or "").strip().lower()
            is_lbl = bool(r.get("is_labelled", False))
            is_n = bool(r.get("is_noise", False))
            if oid not in emb_map or not is_lbl or is_n or lbl in _EXCLUDE:
                continue
            if held_only and lbl not in held_out:
                continue
            if not held_only and lbl in held_out:
                continue
            xs.append(emb_map[oid])
            ys.append(lbl)
            ids.append(oid)
            sps.append(str(r["split"]))
        return (np.stack(xs, axis=0) if xs else np.zeros((0, 0), dtype=np.float32)), ys, ids, sps

    X_tr, y_tr, id_tr, sp_tr = split_xy("train")
    X_cal, y_cal, _, sp_cal = split_xy("calib")
    X_val, y_val, _, _ = split_xy("val_known")
    X_tk, y_tk, _, _ = split_xy("test_known")
    X_un, _, _, _ = split_xy("test_unknown", held_only=True)

    head = train_and_calibrate_head(modality, X_tr, y_tr, X_cal, y_cal, X_val, y_val, cfg)
    probs_tk, _ = predict_head_probs(head, X_tk)
    cls_idx = {c: i for i, c in enumerate(head.classes)}
    y_tk_idx = np.array([cls_idx[y] for y in y_tk], dtype=np.int64)
    y_tk_pred = np.argmax(probs_tk, axis=1)

    acc_pt, acc_ci = _bootstrap_ci(y_tk_idx, y_tk_pred, accuracy_score, stratified_by_class=True)
    f1_pt, f1_ci = _bootstrap_ci(
        y_tk_idx,
        y_tk_pred,
        lambda a, b: f1_score(a, b, average="macro", zero_division=0),
        stratified_by_class=True,
    )

    scorer = fit_openset_scorer(modality, head, X_tr, y_tr, id_tr, sp_tr, cfg)
    os_ev = evaluate_modality_openset(scorer, X_cal, sp_cal, X_tk, X_un, cfg)

    X_ev = np.concatenate([X_tk, X_un], axis=0)
    y_bin = np.concatenate([np.zeros(len(X_tk), dtype=np.int32), np.ones(len(X_un), dtype=np.int32)])
    raw_scores = scorer.score_batch(X_ev)
    fused_scores = scorer.rank_average(raw_scores, methods=os_ev["selected_methods"])

    auroc_cis: dict[str, dict[str, Any]] = {}
    for meth in [*list(ALL_OPENSET_METHODS), "rank_avg_top2"]:
        arr = fused_scores if meth == "rank_avg_top2" else raw_scores[meth]
        pt, ci = _bootstrap_ci(y_bin, arr, roc_auc_score, stratified_by_class=True)
        auroc_cis[meth] = {"auroc": pt, "ci95": ci}

    return {
        "candidate": name,
        "modality": modality,
        "embedding_dim": int(X_tr.shape[1]),
        "head_type": head.head_type,
        "n_sizes": {
            "train": len(X_tr),
            "calib": len(X_cal),
            "val_known": len(X_val),
            "test_known": len(X_tk),
            "test_unknown": len(X_un),
        },
        "known_accuracy": acc_pt,
        "known_accuracy_ci95": acc_ci,
        "known_macro_f1": f1_pt,
        "known_macro_f1_ci95": f1_ci,
        "selected_openset_methods": os_ev["selected_methods"],
        "auroc": auroc_cis,
    }


def _evaluate_expanded_test_known_fusion(m: pd.DataFrame, cfg: AppConfig) -> dict[str, Any]:
    """Build deterministic proxy linked pairs strictly from reserved test_known files to test multimodal fusion."""
    aud_tk = m[(m["split"] == "test_known") & (m["modality"] == "audio") & (~m["is_noise"].astype(bool))]
    vis_tk = m[(m["split"] == "test_known") & (m["modality"] == "image") & (~m["is_noise"].astype(bool))]

    # Match shared species ('bird', 'cat', 'dog') from reserved test_known files cleanly.
    pairs: list[tuple[pd.Series, pd.Series, str]] = []
    for sp in ("bird", "cat", "dog"):
        a_sub = aud_tk[aud_tk["species_label"] == sp]
        v_sub = vis_tk[vis_tk["species_label"] == sp]
        k = min(len(a_sub), len(v_sub))
        for i in range(k):
            pairs.append((a_sub.iloc[i], v_sub.iloc[i], sp))

    # Also include the test_known conflict pair explicitly.
    conf_a = m[(m["link_id"] == "PAIR_conflict_dog_cat") & (m["modality"] == "audio")]
    conf_v = m[(m["link_id"] == "PAIR_conflict_dog_cat") & (m["modality"] == "image")]

    import joblib

    from src.openset.run import _build_per_row_payloads, _gather_rows, _load_cached_npz

    bundle = joblib.load(cfg.paths.resolve(cfg.models.bundle_path, root=ROOT))
    ac, vc = _load_cached_npz(m, cfg, ROOT)

    # Apply updated audio bio gate v2 with calib-tuned threshold cleanly in memory!
    cal_sub = m[(m["split"] == "calib") & (m["modality"] == "audio")]
    cal_pb, cal_in, cal_sp = [], [], []
    for _, r in cal_sub.iterrows():
        d = np.load(audio_cache_path(cfg, r["content_hash"], root=ROOT), allow_pickle=False)
        p2, _ = compute_biological_score(
            is_silent=bool(d["is_silent"]),
            is_clipped=bool(d["is_clipped"]),
            quality_score=float(d["quality"]),
            wind_burst_score=float(d["wind_burst_score"]),
            is_wind_transient=float(d["wind_burst_score"]) >= cfg.audio.preprocessing.wind_burst_threshold,
            broadband_noise_score=float(d["broadband_noise_score"]),
            bio_band_energy_ratio=0.5,
            birdnet_animal_prob=float(d["birdnet_animal_prob"]),
            birdnet_non_animal_prob=float(d["birdnet_non_animal_prob"]),
        )
        cal_pb.append(p2)
        cal_in.append(bool(r["is_noise"]))
        cal_sp.append("calib")
    th_gate = calibrate_audio_gate_threshold(np.array(cal_pb), np.array(cal_in), cal_sp)

    for _, r in m[m["modality"] == "audio"].iterrows():
        oid = str(r["obs_id"])
        d = np.load(audio_cache_path(cfg, r["content_hash"], root=ROOT), allow_pickle=False)
        p2, _ = compute_biological_score(
            is_silent=bool(d["is_silent"]),
            is_clipped=bool(d["is_clipped"]),
            quality_score=float(d["quality"]),
            wind_burst_score=float(d["wind_burst_score"]),
            is_wind_transient=float(d["wind_burst_score"]) >= cfg.audio.preprocessing.wind_burst_threshold,
            broadband_noise_score=float(d["broadband_noise_score"]),
            bio_band_energy_ratio=0.5,
            birdnet_animal_prob=float(d["birdnet_animal_prob"]),
            birdnet_non_animal_prob=float(d["birdnet_non_animal_prob"]),
        )
        ac[oid]["p_biological"] = p2
        ac[oid]["bio_gate_passed"] = bool(p2 >= th_gate)
        ac[oid]["is_noise"] = bool(p2 < cfg.gates.audio_borderline_min)

    scorers = {}
    for mod_k, mod_s, cmap in (("audio", {"audio"}, ac), ("vision", {"image"}, vc)):
        h = bundle["artifacts"][mod_k]
        X_tr, y_tr, id_tr, sp_tr = _gather_rows(m, cmap, mod_s, "train", known_classes=set(h.classes))
        X_cal, _, _, sp_cal = _gather_rows(m, cmap, mod_s, "calib", known_classes=set(h.classes))
        sc = fit_openset_scorer(mod_k, h, X_tr, y_tr, id_tr, sp_tr, cfg)
        from src.openset.scores import calibrate_openset_thresholds

        calibrate_openset_thresholds(sc, X_cal, sp_cal, cfg, selected_methods=["energy", "msp"])
        scorers[mod_k] = sc

    a_obs_map = _build_per_row_payloads(ac, scorers["audio"])
    v_obs_map = _build_per_row_payloads(vc, scorers["vision"])

    mode_stats: dict[str, Any] = {}
    for mode in ("full", "drop_audio", "drop_image"):
        ok, tot = 0, 0
        for a_r, v_r, sp in pairs:
            tot += 1
            res = fuse_observation_group(
                audio_obs=a_obs_map[a_r["obs_id"]] if mode != "drop_audio" else None,
                vision_obs=v_obs_map[v_r["obs_id"]] if mode != "drop_image" else None,
                eco_prior=None,
                site=str(a_r["site"]),
                habitat=str(a_r["habitat"]),
                elevation_m=float(a_r["elevation"]) if pd.notna(a_r["elevation"]) else None,
                timestamp=str(a_r["timestamp"]),
                cfg=cfg,
            )
            pred = res["outcome"].species or res["outcome"].candidate
            if pred == sp:
                ok += 1
        mode_stats[mode] = {"correct": ok, "total": tot, "accuracy": round(ok / tot, 4) if tot else None}

    conflict_caught = False
    if len(conf_a) and len(conf_v):
        res_c = fuse_observation_group(
            audio_obs=a_obs_map[conf_a.iloc[0]["obs_id"]],
            vision_obs=v_obs_map[conf_v.iloc[0]["obs_id"]],
            eco_prior=None,
            site="Mudumalai",
            habitat="moist_deciduous",
            elevation_m=920.0,
            timestamp="2026-06-25T10:49:00",
            cfg=cfg,
        )
        conflict_caught = bool(res_c["conflict"]) and res_c["outcome"].state == "ambiguous"

    return {
        "proxy_paired_count": len(pairs),
        "agreeing_pair_species": [sp for _, _, sp in pairs],
        "conflict_pair_caught_ambiguous": conflict_caught,
        "modes": mode_stats,
        "note": "Synthetic/proxy multimodal pairs built strictly from reserved test_known audio+image files.",
    }


def main() -> int:
    t0 = time.perf_counter()
    cfg = load_config(ROOT / "configs" / "default.yaml")
    m = pd.read_parquet(cfg.paths.resolve(cfg.paths.manifest_parquet, root=ROOT))
    cache_dir = cfg.paths.resolve(cfg.paths.cache_dir, root=ROOT) / "bakeoff"
    cache_dir.mkdir(parents=True, exist_ok=True)

    aud_embs = _load_or_build_audio_bakeoff(m, cfg, cache_dir)
    vis_embs = _load_or_build_vision_bakeoff(m, cfg, cache_dir)

    audio_results = [_evaluate_candidate("audio", name, emap, m, cfg) for name, emap in aud_embs.items()]
    vision_results = [_evaluate_candidate("vision", name, emap, m, cfg) for name, emap in vis_embs.items()]
    fusion_expanded = _evaluate_expanded_test_known_fusion(m, cfg)

    out = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "audio_bakeoff": audio_results,
        "vision_bakeoff": vision_results,
        "fusion_expanded_test_known": fusion_expanded,
    }
    dest = cfg.paths.resolve(cfg.paths.outputs_dir, root=ROOT) / "stage45_bakeoff.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
