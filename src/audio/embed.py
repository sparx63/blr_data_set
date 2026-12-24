"""BirdNET 3.0 ONNX embeddings + animal/non-animal/species probs & optional secondary embedder (CLAP/PANNs)."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from src.audio.features import extract_spectrogram_payload
from src.audio.gate import (
    BioGateResult,
    aggregate_recording_gate,
    score_window_biological,
)
from src.audio.quality import (
    WindowQuality,
    analyze_window_quality,
    maybe_denoise_window,
)
from src.audio.windows import load_mono_audio, slice_audio_windows
from src.config_loader import AppConfig

_AUDIO_MODEL_CACHE: dict[str, Any] = {}

_NON_ANIMAL_EXACT_PREFIXES = {
    "homo sapiens",
    "gun",
    "chainsaw",
    "aircraft",
    "boat",
    "explosion",
    "engine",
    "fire",
    "fireworks",
    "hammer",
    "motor vehicle",
    "music",
    "power tool",
    "train",
    "sawing",
    "siren",
    "vehicle horn",
}


def unload_audio_models() -> None:
    _AUDIO_MODEL_CACHE.clear()


def _load_birdnet_onnx(precision: str = "fp32") -> dict[str, Any]:
    key = f"birdnet_3_0_onnx_{precision}"
    if key in _AUDIO_MODEL_CACHE:
        return _AUDIO_MODEL_CACHE[key]

    import birdnet
    import onnxruntime as ort

    model = birdnet.load("acoustic", "3.0", "onnx", precision=precision)
    species_list = [str(s) for s in model.species_list]
    non_animal_mask = np.zeros(len(species_list), dtype=bool)
    for idx, label in enumerate(species_list):
        prefix = label.split("_", 1)[0].strip().lower()
        suffix = label.split("_", 1)[1].strip().lower() if "_" in label else ""
        if prefix in _NON_ANIMAL_EXACT_PREFIXES or (prefix == suffix and " " not in prefix):
            non_animal_mask[idx] = True

    sess_opts = ort.SessionOptions()
    sess = ort.InferenceSession(str(model.model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_names = [o.name for o in sess.get_outputs()]

    bundle = {
        "session": sess,
        "input_name": input_name,
        "output_names": output_names,
        "species_list": species_list,
        "non_animal_mask": non_animal_mask,
        "animal_mask": ~non_animal_mask,
    }
    _AUDIO_MODEL_CACHE[key] = bundle
    return bundle


def _load_clap(model_id: str) -> tuple[Any, Any]:
    key = f"clap::{model_id}"
    if key in _AUDIO_MODEL_CACHE:
        return _AUDIO_MODEL_CACHE[key]
    from transformers import ClapModel, ClapProcessor

    try:
        processor = ClapProcessor.from_pretrained(model_id, local_files_only=True)
        model = ClapModel.from_pretrained(model_id, local_files_only=True)
    except OSError:
        processor = ClapProcessor.from_pretrained(model_id)
        model = ClapModel.from_pretrained(model_id)
    model.eval()
    _AUDIO_MODEL_CACHE[key] = (model, processor)
    return model, processor


def _encode_secondary_windows(
    file_path: str | Path,
    cfg: AppConfig,
    window_starts_s: list[float],
    window_ends_s: list[float],
) -> np.ndarray | None:
    """Compute optional secondary embeddings (CLAP or PANNs) aligned to primary windows."""
    sec = cfg.audio.secondary
    if not bool(sec.enabled):
        return None
    target_sr = int(sec.sample_rate)
    y, sr, _ = load_mono_audio(file_path, target_sr=target_sr)
    win_len = max(1, int(round(float(sec.window_s) * sr)))

    chunks: list[np.ndarray] = []
    for s_sec, _e_sec in zip(window_starts_s, window_ends_s):
        start_idx = int(round(s_sec * sr))
        seg = y[start_idx : start_idx + win_len]
        if len(seg) < win_len:
            seg = np.pad(seg, (0, win_len - len(seg)), mode="constant")
        chunks.append(seg.astype(np.float32))

    if sec.backend == "clap":
        import torch

        model, processor = _load_clap(sec.model_id)
        inputs = processor(audios=chunks, sampling_rate=sr, return_tensors="pt", padding=True)
        with torch.no_grad():
            feat = model.get_audio_features(**inputs).cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(feat, axis=1, keepdims=True)
        return (feat / np.maximum(norms, 1e-8)).astype(np.float32)

    if sec.backend == "panns":
        try:
            from panns_inference import AudioTagging

            at = _AUDIO_MODEL_CACHE.get("panns_at")
            if at is None:
                at = AudioTagging(checkpoint_path=None, device="cpu")
                _AUDIO_MODEL_CACHE["panns_at"] = at
            _, embs = at.inference(np.stack(chunks, axis=0))
            embs = np.asarray(embs, dtype=np.float32)
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            return (embs / np.maximum(norms, 1e-8)).astype(np.float32)
        except ImportError as exc:
            raise RuntimeError("audio.secondary.backend='panns' requires `panns_inference` package") from exc

    raise ValueError(f"Unsupported secondary audio backend: {sec.backend}")


def compute_content_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def audio_cache_path(cfg: AppConfig, content_hash: str, root: Path | None = None) -> Path:
    pri = cfg.audio.primary
    tag = f"{pri.backend}_{pri.precision}_w{pri.window_s}_h{pri.hop_s}"
    if cfg.audio.secondary.enabled:
        tag += f"_sec_{cfg.audio.secondary.backend}"
    cache_base = cfg.paths.resolve(cfg.paths.cache_dir, root=root) / "audio"
    cache_base.mkdir(parents=True, exist_ok=True)
    return cache_base / f"{tag}_{content_hash}.npz"


def infer_birdnet_windows(
    signals: list[np.ndarray],
    cfg: AppConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[dict[str, Any]]]]:
    """Run BirdNET 3.0 ONNX in one pass for embeddings (W,1280) + animal/non-animal probs + top hints."""
    bundle = _load_birdnet_onnx(cfg.audio.primary.precision)
    batch = np.stack([np.asarray(s, dtype=np.float32) for s in signals], axis=0)
    preds, embs = bundle["session"].run(bundle["output_names"], {bundle["input_name"]: batch})

    probs = np.asarray(preds, dtype=np.float32)
    embs = np.asarray(embs, dtype=np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = (embs / np.maximum(norms, 1e-8)).astype(np.float32)

    non_mask = bundle["non_animal_mask"]
    ani_mask = bundle["animal_mask"]
    non_animal_probs = (
        np.max(probs[:, non_mask], axis=1) if np.any(non_mask) else np.zeros(len(signals), dtype=np.float32)
    )
    animal_probs = np.max(probs[:, ani_mask], axis=1) if np.any(ani_mask) else np.max(probs, axis=1)

    species_list = bundle["species_list"]
    top_hints_per_win: list[list[dict[str, Any]]] = []
    for row_p in probs:
        top_idx = np.argsort(-row_p)[:5]
        top_hints_per_win.append(
            [{"label": species_list[int(i)], "score": round(float(row_p[int(i)]), 4)} for i in top_idx]
        )

    return embs, animal_probs.astype(np.float32), non_animal_probs.astype(np.float32), top_hints_per_win


def embed_audio_observation(
    file_path: str | Path,
    cfg: AppConfig,
    content_hash: str | None = None,
    obs_id: str | None = None,
    save_spectrogram: bool = False,
    root: Path | None = None,
    primary_infer_fn: Callable[
        [list[np.ndarray], AppConfig], tuple[np.ndarray, np.ndarray, np.ndarray, list[list[dict[str, Any]]]]
    ]
    | None = None,
    force_recompute: bool = False,
) -> dict[str, Any]:
    """Slice audio, run pre-processing quality checks, BirdNET ONNX inference, bio gate, and cache .npz."""
    p = Path(file_path)
    chash = content_hash or compute_content_hash(p)
    cache_file = audio_cache_path(cfg, chash, root=root)

    if cache_file.exists() and not force_recompute:
        with np.load(cache_file, allow_pickle=False) as data:
            return {
                "embedding": data["embedding"].astype(np.float32),
                "window_embeddings": data["window_embeddings"].astype(np.float32),
                "secondary_embedding": data["secondary_embedding"].astype(np.float32)
                if "secondary_embedding" in data and data["secondary_embedding"].size > 0
                else None,
                "sample_rate_hz": int(data["sample_rate_hz"].item()),
                "duration_s": float(data["duration_s"].item()),
                "windows": int(data["windows"].item()),
                "p_biological": float(data["p_biological"].item()),
                "p_noise": float(data["p_noise"].item()),
                "bio_gate_passed": bool(data["bio_gate_passed"].item()),
                "is_noise": bool(data["is_noise"].item()),
                "quality": float(data["quality"].item()),
                "snr_db": float(data["snr_db"].item()),
                "wind_burst_score": float(data["wind_burst_score"].item()),
                "broadband_noise_score": float(data["broadband_noise_score"].item()),
                "is_clipped": bool(data["is_clipped"].item()),
                "is_silent": bool(data["is_silent"].item()),
                "denoise_applied": bool(data["denoise_applied"].item()),
                "noise_ratio": float(data["noise_ratio"].item()),
                "birdnet_animal_prob": float(data["birdnet_animal_prob"].item()),
                "birdnet_non_animal_prob": float(data["birdnet_non_animal_prob"].item()),
                "birdnet_top_labels": [str(x) for x in data["birdnet_top_labels"].tolist()],
                "birdnet_top_scores": [float(x) for x in data["birdnet_top_scores"].tolist()],
                "spectrogram_url": str(data["spectrogram_url"].item()) or None,
                "latency_ms": float(data["latency_ms"].item()),
                "cache_hit": True,
            }

    t0 = time.perf_counter()
    y, sr, duration_s = load_mono_audio(p, target_sr=int(cfg.audio.primary.sample_rate))
    rec = slice_audio_windows(y, sr, cfg, file_path=str(p))

    processed_signals: list[np.ndarray] = []
    qualities: list[WindowQuality] = []
    for win in rec.windows:
        # Measure quality BEFORE any filtering or denoising (Kong 2017 discipline).
        q = analyze_window_quality(win.unpadded_signal, sr, cfg)
        sig_out, q_out = maybe_denoise_window(win.signal, sr, q, cfg)
        processed_signals.append(sig_out)
        qualities.append(q_out)

    infer_fn = primary_infer_fn or infer_birdnet_windows
    win_embs, ani_probs, non_ani_probs, top_hints = infer_fn(processed_signals, cfg)

    gates: list[BioGateResult] = [
        score_window_biological(q, float(ap), float(nap), cfg)
        for q, ap, nap in zip(qualities, ani_probs, non_ani_probs)
    ]
    rec_gate = aggregate_recording_gate(gates, cfg)

    # Attention/quality-weighted window pooling so noisy empty windows don't dilute target calls.
    bio_weights = np.array([max(0.05, g.p_biological) for g in gates], dtype=np.float32)
    bio_weights /= np.sum(bio_weights)
    birdnet_pooled = np.sum(win_embs * bio_weights[:, None], axis=0).astype(np.float32)
    pnorm = float(np.linalg.norm(birdnet_pooled))
    if pnorm > 1e-8:
        birdnet_pooled = (birdnet_pooled / pnorm).astype(np.float32)

    pri_backend = str(cfg.audio.primary.backend).lower()
    if primary_infer_fn is None and pri_backend in {"clap", "birdnet_plus_clap"}:
        import torch

        model, processor = _load_clap(cfg.audio.primary.clap_model_id)
        sr_c = int(cfg.audio.secondary.sample_rate)
        y_c, _, _ = load_mono_audio(p, target_sr=sr_c)
        win_n = max(1, int(round(float(cfg.audio.primary.window_s) * sr_c)))
        clap_chunks = []
        for w in rec.windows:
            s_idx = int(round(w.start_s * sr_c))
            seg = y_c[s_idx : s_idx + win_n]
            if len(seg) < win_n:
                seg = np.pad(seg, (0, win_n - len(seg)), mode="constant")
            clap_chunks.append(seg.astype(np.float32))
        inp = processor(audios=clap_chunks, sampling_rate=sr_c, return_tensors="pt", padding=True)
        with torch.no_grad():
            clap_wins = model.get_audio_features(**inp).cpu().numpy().astype(np.float32)
        cnorms = np.linalg.norm(clap_wins, axis=1, keepdims=True)
        clap_wins = (clap_wins / np.maximum(cnorms, 1e-8)).astype(np.float32)
        clap_pooled = np.sum(clap_wins * bio_weights[:, None], axis=0).astype(np.float32)
        clap_pooled = (clap_pooled / max(float(np.linalg.norm(clap_pooled)), 1e-8)).astype(np.float32)
        if pri_backend == "clap":
            pooled = clap_pooled
        else:
            concat = np.concatenate([birdnet_pooled, clap_pooled]).astype(np.float32)
            pooled = (concat / max(float(np.linalg.norm(concat)), 1e-8)).astype(np.float32)
    else:
        pooled = birdnet_pooled

    sec_vec: np.ndarray | None = None
    if cfg.audio.secondary.enabled:
        sec_wins = _encode_secondary_windows(
            p,
            cfg,
            [w.start_s for w in rec.windows],
            [w.end_s for w in rec.windows],
        )
        if sec_wins is not None and len(sec_wins) > 0:
            sec_vec = np.sum(sec_wins * bio_weights[:, None], axis=0).astype(np.float32)
            snorm = float(np.linalg.norm(sec_vec))
            if snorm > 1e-8:
                sec_vec = (sec_vec / snorm).astype(np.float32)

    spectrogram_url = None
    if save_spectrogram and obs_id:
        spec_payload = extract_spectrogram_payload(
            p,
            cfg=cfg,
            obs_id=obs_id,
            save_png=True,
            outputs_dir=cfg.paths.resolve(cfg.paths.outputs_dir, root=root),
        )
        spectrogram_url = spec_payload.get("spectrogram_url")

    best_win_idx = int(np.argmax([g.p_biological for g in gates]))
    best_hints = top_hints[best_win_idx] if top_hints else []
    top_labels = [str(h["label"]) for h in best_hints]
    top_scores = [float(h["score"]) for h in best_hints]

    mean_quality = float(np.mean([q.quality_score for q in qualities]))
    max_wind = float(np.max([q.wind_burst_score for q in qualities]))
    mean_broadband = float(np.mean([q.broadband_noise_score for q in qualities]))
    median_snr = float(np.median([q.snr_db for q in qualities]))
    noise_ratio = float(np.mean([1.0 if g.is_noise else 0.0 for g in gates]))
    any_clipped = bool(any(q.is_clipped for q in qualities))
    all_silent = bool(all(q.is_silent for q in qualities))
    any_denoised = bool(any(q.denoise_applied for q in qualities))

    latency_ms = (time.perf_counter() - t0) * 1000.0

    np.savez_compressed(
        cache_file,
        embedding=pooled.astype(np.float32),
        window_embeddings=win_embs.astype(np.float32),
        secondary_embedding=sec_vec if sec_vec is not None else np.zeros(0, dtype=np.float32),
        sample_rate_hz=np.array(sr, dtype=np.int32),
        duration_s=np.array(round(duration_s, 4), dtype=np.float32),
        windows=np.array(len(rec.windows), dtype=np.int32),
        p_biological=np.array(rec_gate.p_biological, dtype=np.float32),
        p_noise=np.array(rec_gate.p_noise, dtype=np.float32),
        bio_gate_passed=np.array(rec_gate.bio_gate_passed, dtype=np.bool_),
        is_noise=np.array(rec_gate.is_noise, dtype=np.bool_),
        quality=np.array(round(mean_quality, 4), dtype=np.float32),
        snr_db=np.array(round(median_snr, 3), dtype=np.float32),
        wind_burst_score=np.array(round(max_wind, 4), dtype=np.float32),
        broadband_noise_score=np.array(round(mean_broadband, 4), dtype=np.float32),
        is_clipped=np.array(any_clipped, dtype=np.bool_),
        is_silent=np.array(all_silent, dtype=np.bool_),
        denoise_applied=np.array(any_denoised, dtype=np.bool_),
        noise_ratio=np.array(round(noise_ratio, 4), dtype=np.float32),
        birdnet_animal_prob=np.array(float(ani_probs[best_win_idx]), dtype=np.float32),
        birdnet_non_animal_prob=np.array(float(non_ani_probs[best_win_idx]), dtype=np.float32),
        birdnet_top_labels=np.asarray(top_labels, dtype=str),
        birdnet_top_scores=np.asarray(top_scores, dtype=np.float32),
        spectrogram_url=np.array(spectrogram_url or ""),
        latency_ms=np.array(round(latency_ms, 3), dtype=np.float32),
    )

    return {
        "embedding": pooled.astype(np.float32),
        "window_embeddings": win_embs.astype(np.float32),
        "secondary_embedding": sec_vec,
        "sample_rate_hz": sr,
        "duration_s": round(float(duration_s), 4),
        "windows": len(rec.windows),
        "p_biological": float(rec_gate.p_biological),
        "p_noise": float(rec_gate.p_noise),
        "bio_gate_passed": bool(rec_gate.bio_gate_passed),
        "is_noise": bool(rec_gate.is_noise),
        "quality": round(mean_quality, 4),
        "snr_db": round(median_snr, 3),
        "wind_burst_score": round(max_wind, 4),
        "broadband_noise_score": round(mean_broadband, 4),
        "is_clipped": any_clipped,
        "is_silent": all_silent,
        "denoise_applied": any_denoised,
        "noise_ratio": round(noise_ratio, 4),
        "birdnet_animal_prob": round(float(ani_probs[best_win_idx]), 4),
        "birdnet_non_animal_prob": round(float(non_ani_probs[best_win_idx]), 4),
        "birdnet_top_labels": top_labels,
        "birdnet_top_scores": [round(float(x), 4) for x in top_scores],
        "spectrogram_url": spectrogram_url,
        "latency_ms": round(float(latency_ms), 3),
        "cache_hit": False,
    }
