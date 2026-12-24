"""BioCLIP 2 (with DINOv2-small fast fallback) visual embeddings + content-hash .npz cache."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.config_loader import AppConfig
from src.vision.detect import DetectionResult, detect_image
from src.vision.quality import (
    analyze_image_quality,
    load_image_rgb,
    sample_video_frames,
)

_ENCODER_CACHE: dict[str, tuple[Any, Any]] = {}


def active_vision_backend(cfg: AppConfig) -> tuple[str, str]:
    """Return (backend_name, model_id) honoring use_fast_fallback config flag."""
    enc = cfg.vision.encoder
    if bool(enc.use_fast_fallback) or enc.backend == enc.fallback_backend:
        return str(enc.fallback_backend), str(enc.fallback_model_id)
    return str(enc.backend), str(enc.model_id)


def unload_vision_encoders() -> None:
    _ENCODER_CACHE.clear()


def _load_bioclip2(model_id: str) -> tuple[Any, Any]:
    key = f"bioclip_2::{model_id}"
    if key in _ENCODER_CACHE:
        return _ENCODER_CACHE[key]
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(model_id)
    model.eval()
    _ENCODER_CACHE[key] = (model, preprocess)
    return model, preprocess


def _load_dinov2(model_id: str) -> tuple[Any, Any]:
    key = f"dinov2_small::{model_id}"
    if key in _ENCODER_CACHE:
        return _ENCODER_CACHE[key]
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval()
    _ENCODER_CACHE[key] = (model, processor)
    return model, processor


def encode_crop_image(crop: Image.Image, cfg: AppConfig) -> tuple[np.ndarray, str]:
    """Encode a PIL RGB image crop into an L2-normalized float32 embedding."""
    import torch

    backend, model_id = active_vision_backend(cfg)
    rgb = crop.convert("RGB")
    with torch.no_grad():
        if backend == "dinov2_small":
            model, processor = _load_dinov2(model_id)
            inputs = processor(images=rgb, return_tensors="pt")
            outputs = model(**inputs)
            vec = outputs.last_hidden_state[:, 0, :].squeeze(0).cpu().numpy().astype(np.float32)
        else:
            model, preprocess = _load_bioclip2(model_id)
            tensor = preprocess(rgb).unsqueeze(0)
            feat = model.encode_image(tensor)
            vec = feat.squeeze(0).cpu().numpy().astype(np.float32)

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm
    return vec.astype(np.float32), backend


def compute_content_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def vision_cache_path(cfg: AppConfig, content_hash: str, root: Path | None = None) -> Path:
    backend, _ = active_vision_backend(cfg)
    crop_mode = str(cfg.vision.encoder.crop_mode)
    cache_base = cfg.paths.resolve(cfg.paths.cache_dir, root=root) / "vision"
    cache_base.mkdir(parents=True, exist_ok=True)
    return cache_base / f"{backend}_{crop_mode}_{content_hash}.npz"


def embed_visual_observation(
    file_path: str | Path,
    cfg: AppConfig,
    content_hash: str | None = None,
    explicit_trigger: str | None = None,
    modality: str = "image",
    obs_id: str | None = None,
    save_crop: bool = False,
    root: Path | None = None,
    detector: Any | None = None,
    encoder_fn: Callable[[Image.Image, AppConfig], tuple[np.ndarray, str]] | None = None,
    force_recompute: bool = False,
) -> dict[str, Any]:
    """Detect animal/noise and extract cached visual embedding for an image or video observation."""
    p = Path(file_path)
    chash = content_hash or compute_content_hash(p)
    cache_file = vision_cache_path(cfg, chash, root=root)

    if cache_file.exists() and not force_recompute:
        with np.load(cache_file, allow_pickle=False) as data:
            bbox_raw = data["bbox_xywh_norm"]
            return {
                "embedding": data["embedding"].astype(np.float32),
                "backend": str(data["backend"].item()),
                "quality_score": float(data["quality_score"].item()),
                "blur_var": float(data["blur_var"].item()),
                "brightness": float(data["brightness"].item()),
                "is_low_quality": bool(data["is_low_quality"].item()),
                "trigger_type": str(data["trigger_type"].item()),
                "detector_category": str(data["detector_category"].item()),
                "detector_confidence": float(data["detector_confidence"].item()),
                "bbox_xywh_norm": bbox_raw.tolist() if bbox_raw.size == 4 else None,
                "decision_state": str(data["decision_state"].item()),
                "animal_found": bool(data["animal_found"].item()),
                "bio_gate_passed": bool(data["bio_gate_passed"].item()),
                "is_noise": bool(data["is_noise"].item()),
                "untrusted_empty": bool(data["untrusted_empty"].item()),
                "crop_path": str(data["crop_path"].item()) or None,
                "latency_ms": float(data["latency_ms"].item()),
                "cache_hit": True,
            }

    t0 = time.perf_counter()
    if modality == "video":
        frames = sample_video_frames(p, cfg)
        if not frames:
            raise ValueError(f"Could not decode any video frames from {p}")
    else:
        frames = [load_image_rgb(p)]

    best_qual = None
    best_det: DetectionResult | None = None
    best_frame: Image.Image = frames[0]
    frame_targets: list[Image.Image] = []
    use_whole = str(cfg.vision.encoder.crop_mode) == "whole_frame"

    for idx, frame in enumerate(frames):
        q = analyze_image_quality(frame, cfg, explicit_trigger=explicit_trigger, file_path=p)
        det = detect_image(
            frame,
            cfg,
            quality=q,
            explicit_trigger=explicit_trigger,
            file_path=p,
            detector=detector,
            obs_id=obs_id if idx == 0 else f"{obs_id}_f{idx}",
            save_crop=bool(save_crop and idx == 0),
            outputs_dir=cfg.paths.resolve(cfg.paths.outputs_dir, root=root) if save_crop else None,
        )
        if det.animal_found:
            frame_targets.append(frame if use_whole else det.crop_image)
        if (
            best_det is None
            or (det.animal_found and not best_det.animal_found)
            or (det.animal_found == best_det.animal_found and det.detector_confidence > best_det.detector_confidence)
            or (
                det.detector_confidence == best_det.detector_confidence
                and q.quality_score > (best_qual.quality_score if best_qual else -1.0)
            )
        ):
            best_det = det
            best_qual = q
            best_frame = frame

    assert best_det is not None and best_qual is not None
    enc = encoder_fn or encode_crop_image
    if frame_targets:
        vecs = [enc(c, cfg) for c in frame_targets]
        backend_name = vecs[0][1]
        vec = np.mean([v for v, _ in vecs], axis=0).astype(np.float32)
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-8:
            vec = (vec / nrm).astype(np.float32)
    else:
        target_img = best_frame if use_whole else best_det.crop_image
        vec, backend_name = enc(target_img, cfg)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    bbox_arr = (
        np.asarray(best_det.bbox_xywh_norm, dtype=np.float32)
        if best_det.bbox_xywh_norm
        else np.zeros(0, dtype=np.float32)
    )

    np.savez_compressed(
        cache_file,
        embedding=vec.astype(np.float32),
        backend=np.array(backend_name),
        quality_score=np.array(best_qual.quality_score, dtype=np.float32),
        blur_var=np.array(best_qual.blur_var, dtype=np.float32),
        brightness=np.array(best_qual.brightness, dtype=np.float32),
        is_low_quality=np.array(best_qual.is_low_quality, dtype=np.bool_),
        trigger_type=np.array(best_qual.trigger_type),
        detector_category=np.array(best_det.detector_category),
        detector_confidence=np.array(best_det.detector_confidence, dtype=np.float32),
        bbox_xywh_norm=bbox_arr,
        decision_state=np.array(best_det.decision_state),
        animal_found=np.array(best_det.animal_found, dtype=np.bool_),
        bio_gate_passed=np.array(best_det.bio_gate_passed, dtype=np.bool_),
        is_noise=np.array(best_det.is_noise, dtype=np.bool_),
        untrusted_empty=np.array(best_det.untrusted_empty, dtype=np.bool_),
        crop_path=np.array(best_det.crop_path or ""),
        latency_ms=np.array(round(latency_ms, 3), dtype=np.float32),
    )

    return {
        "embedding": vec.astype(np.float32),
        "backend": backend_name,
        "quality_score": float(best_qual.quality_score),
        "blur_var": float(best_qual.blur_var),
        "brightness": float(best_qual.brightness),
        "is_low_quality": bool(best_qual.is_low_quality),
        "trigger_type": str(best_qual.trigger_type),
        "detector_category": str(best_det.detector_category),
        "detector_confidence": float(best_det.detector_confidence),
        "bbox_xywh_norm": best_det.bbox_xywh_norm,
        "decision_state": str(best_det.decision_state),
        "animal_found": bool(best_det.animal_found),
        "bio_gate_passed": bool(best_det.bio_gate_passed),
        "is_noise": bool(best_det.is_noise),
        "untrusted_empty": bool(best_det.untrusted_empty),
        "crop_path": best_det.crop_path,
        "latency_ms": round(float(latency_ms), 3),
        "cache_hit": False,
    }
