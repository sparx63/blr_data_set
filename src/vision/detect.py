"""MegaDetector animal/person/vehicle/empty detection with low-quality/time-lapse ambiguous guard."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.config_loader import AppConfig
from src.vision.quality import ImageQuality, analyze_image_quality

_DETECTOR_CACHE: dict[str, Any] = {}
_MD_CATEGORY_MAP = {"1": "animal", "2": "person", "3": "vehicle"}


@dataclass
class DetectionResult:
    detector_category: str  # animal | person | vehicle | empty
    detector_confidence: float
    bbox_xywh_norm: list[float] | None
    decision_state: str  # animal | noise | ambiguous
    animal_found: bool
    bio_gate_passed: bool
    is_noise: bool
    untrusted_empty: bool
    crop_image: Image.Image
    crop_path: str | None = None
    reason: str = ""

    def to_metadata_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("crop_image", None)
        return d


def load_megadetector(variant: str = "MDV5A") -> Any:
    """Lazy-load MegaDetector once per process; allow offline tests to override/mock easily."""
    if variant in _DETECTOR_CACHE:
        return _DETECTOR_CACHE[variant]
    from megadetector.detection.run_detector import load_detector

    det = load_detector(variant, force_cpu=True)
    _DETECTOR_CACHE[variant] = det
    return det


def unload_megadetector() -> None:
    _DETECTOR_CACHE.clear()


def _crop_with_margin(img: Image.Image, bbox_xywh: list[float], margin: float = 0.08) -> Image.Image:
    w, h = img.size
    x, y, bw, bh = bbox_xywh
    dx = bw * margin
    dy = bh * margin
    x1 = max(0, int(round((x - dx) * w)))
    y1 = max(0, int(round((y - dy) * h)))
    x2 = min(w, int(round((x + bw + dx) * w)))
    y2 = min(h, int(round((y + bh + dy) * h)))
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return img
    return img.crop((x1, y1, x2, y2))


def detect_image(
    img: Image.Image,
    cfg: AppConfig,
    quality: ImageQuality | None = None,
    explicit_trigger: str | None = None,
    file_path: str | Path | None = None,
    detector: Any | None = None,
    obs_id: str | None = None,
    save_crop: bool = False,
    outputs_dir: str | Path | None = None,
) -> DetectionResult:
    """Run MegaDetector on an image; mark low-quality or time-lapse 'empty' frames ambiguous."""
    pil_img = img.convert("RGB")
    q = quality or analyze_image_quality(pil_img, cfg, explicit_trigger=explicit_trigger, file_path=file_path)
    dcfg = cfg.vision.detector

    if not bool(dcfg.enabled):
        # Fallback when detector is explicitly disabled in config: whole frame as animal candidate unless low quality.
        decision = "ambiguous" if q.is_low_quality else "animal"
        return DetectionResult(
            detector_category="animal",
            detector_confidence=0.5,
            bbox_xywh_norm=[0.0, 0.0, 1.0, 1.0],
            decision_state=decision,
            animal_found=not q.is_low_quality,
            bio_gate_passed=not q.is_low_quality,
            is_noise=False,
            untrusted_empty=False,
            crop_image=pil_img,
            reason="detector_disabled_whole_frame",
        )

    det_model = detector if detector is not None else load_megadetector(dcfg.model_variant)
    raw = det_model.generate_detections_one_image(
        pil_img,
        image_id=str(obs_id or file_path or "frame"),
        detection_threshold=float(dcfg.borderline_conf_min),
        image_size=int(dcfg.input_size),
    )

    detections = list(raw.get("detections") or []) if isinstance(raw, dict) else []
    # Prefer animal detections if present, otherwise highest-confidence box.
    animal_dets = [d for d in detections if _MD_CATEGORY_MAP.get(str(d.get("category", ""))) == "animal"]
    chosen = (
        max(animal_dets, key=lambda d: float(d.get("conf", 0.0)))
        if animal_dets
        else (max(detections, key=lambda d: float(d.get("conf", 0.0))) if detections else None)
    )

    if chosen is None or float(chosen.get("conf", 0.0)) < float(dcfg.borderline_conf_min):
        # MegaDetector found nothing -> apply low-quality, dark/night-IR, or time-lapse ambiguity guard.
        untrusted = bool(q.is_low_quality or q.brightness < 0.22 or q.trigger_type == "time_lapse")
        return DetectionResult(
            detector_category="empty",
            detector_confidence=0.0,
            bbox_xywh_norm=None,
            decision_state="ambiguous" if untrusted else "noise",
            animal_found=False,
            bio_gate_passed=False,
            is_noise=not untrusted,
            untrusted_empty=untrusted,
            crop_image=pil_img,
            reason="empty_untrusted_low_quality_dark_or_timelapse" if untrusted else "empty_clean_frame",
        )

    cat = _MD_CATEGORY_MAP.get(str(chosen.get("category", "")), "empty")
    conf = float(np.clip(float(chosen.get("conf", 0.0)), 0.0, 1.0))
    bbox = [round(float(v), 5) for v in chosen.get("bbox", [0.0, 0.0, 1.0, 1.0])[:4]]

    if cat == "animal":
        crop = _crop_with_margin(pil_img, bbox)
        crop_path: str | None = None
        if save_crop and obs_id:
            out_base = Path(outputs_dir) if outputs_dir is not None else cfg.paths.resolve(cfg.paths.outputs_dir)
            dest = out_base / "crops" / f"{obs_id}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            crop.save(dest, format="JPEG", quality=90)
            crop_path = os.fspath(dest)

        if conf >= float(dcfg.animal_conf_min):
            return DetectionResult(
                detector_category="animal",
                detector_confidence=round(conf, 4),
                bbox_xywh_norm=bbox,
                decision_state="animal",
                animal_found=True,
                bio_gate_passed=True,
                is_noise=False,
                untrusted_empty=False,
                crop_image=crop,
                crop_path=crop_path,
                reason="megadetector_animal",
            )
        return DetectionResult(
            detector_category="animal",
            detector_confidence=round(conf, 4),
            bbox_xywh_norm=bbox,
            decision_state="ambiguous",
            animal_found=True,
            bio_gate_passed=False,
            is_noise=False,
            untrusted_empty=False,
            crop_image=crop,
            crop_path=crop_path,
            reason="megadetector_borderline_animal",
        )

    # Person or vehicle detection
    is_noise_pv = bool(dcfg.person_vehicle_as_noise)
    return DetectionResult(
        detector_category=cat,
        detector_confidence=round(conf, 4),
        bbox_xywh_norm=bbox,
        decision_state="noise" if is_noise_pv else "ambiguous",
        animal_found=False,
        bio_gate_passed=False,
        is_noise=is_noise_pv,
        untrusted_empty=False,
        crop_image=pil_img,
        reason=f"megadetector_{cat}",
    )
