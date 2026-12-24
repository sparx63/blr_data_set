"""Camera-trap image & video quality diagnostics: blur, exposure, occlusion hints, trigger type."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image

from src.config_loader import AppConfig

_TRIGGER_TAGS = {"UserComment", "ImageDescription", "MakerNote"}


@dataclass
class ImageQuality:
    blur_var: float
    blur_score: float
    brightness: float
    contrast: float
    exposure_flag: str  # ok | underexposed | overexposed
    edge_density: float
    occlusion_score: float
    occlusion_suspected: bool
    trigger_type: str  # motion | time_lapse | unknown
    quality_score: float
    is_low_quality: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def infer_trigger_type(
    image: Image.Image | None = None,
    explicit_trigger: str | None = None,
    file_path: str | Path | None = None,
) -> str:
    """Infer whether frame came from motion trigger or time-lapse schedule."""
    candidates: list[str] = []
    if explicit_trigger:
        candidates.append(str(explicit_trigger))
    if file_path:
        candidates.append(Path(file_path).name)

    if image is not None:
        try:
            exif = image.getexif()
        except (AttributeError, OSError, TypeError, ValueError):
            exif = {}
        for tag_id, val in exif.items():
            tag_name = ExifTags.TAGS.get(tag_id, "")
            if tag_name in _TRIGGER_TAGS and val is not None:
                candidates.append(str(val))

    joined = " ".join(candidates).lower()
    if any(tok in joined for tok in ("timelapse", "time_lapse", "time-lapse", "scheduled", "tl_")):
        return "time_lapse"
    if any(tok in joined for tok in ("motion", "pir", "trigger")):
        return "motion"
    return "unknown"


def analyze_image_quality(
    img_rgb: np.ndarray | Image.Image,
    cfg: AppConfig,
    explicit_trigger: str | None = None,
    file_path: str | Path | None = None,
) -> ImageQuality:
    """Compute Laplacian blur variance, exposure, occlusion hints, trigger type, and [0,1] quality score."""
    pil_img = img_rgb if isinstance(img_rgb, Image.Image) else Image.fromarray(np.asarray(img_rgb, dtype=np.uint8))
    rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    trigger_type = infer_trigger_type(pil_img, explicit_trigger=explicit_trigger, file_path=file_path)

    if rgb.size == 0:
        return ImageQuality(
            blur_var=0.0,
            blur_score=0.0,
            brightness=0.0,
            contrast=0.0,
            exposure_flag="underexposed",
            edge_density=0.0,
            occlusion_score=1.0,
            occlusion_suspected=True,
            trigger_type=trigger_type,
            quality_score=0.0,
            is_low_quality=True,
        )

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blur_ref = float(cfg.vision.quality.blur_ref)
    blur_score = float(np.clip(blur_var / max(1.0, blur_ref), 0.0, 1.0))

    brightness = float(np.mean(gray) / 255.0)
    contrast = float(np.std(gray) / 128.0)
    if brightness < 0.12:
        exposure_flag = "underexposed"
    elif brightness > 0.92:
        exposure_flag = "overexposed"
    else:
        exposure_flag = "ok"

    exposure_score = float(np.clip(1.0 - abs(brightness - 0.5) / 0.5, 0.0, 1.0))

    # Occlusion heuristic: sparse edges or extreme dark/bright uniform regions covering >70% of frame.
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.mean(edges > 0))
    dark_frac = float(np.mean(gray < 15))
    bright_frac = float(np.mean(gray > 245))
    extreme_frac = max(dark_frac, bright_frac)

    h, w = gray.shape
    center = gray[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    center_std = float(np.std(center)) if center.size else 0.0

    occlusion_score = float(
        np.clip(
            0.45 * max(0.0, 1.0 - edge_density / 0.04)
            + 0.35 * max(0.0, (extreme_frac - 0.5) / 0.5)
            + 0.20 * max(0.0, 1.0 - center_std / 18.0),
            0.0,
            1.0,
        )
    )
    occlusion_suspected = bool(occlusion_score >= 0.65 or edge_density < 0.008)

    quality_score = float(
        np.clip(
            0.50 * blur_score
            + 0.30 * exposure_score
            + 0.20 * float(np.clip(contrast, 0.0, 1.0))
            - (0.25 if occlusion_suspected else 0.0),
            0.0,
            1.0,
        )
    )
    is_low_quality = bool(
        quality_score < float(cfg.vision.quality.q_min) or exposure_flag != "ok" or occlusion_suspected
    )

    return ImageQuality(
        blur_var=round(blur_var, 3),
        blur_score=round(blur_score, 4),
        brightness=round(brightness, 4),
        contrast=round(contrast, 4),
        exposure_flag=exposure_flag,
        edge_density=round(edge_density, 5),
        occlusion_score=round(occlusion_score, 4),
        occlusion_suspected=occlusion_suspected,
        trigger_type=trigger_type,
        quality_score=round(quality_score, 4),
        is_low_quality=is_low_quality,
    )


def load_image_rgb(path: str | Path) -> Image.Image:
    """Open an image cleanly in RGB mode."""
    with Image.open(path) as img:
        return img.convert("RGB")


def sample_video_frames(path: str | Path, cfg: AppConfig) -> list[Image.Image]:
    """Sample up to max_frames frames at sample_fps from a video file."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        if fps <= 0:
            fps = 15.0
        target_fps = max(0.1, float(cfg.vision.video.sample_fps))
        max_frames = max(1, int(cfg.vision.video.max_frames))
        step = max(1, int(round(fps / target_fps)))

        frames: list[Image.Image] = []
        frame_idx = 0
        while len(frames) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(rgb))
            frame_idx += 1
        return frames
    finally:
        cap.release()
