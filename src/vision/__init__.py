"""Modular vision engine: quality checks, MegaDetector detection, BioCLIP 2 / DINOv2 embeddings."""

from src.vision.detect import (
    DetectionResult,
    detect_image,
    load_megadetector,
    unload_megadetector,
)
from src.vision.embed import (
    active_vision_backend,
    embed_visual_observation,
    encode_crop_image,
    unload_vision_encoders,
    vision_cache_path,
)
from src.vision.quality import (
    ImageQuality,
    analyze_image_quality,
    load_image_rgb,
    sample_video_frames,
)

__all__ = [
    "DetectionResult",
    "ImageQuality",
    "active_vision_backend",
    "analyze_image_quality",
    "detect_image",
    "embed_visual_observation",
    "encode_crop_image",
    "load_image_rgb",
    "load_megadetector",
    "sample_video_frames",
    "unload_megadetector",
    "unload_vision_encoders",
    "vision_cache_path",
]
