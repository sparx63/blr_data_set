"""Modular audio engine: windowing, quality analysis, log-mel/PCEN, BirdNET 3.0 embeddings, bio gate."""

from src.audio.embed import (
    audio_cache_path,
    embed_audio_observation,
    infer_birdnet_windows,
    unload_audio_models,
)
from src.audio.features import (
    compute_log_mel,
    compute_pcen,
    extract_spectrogram_payload,
    mel_spectrogram,
    save_spectrogram_image,
)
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
from src.audio.windows import (
    AudioWindow,
    WindowedRecording,
    load_and_window_audio,
    load_mono_audio,
    slice_audio_windows,
)

__all__ = [
    "AudioWindow",
    "BioGateResult",
    "WindowQuality",
    "WindowedRecording",
    "aggregate_recording_gate",
    "analyze_window_quality",
    "audio_cache_path",
    "compute_log_mel",
    "compute_pcen",
    "embed_audio_observation",
    "extract_spectrogram_payload",
    "infer_birdnet_windows",
    "load_and_window_audio",
    "load_mono_audio",
    "maybe_denoise_window",
    "mel_spectrogram",
    "save_spectrogram_image",
    "score_window_biological",
    "slice_audio_windows",
    "unload_audio_models",
]
