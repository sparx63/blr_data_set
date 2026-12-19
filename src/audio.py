"""Audio loading, windowing, noise features, and embeddings."""

from __future__ import annotations

import numpy as np
import librosa

import config as cfg

_CLAP = None
_PROC = None
_DEVICE = None
_CLAP_FAILED = False


def load_mono(path: str, sr: int = cfg.SR) -> np.ndarray:
    y, _ = librosa.load(path, sr=sr, mono=True)
    peak = np.max(np.abs(y)) + 1e-9
    return (y / peak).astype(np.float32)


def windows(y: np.ndarray, sr: int = cfg.SR, win: float = cfg.WIN_S, hop: float = cfg.HOP_S) -> list[np.ndarray]:
    n, h = int(win * sr), int(hop * sr)
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return [y[i : i + n] for i in range(0, len(y) - n + 1, h)]


def noise_features(w: np.ndarray, sr: int = cfg.SR) -> dict:
    spec = np.abs(librosa.stft(w, n_fft=1024))
    return {
        "rms": float(np.sqrt(np.mean(w**2))),
        "flat": float(librosa.feature.spectral_flatness(S=spec).mean()),
        "cent": float(librosa.feature.spectral_centroid(S=spec, sr=sr).mean()),
        "zcr": float(librosa.feature.zero_crossing_rate(w).mean()),
    }


def handcrafted_embedding(w: np.ndarray, sr: int = cfg.SR) -> np.ndarray:
    mel = librosa.feature.melspectrogram(y=w, sr=sr, n_mels=64)
    logmel = librosa.power_to_db(mel)
    mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=20)
    feat = np.concatenate(
        [
            logmel.mean(axis=1),
            logmel.std(axis=1),
            mfcc.mean(axis=1),
            mfcc.std(axis=1),
            [noise_features(w, sr)[k] for k in ("rms", "flat", "cent", "zcr")],
        ]
    )
    feat = feat.astype(np.float32)
    return feat / (np.linalg.norm(feat) + 1e-9)


def _try_clap():
    global _CLAP, _PROC, _DEVICE, _CLAP_FAILED
    if _CLAP_FAILED or not cfg.USE_PRETRAINED:
        return None
    if _CLAP is not None:
        return _CLAP
    try:
        import torch
        from transformers import ClapModel, ClapProcessor

        _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        _PROC = ClapProcessor.from_pretrained(cfg.CLAP_ID)
        _CLAP = ClapModel.from_pretrained(cfg.CLAP_ID).to(_DEVICE).eval()
        return _CLAP
    except Exception as exc:  # noqa: BLE001
        print(f"CLAP unavailable, using handcrafted audio features: {exc}")
        _CLAP_FAILED = True
        return None


def embed_windows(ws: list[np.ndarray]) -> np.ndarray:
    model = _try_clap()
    if model is None:
        return np.vstack([handcrafted_embedding(w) for w in ws])
    import torch

    out = []
    bs = 4
    with torch.no_grad():
        for i in range(0, len(ws), bs):
            batch = ws[i : i + bs]
            try:
                inputs = _PROC(audio=batch, sampling_rate=cfg.SR, return_tensors="pt")
            except (TypeError, ValueError):
                inputs = _PROC(audios=batch, sampling_rate=cfg.SR, return_tensors="pt")
            inputs = {k: v.to(_DEVICE) for k, v in inputs.items()}
            feats = model.get_audio_features(**inputs)
            if not torch.is_tensor(feats):
                feats = feats.pooler_output
            feats = torch.nn.functional.normalize(feats, dim=-1)
            out.append(feats.cpu().numpy())
    return np.vstack(out)


def unload() -> None:
    global _CLAP, _PROC
    if _CLAP is None:
        return
    try:
        import torch

        del _CLAP
        _CLAP = None
        _PROC = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        _CLAP = None
        _PROC = None


def embed_recording(path: str) -> dict:
    y = load_mono(path)
    ws = windows(y)
    feats = [noise_features(w) for w in ws]
    emb = embed_windows(ws)
    pooled = np.concatenate([emb.mean(0), emb.max(0)])
    pooled = pooled / (np.linalg.norm(pooled) + 1e-9)
    mean_flat = float(np.mean([f["flat"] for f in feats]))
    mean_rms = float(np.mean([f["rms"] for f in feats]))
    empty_windows = int(sum(1 for f in feats if f["rms"] < 0.02))
    return {
        "windows": len(ws),
        "embedding": pooled.astype(np.float32),
        "window_embeddings": emb.astype(np.float32),
        "noise_ratio": float(empty_windows / max(len(ws), 1)),
        "mean_flat": mean_flat,
        "mean_rms": mean_rms,
        "overlap_count": int(sum(1 for f in feats if f["cent"] > 2500 and f["flat"] < 0.35)),
        "quality": float(np.clip(mean_rms * 4.0, 0.15, 1.0)),
    }


def mel_spectrogram(path: str) -> np.ndarray:
    y = load_mono(path)
    mel = librosa.feature.melspectrogram(y=y, sr=cfg.SR, n_mels=64)
    return librosa.power_to_db(mel)
