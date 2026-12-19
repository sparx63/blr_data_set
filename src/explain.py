"""Nearest references, spectrograms, and template rationales."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import NearestNeighbors

import config as cfg
from src.audio import mel_spectrogram


def nearest_refs(query: np.ndarray, bank: np.ndarray, ids: list[str], species: list[str], k: int = 3) -> list[dict]:
    if len(bank) == 0:
        return []
    k = min(k, len(bank))
    nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(bank)
    dist, idx = nn.kneighbors(query.reshape(1, -1))
    out = []
    for d, i in zip(dist[0], idx[0]):
        out.append({"id": ids[i], "species": species[i], "distance": float(d)})
    return out


def save_spectrogram(obs_id: str, audio_path: str) -> str:
    mel = mel_spectrogram(audio_path)
    fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=120)
    ax.imshow(mel, origin="lower", aspect="auto", cmap="magma")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("")
    fig.tight_layout(pad=0.1)
    rel = f"spectrograms/{obs_id}.png"
    dest = cfg.OUT / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, facecolor="#10160f")
    plt.close(fig)
    return rel


def rationale(rec: dict) -> str:
    fusion = rec["fusion"]
    parts = [f"State {fusion['state']} with confidence {fusion['confidence']:.2f}."]
    used = fusion.get("modalities_used") or []
    if fusion.get("conflict"):
        parts.append("Audio and camera disagree, so confidence was reduced.")
    elif used == ["audio"]:
        parts.append("Only the acoustic recording was available.")
    elif used == ["image"]:
        parts.append("Only the camera-trap image was available.")
    elif set(used) == {"audio", "image"}:
        parts.append("Audio and camera evidence were fused.")
    if fusion["state"] == "KNOWN":
        parts.append(f"The leading known label is {fusion.get('species')}.")
    elif fusion["state"] == "NOVEL":
        parts.append("The observation sits far from every known species and was not force-classified.")
    elif fusion["state"] == "NOISE":
        parts.append("The recording or frame looks like environmental noise or an empty scene.")
    else:
        parts.append("The evidence is weak, conflicting, or close to the novelty threshold, so review is needed.")
    parts.append(f"Ecological plausibility {fusion.get('plausibility', 0):.2f}.")
    habitat = rec.get("habitat") or {}
    if habitat:
        parts.append(
            f"Site context: land-surface temperature {habitat.get('lst_c')} C, NDVI {habitat.get('ndvi')}. "
            "This describes habitat, not an animal detection from space."
        )
    refs = rec.get("evidence", {}).get("nearest_refs") or []
    if refs:
        parts.append("Nearest references: " + ", ".join(refs) + ".")
    if rec.get("cluster", {}).get("artefact_flag"):
        parts.append("The unknown cluster is dominated by one device or site and may be an artefact.")
    note = rec.get("pair_note")
    if note and "join" in note:
        parts.append("This paired demo row joins two public datasets by label; the sensors were not co-located.")
    return " ".join(parts)
