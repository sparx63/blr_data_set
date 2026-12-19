"""Late fusion with modality dropout and conflict checks."""

from __future__ import annotations

import numpy as np


def align_probs(classes_a, probs_a, classes_b) -> np.ndarray | None:
    if probs_a is None:
        return None
    index = {c: i for i, c in enumerate(classes_a)}
    out = np.full(len(classes_b), 1e-6, dtype=np.float64)
    for i, name in enumerate(classes_b):
        if name in index:
            out[i] = probs_a[index[name]]
    out = out / out.sum()
    return out


def fuse(pa, pi, qa, qi, classes, prior=None, wa=0.5, wi=0.5):
    logs = 0
    used = []
    if pa is not None:
        logs = logs + wa * max(qa, 0.15) * np.log(pa + 1e-9)
        used.append("audio")
    if pi is not None:
        logs = logs + wi * max(qi, 0.15) * np.log(pi + 1e-9)
        used.append("image")
    if not used:
        return None
    p = np.exp(logs - np.max(logs))
    p = p / p.sum()
    conflict = (
        pa is not None
        and pi is not None
        and classes[int(np.argmax(pa))] != classes[int(np.argmax(pi))]
        and float(pa.max()) > 0.30
        and float(pi.max()) > 0.30
    )
    # classes passed here must be the shared fusion vocabulary.
    if prior is not None:
        # Mild prior: habitat can break ties, but it must not rename a confident call.
        prior = np.asarray(prior, dtype=np.float64)
        prior = prior / (prior.max() + 1e-9)
        p = p * (0.75 + 0.25 * prior)
        p = p / p.sum()
    conf = float(p.max()) * (0.85 if len(used) == 1 else 1.0) * (0.7 if conflict else 1.0)
    return {
        "species": classes[int(np.argmax(p))],
        "conf": conf,
        "probs": p,
        "conflict": bool(conflict),
        "used": used,
    }
