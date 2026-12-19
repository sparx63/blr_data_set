"""Open-set novelty scoring and the four-way decision rule."""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

import config as cfg


class OpenSet:
    def __init__(self, head: dict, Xtr: np.ndarray, k: int = 5):
        self.head = head
        k = min(k, max(1, len(Xtr)))
        self.nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(Xtr)
        self.mu = None
        self.sd = None

    def raw(self, X: np.ndarray) -> np.ndarray:
        probs = self.head["model"].predict_proba(X)
        msp = 1.0 - probs.max(1)
        dist = self.nn.kneighbors(X)[0].mean(1)
        ent = -(probs * np.log(probs + 1e-9)).sum(1) / np.log(max(probs.shape[1], 2))
        return np.c_[msp, dist, ent]

    def fit_norm(self, Xval_known: np.ndarray) -> None:
        raw = self.raw(Xval_known)
        self.mu = raw.mean(0)
        self.sd = raw.std(0) + 1e-9

    def novelty(self, X: np.ndarray) -> np.ndarray:
        z = (self.raw(X) - self.mu) / self.sd
        return z.mean(1)


def pick_threshold(nov_known: np.ndarray, tpr: float = 0.90) -> float:
    if len(nov_known) == 0:
        return cfg.TH_NOV
    return float(np.quantile(nov_known, tpr))


def decide(
    nov: float,
    p_noise: float,
    quality: float,
    conflict: bool,
    th_nov: float,
    th_noise: float = cfg.TH_NOISE,
    q_min: float = cfg.Q_MIN,
    band: float = cfg.NOV_BAND,
) -> str:
    if p_noise >= th_noise:
        return "NOISE"
    if quality < q_min or conflict:
        return "AMBIGUOUS"
    if nov > th_nov + band:
        return "NOVEL"
    if nov >= th_nov - band:
        return "AMBIGUOUS"
    return "KNOWN"
