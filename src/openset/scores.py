"""Per-modality open-set novelty scorers fit strictly on train split and rank-calibrated on calib split."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors

from src.config_loader import AppConfig
from src.models.heads import ModalityHeadArtifact, predict_head_probs

ALL_OPENSET_METHODS = ("msp", "energy", "knn", "mahalanobis")
FORBIDDEN_FIT_SPLITS = frozenset({"test_known", "test_unknown", "test_noise"})


def assert_splits_allowed(splits: Iterable[str], allowed: set[str], context: str) -> None:
    """Hard runtime guard ensuring thresholds and models never read test/eval splits."""
    bad = [str(s) for s in splits if str(s) not in allowed]
    if bad:
        raise AssertionError(
            f"Split leakage blocked in {context}: found disallowed splits {sorted(set(bad))}; allowed={sorted(allowed)}"
        )


def _l2_normalize(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-8)).astype(np.float32)


@dataclass
class ModalityOpenSetScorer:
    """Fit open-set novelty scorers on train embeddings and calibrate quantile thresholds on calib."""

    modality: str
    head_artifact: ModalityHeadArtifact
    classes: list[str]
    knn_k: int
    energy_temperature: float
    train_embs_norm: np.ndarray
    train_labels: list[str]
    train_obs_ids: list[str]
    knn_index: NearestNeighbors
    class_means: np.ndarray
    precision_matrix: np.ndarray | None
    diag_inv_var: np.ndarray
    mahalanobis_mode: str  # ledoit_wolf | diagonal_fallback
    calib_sorted_scores: dict[str, np.ndarray] = field(default_factory=dict)
    selected_methods: list[str] = field(default_factory=lambda: ["energy", "knn"])
    threshold: float = 0.90

    def score_batch(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Compute MSP, Energy, kNN cosine distance, and Mahalanobis novelty scores (higher = more novel)."""
        if len(X) == 0:
            empty = np.zeros(0, dtype=np.float32)
            return {m: empty for m in ALL_OPENSET_METHODS}

        probs_cal, logits = predict_head_probs(self.head_artifact, X)

        # 1. MSP novelty after temperature scaling: 1 - max softmax prob
        msp = (1.0 - np.max(probs_cal, axis=1)).astype(np.float32)

        # 2. Free energy score (Liu et al. 2020): E(x) = -T * logsumexp(logits / T); higher = more novel
        t_e = max(1e-3, float(self.energy_temperature))
        energy = (-t_e * logsumexp(logits.astype(np.float64) / t_e, axis=1)).astype(np.float32)

        # 3. kNN cosine distance to known-class training embeddings
        X_norm = _l2_normalize(X)
        dists, _ = self.knn_index.kneighbors(X_norm, n_neighbors=self.knn_k)
        knn = np.mean(dists, axis=1).astype(np.float32)

        # 4. Minimum class Mahalanobis distance using Ledoit-Wolf precision or diagonal fallback
        diff = X_norm[:, None, :] - self.class_means[None, :, :]  # (N, C, D)
        if self.precision_matrix is not None:
            # dist^2 = sum_i (diff * P)_i * diff_i
            proj = np.einsum("ncd,dd->ncd", diff.astype(np.float64), self.precision_matrix)
            d2 = np.sum(proj * diff.astype(np.float64), axis=2)
        else:
            d2 = np.sum((diff.astype(np.float64) ** 2) * self.diag_inv_var[None, None, :], axis=2)
        maha = np.sqrt(np.maximum(np.min(d2, axis=1), 0.0)).astype(np.float32)

        return {
            "msp": msp,
            "energy": energy,
            "knn": knn,
            "mahalanobis": maha,
        }

    def calib_quantile_scores(self, raw_scores: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Map raw scores to calib normal-rank z-scores with smooth linear tail beyond calib max."""
        out: dict[str, np.ndarray] = {}
        for m, vals in raw_scores.items():
            arr = np.asarray(vals, dtype=np.float64)
            ref = self.calib_sorted_scores.get(m)
            if ref is None or len(ref) == 0:
                out[m] = arr.astype(np.float32)
            else:
                n = float(len(ref))
                lo_u = 0.5 / (n + 1.0)
                hi_u = 1.0 - lo_u
                ranks = np.searchsorted(ref, arr, side="right").astype(np.float64)
                u = np.clip((ranks + 0.5) / (n + 1.0), lo_u, hi_u)
                z = norm.ppf(u)
                iqr = float(np.percentile(ref, 75) - np.percentile(ref, 25))
                scale = max(1e-6, iqr, float(np.std(ref)))
                tail = np.maximum(0.0, arr - float(ref[-1])) / scale
                out[m] = (z + np.minimum(tail, 4.0)).astype(np.float32)
        return out

    def rank_average(
        self,
        raw_scores: dict[str, np.ndarray],
        methods: list[str] | None = None,
    ) -> np.ndarray:
        """Rank-average selected methods using calib empirical quantiles (no hand-tuned weights)."""
        use_methods = methods or self.selected_methods or list(ALL_OPENSET_METHODS)
        q_map = self.calib_quantile_scores(raw_scores)
        stacked = np.stack([q_map[m] for m in use_methods], axis=0)
        return np.mean(stacked, axis=0).astype(np.float32)

    def nearest_neighbors(self, x_vec: np.ndarray, k: int = 3) -> list[dict[str, Any]]:
        """Return nearest known training references for evidence display."""
        x_norm = _l2_normalize(x_vec)
        k_eff = min(k, len(self.train_embs_norm))
        if k_eff == 0:
            return []
        dists, idxs = self.knn_index.kneighbors(x_norm, n_neighbors=k_eff)
        refs = []
        for d, i in zip(dists[0], idxs[0]):
            ii = int(i)
            refs.append(
                {
                    "obs_id": self.train_obs_ids[ii],
                    "species": self.train_labels[ii],
                    "distance": round(float(d), 4),
                }
            )
        return refs


def fit_openset_scorer(
    modality: str,
    head_artifact: ModalityHeadArtifact,
    X_train: np.ndarray,
    y_train: list[str],
    train_obs_ids: list[str],
    train_splits: Iterable[str],
    cfg: AppConfig,
) -> ModalityOpenSetScorer:
    """Fit open-set novelty scorers strictly on train split embeddings."""
    assert_splits_allowed(train_splits, {"train"}, context=f"fit_openset_scorer({modality})")
    if len(X_train) == 0:
        raise ValueError(f"Cannot fit open-set scorer for {modality}: empty train set")

    X_norm = _l2_normalize(X_train)
    oscfg = cfg.openset
    k_eff = min(int(oscfg.knn_k), len(X_norm))
    knn = NearestNeighbors(n_neighbors=k_eff, metric=str(oscfg.knn_metric)).fit(X_norm)

    classes = list(head_artifact.classes)
    dim = X_norm.shape[1]
    class_means = np.zeros((len(classes), dim), dtype=np.float32)
    class_counts: list[int] = []
    residuals: list[np.ndarray] = []

    y_arr = np.asarray(y_train)
    for c_idx, cls_name in enumerate(classes):
        mask = y_arr == cls_name
        cnt = int(np.sum(mask))
        class_counts.append(cnt)
        if cnt > 0:
            mu = np.mean(X_norm[mask], axis=0)
            class_means[c_idx] = mu
            residuals.append(X_norm[mask] - mu[None, :])
        else:
            class_means[c_idx] = np.mean(X_norm, axis=0)

    res_mat = np.concatenate(residuals, axis=0).astype(np.float64) if residuals else X_norm.astype(np.float64)
    min_cnt = min(class_counts) if class_counts else 0
    diag_var = np.var(res_mat, axis=0) + 1e-3
    diag_inv_var = (1.0 / diag_var).astype(np.float64)

    precision_matrix: np.ndarray | None = None
    maha_mode = "diagonal_fallback"
    if (
        str(oscfg.mahalanobis_shrinkage) == "ledoit_wolf"
        and min_cnt >= int(oscfg.mahalanobis_min_samples_per_class)
        and len(res_mat) >= 10
    ):
        try:
            lw = LedoitWolf(assume_centered=True).fit(res_mat)
            precision_matrix = np.asarray(lw.precision_, dtype=np.float64)
            maha_mode = "ledoit_wolf"
        except (np.linalg.LinAlgError, ValueError):
            precision_matrix = None
            maha_mode = "diagonal_fallback"

    return ModalityOpenSetScorer(
        modality=modality,
        head_artifact=head_artifact,
        classes=classes,
        knn_k=k_eff,
        energy_temperature=float(oscfg.energy_temperature),
        train_embs_norm=X_norm,
        train_labels=list(y_train),
        train_obs_ids=list(train_obs_ids),
        knn_index=knn,
        class_means=class_means,
        precision_matrix=precision_matrix,
        diag_inv_var=diag_inv_var,
        mahalanobis_mode=maha_mode,
        threshold=float(oscfg.fallback_novelty_threshold),
    )


def calibrate_openset_thresholds(
    scorer: ModalityOpenSetScorer,
    X_calib: np.ndarray,
    calib_splits: Iterable[str],
    cfg: AppConfig,
    selected_methods: list[str] | None = None,
) -> float:
    """Calibrate empirical rank quantiles & decision threshold strictly on calib known biological rows."""
    assert_splits_allowed(calib_splits, {"calib"}, context=f"calibrate_openset_thresholds({scorer.modality})")

    if selected_methods is not None:
        scorer.selected_methods = list(selected_methods)

    if len(X_calib) == 0:
        scorer.calib_sorted_scores = {}
        scorer.threshold = float(cfg.openset.fallback_novelty_threshold)
        return scorer.threshold

    raw = scorer.score_batch(X_calib)
    scorer.calib_sorted_scores = {m: np.sort(v.astype(np.float32)) for m, v in raw.items()}

    fused = scorer.rank_average(raw, methods=scorer.selected_methods)
    tpr_target = float(np.clip(cfg.openset.calibration_tpr_known, 0.5, 0.99))
    scorer.threshold = round(float(np.quantile(fused, tpr_target)), 4)
    return scorer.threshold
