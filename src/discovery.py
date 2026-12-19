"""Cluster unfamiliar observations and flag recorder/site artefacts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def cramers_v(ct: pd.DataFrame) -> float:
    if ct.size == 0 or min(ct.shape) < 2:
        return 0.0
    chi2 = chi2_contingency(ct)[0]
    n = ct.values.sum()
    r, k = ct.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1) + 1e-9)))


def discover(embeddings: np.ndarray, min_cluster: int = 5):
    if len(embeddings) < 4:
        labels = np.full(len(embeddings), -1)
        coords = np.zeros((len(embeddings), 2))
        return labels, coords
    try:
        import umap

        n_neighbors = min(15, max(2, len(embeddings) - 1))
        z10_dim = min(10, max(2, len(embeddings) - 2))
        z10 = umap.UMAP(
            n_components=z10_dim,
            n_neighbors=n_neighbors,
            min_dist=0.0,
            metric="cosine",
            random_state=42,
        ).fit_transform(embeddings)
        z2 = umap.UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            min_dist=0.1,
            metric="cosine",
            random_state=42,
        ).fit_transform(embeddings)
    except Exception as exc:  # noqa: BLE001
        print(f"UMAP failed, using PCA: {exc}")
        from sklearn.decomposition import PCA

        z2 = PCA(n_components=2, random_state=42).fit_transform(embeddings)
        z10 = z2
    try:
        import hdbscan

        labels = hdbscan.HDBSCAN(min_cluster_size=min(min_cluster, max(3, len(embeddings) // 8)), min_samples=2).fit_predict(z10)
    except Exception as exc:  # noqa: BLE001
        print(f"HDBSCAN failed, using DBSCAN: {exc}")
        from sklearn.cluster import DBSCAN

        labels = DBSCAN(eps=0.8, min_samples=3).fit_predict(z10)
    return labels, z2


def artefact_flags(df: pd.DataFrame, labels: np.ndarray, cols=("device", "site", "hour"), v_thr: float = 0.6) -> dict:
    flags = {}
    work = df.copy()
    work["cl"] = labels
    clustered = work[work["cl"] >= 0]
    for col in cols:
        if col not in clustered or clustered["cl"].nunique() < 2 or clustered[col].nunique() < 2:
            continue
        value = cramers_v(pd.crosstab(clustered["cl"], clustered[col]))
        flags[col] = {"v": value, "flag": bool(value > v_thr)}
    cluster_flags = {}
    for cid, group in clustered.groupby("cl"):
        flagged = False
        reasons = []
        for col in cols:
            if col not in group:
                continue
            share = float(group[col].value_counts(normalize=True).iloc[0])
            if share >= 0.85 and group[col].nunique() >= 1 and len(group) >= 4:
                # Dominated by one device/site/hour.
                if df[col].nunique() > 1:
                    flagged = True
                    reasons.append(f"{col}={group[col].iloc[0]} ({share:.0%})")
        cluster_flags[int(cid)] = {"artefact_flag": flagged, "reasons": reasons}
    return {"associations": flags, "clusters": cluster_flags}
