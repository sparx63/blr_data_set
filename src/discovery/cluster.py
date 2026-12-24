"""Per-modality unknown discovery: PCA->HDBSCAN clustering, 2-D UMAP visualization, quality & artefacts."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors

from src.config_loader import AppConfig
from src.schemas import ClusterSummary, ModalityLiteral


def _l2_normalize(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-8)).astype(np.float32)


def _extract_hour(ts: str | None) -> str:
    if not ts:
        return "unknown"
    try:
        return f"{datetime.fromisoformat(str(ts)).hour:02d}"
    except ValueError:
        return "unknown"


def _cramers_v_chi2(ct: pd.DataFrame) -> tuple[float, float, float]:
    """Return (cramers_v, chi2_stat, p_value) for a contingency table."""
    if ct.size == 0 or min(ct.shape) < 2:
        return 0.0, 0.0, 1.0
    chi2, p_val, _, _ = chi2_contingency(ct)
    n = float(ct.values.sum())
    r, k = ct.shape
    denom = n * max(1, min(r, k) - 1)
    v = float(np.sqrt(max(0.0, chi2) / (denom + 1e-9)))
    return round(v, 4), round(float(chi2), 4), round(float(p_val), 6)


def _fit_hdbscan_pca(
    X_norm: np.ndarray,
    pca_dims: int,
    min_cluster_size: int,
    min_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic PCA -> HDBSCAN in a single modality space."""
    n = len(X_norm)
    if n < 3:
        return np.full(n, -1, dtype=int), np.zeros((n, min(2, X_norm.shape[1])), dtype=np.float32)

    eff_pca = min(int(pca_dims), max(2, n - 1), X_norm.shape[1])
    z_pca = PCA(n_components=eff_pca, random_state=int(seed)).fit_transform(X_norm)

    eff_mcs = max(2, min(int(min_cluster_size), max(2, n // 4)))
    eff_ms = max(1, min(int(min_samples), eff_mcs))
    labels = HDBSCAN(min_cluster_size=eff_mcs, min_samples=eff_ms, copy=False).fit_predict(z_pca)

    # If small slice collapses to all -1, retry with min_cluster_size=2, min_samples=1.
    if np.all(labels < 0) and n >= 4:
        labels = HDBSCAN(min_cluster_size=2, min_samples=1, copy=False).fit_predict(z_pca)

    return np.asarray(labels, dtype=int), z_pca.astype(np.float32)


def _project_umap_2d(X_norm: np.ndarray, n_neighbors: int, seed: int) -> np.ndarray:
    """2-D visualization ONLY (separate per modality); falls back to PCA-2D if N < 6 or umap fails."""
    n = len(X_norm)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if n == 1:
        return np.zeros((1, 2), dtype=np.float32)
    if n < 6:
        pts = PCA(n_components=min(2, X_norm.shape[1]), random_state=int(seed)).fit_transform(X_norm)
        if pts.shape[1] == 1:
            pts = np.column_stack([pts[:, 0], np.zeros(n, dtype=np.float32)])
        return pts.astype(np.float32)
    try:
        import umap

        eff_nn = min(int(n_neighbors), max(2, n - 1))
        coords = umap.UMAP(
            n_components=2,
            n_neighbors=eff_nn,
            min_dist=0.1,
            metric="cosine",
            random_state=int(seed),
        ).fit_transform(X_norm)
        return np.asarray(coords, dtype=np.float32)
    except Exception:  # noqa: BLE001
        return PCA(n_components=2, random_state=int(seed)).fit_transform(X_norm).astype(np.float32)


def compute_cluster_artefacts(
    meta_df: pd.DataFrame,
    labels: np.ndarray,
    cfg: AppConfig,
) -> dict[str, Any]:
    """Run Cramér's V + chi-square statistical association tests on (device, site, hour)."""
    ccfg = cfg.clustering
    work = meta_df.copy().reset_index(drop=True)
    work["cl"] = labels
    clustered = work[work["cl"] >= 0]
    cols = ("device", "site", "hour")

    associations: dict[str, dict[str, Any]] = {}
    for col in cols:
        if col not in clustered or clustered["cl"].nunique() < 2 or clustered[col].nunique() < 2:
            associations[col] = {"v": 0.0, "chi2": 0.0, "p_value": 1.0, "flag": False}
            continue
        ct = pd.crosstab(clustered["cl"], clustered[col])
        v, chi2, p_val = _cramers_v_chi2(ct)
        flagged_global = bool(
            v >= float(ccfg.artefact_cramers_v_threshold) and p_val <= float(ccfg.artefact_p_value_max)
        )
        associations[col] = {"v": v, "chi2": chi2, "p_value": p_val, "flag": flagged_global}

    per_cluster: dict[int, dict[str, Any]] = {}
    for cid, grp in clustered.groupby("cl"):
        reasons: list[str] = []
        flagged = False
        for col in cols:
            if col not in grp or len(grp) < 3 or work[col].nunique() <= 1:
                continue
            vc = grp[col].value_counts(normalize=True)
            top_val = str(vc.index[0])
            share = float(vc.iloc[0])
            assoc = associations.get(col, {})
            if share >= float(ccfg.artefact_dominance_share):
                flagged = True
                reasons.append(
                    f"{col}={top_val} ({share:.0%}, CramersV={assoc.get('v', 0.0):.2f}, p={assoc.get('p_value', 1.0):.4f})"
                )
            elif assoc.get("flag") and share >= 0.70:
                flagged = True
                reasons.append(
                    f"{col}={top_val} associated ({share:.0%}, CramersV={assoc['v']:.2f}, p={assoc['p_value']:.4f})"
                )
        per_cluster[int(cid)] = {"artefact_flag": flagged, "reasons": reasons}

    return {"associations": associations, "clusters": per_cluster}


def cluster_modality_space(
    *,
    modality: ModalityLiteral,
    rows: list[dict[str, Any]],
    embeddings: np.ndarray,
    cfg: AppConfig,
    known_ref_embs: np.ndarray | None = None,
    known_ref_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Cluster unfamiliar observations in a single modality space cleanly and build cluster cards."""
    seed = int(cfg.project.seed)
    ccfg = cfg.clustering
    prefix = "aud" if modality == "audio" else "img"

    if len(rows) == 0:
        return {
            "modality_space": modality,
            "n_points": 0,
            "n_clusters": 0,
            "quality": {"silhouette": None, "stability_ari": None, "mean_coherence": None},
            "held_out_eval": {
                "n_labelled": 0,
                "purity": None,
                "ari": None,
                "nmi": None,
                "low_n_warning": "low-n, indicative (n=0 < 30)",
            },
            "artefacts": {"associations": {}, "clusters": {}},
            "cluster_cards": [],
            "assignments": {},
            "umap_points": [],
        }

    X_norm = _l2_normalize(embeddings)
    labels, z_pca = _fit_hdbscan_pca(
        X_norm,
        pca_dims=int(ccfg.pca_n_components),
        min_cluster_size=int(ccfg.hdbscan_min_cluster_size),
        min_samples=int(ccfg.hdbscan_min_samples),
        seed=seed,
    )
    coords_2d = _project_umap_2d(X_norm, n_neighbors=int(ccfg.umap_n_neighbors), seed=seed)

    # Quality metrics: Silhouette + bootstrap ARI stability
    clustered_mask = labels >= 0
    unique_cids = sorted({int(c) for c in labels if c >= 0})
    silhouette_val: float | None = None
    if len(unique_cids) >= 2 and int(np.sum(clustered_mask)) > len(unique_cids):
        silhouette_val = round(float(silhouette_score(z_pca[clustered_mask], labels[clustered_mask])), 4)

    stability_vals: list[float] = []
    if len(rows) >= 6 and len(unique_cids) >= 1:
        rng = np.random.default_rng(seed)
        n = len(rows)
        sub_n = max(4, int(round(0.85 * n)))
        for b in range(int(ccfg.bootstrap_iters)):
            idx = np.sort(rng.choice(n, size=sub_n, replace=False))
            sub_lbls, _ = _fit_hdbscan_pca(
                X_norm[idx],
                pca_dims=int(ccfg.pca_n_components),
                min_cluster_size=int(ccfg.hdbscan_min_cluster_size),
                min_samples=int(ccfg.hdbscan_min_samples),
                seed=seed + b + 1,
            )
            stability_vals.append(float(adjusted_rand_score(labels[idx], sub_lbls)))
    stability_ari = round(float(np.mean(stability_vals)), 4) if stability_vals else None

    # External held-out evaluation vs true_species (when proxy ground truth exists)
    labelled_idx = [
        i
        for i, r in enumerate(rows)
        if r.get("true_species") and str(r["true_species"]).lower() not in {"", "none", "noise"}
    ]
    n_eval = len(labelled_idx)
    purity: float | None = None
    ext_ari: float | None = None
    ext_nmi: float | None = None
    if n_eval >= 2:
        t_lbls = [str(rows[i]["true_species"]).lower() for i in labelled_idx]
        c_lbls = labels[labelled_idx]
        ext_ari = round(float(adjusted_rand_score(t_lbls, c_lbls)), 4)
        ext_nmi = round(float(normalized_mutual_info_score(t_lbls, c_lbls)), 4)
        cl_sub = [(t, int(c)) for t, c in zip(t_lbls, c_lbls) if c >= 0]
        if cl_sub:
            by_c: dict[int, list[str]] = {}
            for t, c in cl_sub:
                by_c.setdefault(c, []).append(t)
            correct = sum(pd.Series(vs).value_counts().iloc[0] for vs in by_c.values())
            purity = round(float(correct / len(cl_sub)), 4)

    # Artefact test
    meta_df = pd.DataFrame(
        [
            {
                "obs_id": r["obs_id"],
                "device": str(r.get("device") or "unknown"),
                "site": str(r.get("site") or "unknown"),
                "hour": _extract_hour(r.get("timestamp")),
            }
            for r in rows
        ]
    )
    artefact_res = compute_cluster_artefacts(meta_df, labels, cfg)

    # Nearest known species helper for cluster cards
    nn_known: NearestNeighbors | None = None
    if known_ref_embs is not None and len(known_ref_embs) > 0:
        nn_known = NearestNeighbors(n_neighbors=1, metric="cosine").fit(_l2_normalize(known_ref_embs))

    cards: list[ClusterSummary] = []
    cluster_coherences: list[float] = []
    card_by_cid: dict[int, ClusterSummary] = {}

    for cid in unique_cids:
        idxs = [i for i, lbl in enumerate(labels) if lbl == cid]
        X_c = X_norm[idxs]
        sim_mat = X_c @ X_c.T
        if len(idxs) > 1:
            triu = sim_mat[np.triu_indices(len(idxs), k=1)]
            coherence = round(float(np.clip(np.mean(triu), 0.0, 1.0)), 4)
        else:
            coherence = 1.0
        cluster_coherences.append(coherence)

        centroid = _l2_normalize(np.mean(X_c, axis=0, keepdims=True))
        sims_to_centroid = (X_c @ centroid.T).ravel()
        rep_order = np.argsort(-sims_to_centroid)[:3]
        rep_ids = [str(rows[idxs[int(k)]]["obs_id"]) for k in rep_order]

        nearest_sp: str | None = None
        nearest_dist: float | None = None
        if nn_known is not None and known_ref_labels:
            dists, nn_i = nn_known.kneighbors(centroid, n_neighbors=1)
            nearest_sp = str(known_ref_labels[int(nn_i[0][0])])
            nearest_dist = round(float(dists[0][0]), 4)

        media_refs: list[str] = []
        for idx_i in rep_order:
            r_obj = rows[idxs[int(idx_i)]]
            if modality == "audio" and r_obj.get("audio") and r_obj["audio"].get("spectrogram_url"):
                media_refs.append(str(r_obj["audio"]["spectrogram_url"]))
            elif modality == "image" and r_obj.get("image"):
                murl = r_obj["image"].get("crop_url") or r_obj["image"].get("file")
                if murl:
                    media_refs.append(str(murl))

        sites = [str(rows[i].get("site") or "") for i in idxs if rows[i].get("site")]
        habs = [str((rows[i].get("habitat") or {}).get("habitat") or "") for i in idxs]
        top_sites = [s for s, _ in pd.Series(sites).value_counts().head(3).items()] if sites else []
        top_habs = [h for h, _ in pd.Series([x for x in habs if x]).value_counts().head(3).items()]

        art = artefact_res["clusters"].get(cid, {"artefact_flag": False, "reasons": []})
        sc_id = f"{prefix}_{cid}"
        card = ClusterSummary(
            cluster_id=sc_id,
            modality_space=modality,
            size=len(idxs),
            coherence=coherence,
            stability_ari=stability_ari,
            artefact_flag=bool(art["artefact_flag"]),
            reasons=list(art["reasons"]),
            nearest_known_species=nearest_sp,
            nearest_known_distance=nearest_dist,
            representative_obs_ids=rep_ids,
            media_refs=media_refs,
            habitats=top_habs,
            top_sites=top_sites,
            sample_obs_ids=[str(rows[i]["obs_id"]) for i in idxs[:8]],
        )
        cards.append(card)
        card_by_cid[cid] = card

    assignments: dict[str, dict[str, Any]] = {}
    umap_points: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        cid = int(labels[i])
        oid = str(r["obs_id"])
        matched_card: ClusterSummary | None = card_by_cid.get(cid)
        assignments[oid] = {
            "cluster_id": matched_card.cluster_id if matched_card else None,
            "modality_space": modality,
            "size": matched_card.size if matched_card else 0,
            "coherence": matched_card.coherence if matched_card else 0.0,
            "artefact_flag": matched_card.artefact_flag if matched_card else False,
            "reasons": list(matched_card.reasons) if matched_card else [],
        }
        umap_points.append(
            {
                "obs_id": oid,
                "modality_space": modality,
                "x": round(float(coords_2d[i, 0]), 5),
                "y": round(float(coords_2d[i, 1]), 5),
                "cluster_id": matched_card.cluster_id if matched_card else None,
                "artefact_flag": bool(matched_card.artefact_flag) if matched_card else False,
                "state": str(r["state"]),
                "priority": float(r.get("investigation_priority", 0.5)),
            }
        )

    return {
        "modality_space": modality,
        "n_points": len(rows),
        "n_clusters": len(cards),
        "quality": {
            "silhouette": silhouette_val,
            "stability_ari": stability_ari,
            "mean_coherence": round(float(np.mean(cluster_coherences)), 4) if cluster_coherences else None,
        },
        "held_out_eval": {
            "n_labelled": n_eval,
            "purity": purity,
            "ari": ext_ari,
            "nmi": ext_nmi,
            "low_n_warning": f"low-n, indicative (n={n_eval} < 30)" if n_eval < 30 else None,
        },
        "artefacts": artefact_res,
        "cluster_cards": cards,
        "assignments": assignments,
        "umap_points": umap_points,
    }
