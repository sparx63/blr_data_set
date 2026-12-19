"""Satellite habitat context. Thermal layers describe land surface, not animals."""

from __future__ import annotations

import pandas as pd

import config as cfg


def lookup(site: str) -> dict:
    cache = cfg.HABITAT_CACHE.get(site, {"lst_c": 20.0, "ndvi": 0.5})
    site_meta = next((s for s in cfg.SITES if s["site"] == site), cfg.SITES[0])
    return {
        "lst_c": float(cache["lst_c"]),
        "ndvi": float(cache["ndvi"]),
        "elevation_m": float(site_meta["elevation_m"]),
        "habitat": site_meta["habitat"],
        "source": "cached MODIS-like LST and NDVI for Nilgiris demo sites",
        "note": "Satellite thermal pixels are ~100 m to 1 km and cannot detect individual animals.",
    }


def build_prior(df: pd.DataFrame, classes: list[str], alpha: float = 1.0) -> dict:
    """P(species | habitat) with Laplace smoothing, fit on training rows only."""
    train = df[(df["split"] == "train") & (~df["is_noise"]) & (df["species"] != "conflict")]
    table = {}
    habitats = sorted(df["habitat"].dropna().unique())
    for habitat in habitats:
        counts = {c: alpha for c in classes}
        subset = train[train["habitat"] == habitat]
        for species, n in subset["species"].value_counts().items():
            if species in counts:
                counts[species] += float(n)
        total = sum(counts.values())
        table[habitat] = {c: counts[c] / total for c in classes}
    table["_default"] = {c: 1.0 / max(len(classes), 1) for c in classes}
    return table


def plausibility(species: str, habitat: str, prior: dict, lst_c: float, ndvi: float) -> float:
    dist = prior.get(habitat, prior["_default"])
    base = float(dist.get(species, 0.0))
    peak = max(dist.values()) if dist else 1.0
    relative = base / (peak + 1e-9)
    # Soft habitat checks: high-elevation shola should not look like hot dry plains.
    climate = 1.0
    if habitat in {"shola_forest", "montane_grassland", "shola_grassland"} and lst_c > 26:
        climate = 0.7
    if habitat == "dry_deciduous" and ndvi < 0.35:
        climate *= 0.9
    return float(max(0.05, min(1.0, relative * climate)))


def eco_anomaly(confidence: float, plaus: float) -> float:
    if confidence >= 0.6 and plaus < 0.45:
        return 1.0
    return float(max(0.0, 0.6 - plaus))
