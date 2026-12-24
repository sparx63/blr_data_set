"""Bounded ecological prior P(species | site, habitat, elevation, season) grounded in catalog tables."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config_loader import AppConfig
from src.openset.scores import assert_splits_allowed
from src.schemas import HabitatContext

MAX_ALLOWED_PRIOR_WEIGHT = 0.25
THERMAL_GUARDRAIL_NOTE = "Satellite LST and NDVI describe habitat context only and cannot detect individual animals."


def _season_from_timestamp(ts: str | None) -> str:
    """Map ISO timestamp to India Nilgiris season labels matching catalog/modis_nilgiris."""
    if not ts:
        return "winter"
    try:
        month = datetime.fromisoformat(str(ts)).month
    except ValueError:
        return "winter"
    if month in (1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "summer"
    if month in (6, 7, 8, 9):
        return "southwest_monsoon"
    return "northeast_monsoon"


def _elevation_band(elev_m: float | None) -> str:
    if elev_m is None or np.isnan(elev_m):
        return "mid"
    val = float(elev_m)
    if val < 1200.0:
        return "low"
    if val <= 1800.0:
        return "mid"
    return "montane"


def _load_catalog_telemetry(catalog_dir: Path) -> dict[str, Any]:
    """Load real site climate/vegetation telemetry from MODIS Nilgiris + Open-Meteo catalog tables."""
    modis_path = catalog_dir / "data" / "plants_forests" / "modis_nilgiris" / "modis_nilgiris_ndvi_evi.csv"
    meteo_path = catalog_dir / "data" / "mixed" / "open_meteo_nilgiris" / "open_meteo_nilgiris_2024_daily.csv"
    soib_path = catalog_dir / "data" / "birds" / "soib_2026" / "SoIB_2026_Tamil_Nadu_v0.csv"
    wgm_path = catalog_dir / "data" / "animals" / "western_ghats_mammals" / "occurrence.txt"

    ndvi_by_site_season: dict[tuple[str, str], float] = {}
    evi_by_site_season: dict[tuple[str, str], float] = {}
    ndvi_by_site: dict[str, float] = {}
    evi_by_site: dict[str, float] = {}
    lst_by_site_season: dict[tuple[str, str], float] = {}
    lst_by_site: dict[str, float] = {}
    elev_by_site: dict[str, float] = {}
    sources: list[str] = []

    if modis_path.exists():
        mod = pd.read_csv(modis_path)
        mod = mod[mod["valid"] == True] if "valid" in mod.columns else mod
        nd = mod[mod["band"].astype(str).str.contains("NDVI", case=False, na=False)]
        ev = mod[mod["band"].astype(str).str.contains("EVI", case=False, na=False)]
        for (site, season), grp in nd.groupby(["site", "india_season"]):
            ndvi_by_site_season[(str(site), str(season))] = round(float(grp["scaled_value"].mean()), 4)
        for site, grp in nd.groupby("site"):
            ndvi_by_site[str(site)] = round(float(grp["scaled_value"].mean()), 4)
        for (site, season), grp in ev.groupby(["site", "india_season"]):
            evi_by_site_season[(str(site), str(season))] = round(float(grp["scaled_value"].mean()), 4)
        for site, grp in ev.groupby("site"):
            evi_by_site[str(site)] = round(float(grp["scaled_value"].mean()), 4)
        sources.append("modis_nilgiris_ndvi_evi")

    if meteo_path.exists():
        om = pd.read_csv(meteo_path)
        om["india_season"] = om["date"].map(_season_from_timestamp)
        for (site, season), grp in om.groupby(["site", "india_season"]):
            lst_by_site_season[(str(site), str(season))] = round(float(grp["temperature_2m_mean_c"].mean()), 2)
        for site, grp in om.groupby("site"):
            lst_by_site[str(site)] = round(float(grp["temperature_2m_mean_c"].mean()), 2)
            elev_by_site[str(site)] = round(float(grp["elevation_m"].mean()), 1)
        sources.append("open_meteo_nilgiris")

    if soib_path.exists():
        sources.append("soib_2026_Tamil_Nadu")
    if wgm_path.exists():
        sources.append("western_ghats_mammals")

    return {
        "ndvi_by_site_season": ndvi_by_site_season,
        "evi_by_site_season": evi_by_site_season,
        "ndvi_by_site": ndvi_by_site,
        "evi_by_site": evi_by_site,
        "lst_by_site_season": lst_by_site_season,
        "lst_by_site": lst_by_site,
        "elev_by_site": elev_by_site,
        "source_str": " + ".join(sources) if sources else "train_manifest_only",
    }


@dataclass
class EcologicalPriorModel:
    """Hierarchical Laplace-smoothed P(species | site, habitat, elevation_band, season) fit on train only."""

    classes: list[str]
    telemetry: dict[str, Any]
    full_counts: dict[tuple[str, str, str, str], dict[str, float]]
    site_hab_counts: dict[tuple[str, str], dict[str, float]]
    habitat_counts: dict[str, dict[str, float]]
    elev_counts: dict[str, dict[str, float]]
    season_counts: dict[str, dict[str, float]]
    global_dist: dict[str, float]
    max_weight: float

    def _norm_counts(self, counts: dict[str, float] | None, alpha: float = 0.5) -> dict[str, float]:
        if not self.classes:
            return {}
        base = {c: alpha + float((counts or {}).get(c, 0.0)) for c in self.classes}
        tot = sum(base.values())
        return {c: v / tot for c, v in base.items()}

    def context_distribution(
        self,
        *,
        site: str | None = None,
        habitat: str | None = None,
        elevation_m: float | None = None,
        timestamp: str | None = None,
        season: str | None = None,
        candidate_classes: list[str] | None = None,
    ) -> dict[str, float]:
        """Compute hierarchical smoothed P(species | site, habitat, elevation, season)."""
        s_key = str(site or "").strip()
        h_key = str(habitat or "").strip()
        seas = str(season or _season_from_timestamp(timestamp))
        elev = _elevation_band(elevation_m if elevation_m is not None else self.telemetry["elev_by_site"].get(s_key))

        d_full = self._norm_counts(self.full_counts.get((s_key, h_key, elev, seas)), alpha=0.25)
        d_sh = self._norm_counts(self.site_hab_counts.get((s_key, h_key)), alpha=0.5)
        d_hab = self._norm_counts(self.habitat_counts.get(h_key), alpha=0.5)
        d_elev = self._norm_counts(self.elev_counts.get(elev), alpha=0.5)
        d_seas = self._norm_counts(self.season_counts.get(seas), alpha=0.5)

        n_full = sum((self.full_counts.get((s_key, h_key, elev, seas)) or {}).values())
        n_sh = sum((self.site_hab_counts.get((s_key, h_key)) or {}).values())
        # Smooth interpolation weights favoring exact context as training evidence accumulates.
        w_full = min(0.50, n_full / (n_full + 6.0))
        w_sh = min(0.25, n_sh / (n_sh + 6.0))
        w_hab = 0.35
        w_elev = 0.15
        w_seas = 0.10
        w_glob = 0.10

        raw: dict[str, float] = {}
        target_classes = candidate_classes or self.classes
        for c in target_classes:
            raw[c] = max(
                1e-4,
                w_full * d_full.get(c, 0.0)
                + w_sh * d_sh.get(c, 0.0)
                + w_hab * d_hab.get(c, 0.0)
                + w_elev * d_elev.get(c, 0.0)
                + w_seas * d_seas.get(c, 0.0)
                + w_glob * self.global_dist.get(c, 1.0 / max(1, len(self.classes))),
            )
        tot = sum(raw.values())
        return {c: v / tot for c, v in raw.items()}

    def adjust_posteriors(
        self,
        posteriors: dict[str, float],
        *,
        site: str | None = None,
        habitat: str | None = None,
        elevation_m: float | None = None,
        timestamp: str | None = None,
        weight: float | None = None,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Apply bounded soft adjustment (never > 0.25 weight, never zeroing any class).

        Returns (adjusted_posteriors, prior_distribution).
        """
        if not posteriors:
            return {}, {}
        w_req = self.max_weight if weight is None else float(weight)
        w = float(np.clip(w_req, 0.0, MAX_ALLOWED_PRIOR_WEIGHT))

        prior = self.context_distribution(
            site=site,
            habitat=habitat,
            elevation_m=elevation_m,
            timestamp=timestamp,
            candidate_classes=list(posteriors.keys()),
        )
        blended = {c: (1.0 - w) * max(0.0, float(posteriors[c])) + w * float(prior[c]) for c in posteriors}
        tot = sum(blended.values())
        if tot <= 1e-12:
            uni = 1.0 / len(blended)
            return {c: uni for c in blended}, prior
        return {c: float(v / tot) for c, v in blended.items()}, prior

    def score_context(
        self,
        *,
        species: str | None,
        confidence: float,
        site: str | None = None,
        habitat: str | None = None,
        elevation_m: float | None = None,
        timestamp: str | None = None,
    ) -> tuple[HabitatContext, str, str]:
        """Compute HabitatContext contract object plus plain-language plausibility flag & explanation."""
        s_key = str(site or "Ooty_Shola").strip() or "Ooty_Shola"
        h_key = str(habitat or "unknown_habitat").strip() or "unknown_habitat"
        seas = _season_from_timestamp(timestamp)

        elev = (
            float(elevation_m)
            if elevation_m is not None and not np.isnan(elevation_m)
            else float(self.telemetry["elev_by_site"].get(s_key, 1500.0))
        )
        ndvi = float(
            self.telemetry["ndvi_by_site_season"].get((s_key, seas), self.telemetry["ndvi_by_site"].get(s_key, 0.55))
        )
        evi = float(
            self.telemetry["evi_by_site_season"].get((s_key, seas), self.telemetry["evi_by_site"].get(s_key, 0.35))
        )
        lst_c = float(
            self.telemetry["lst_by_site_season"].get((s_key, seas), self.telemetry["lst_by_site"].get(s_key, 18.0))
        )

        prior = self.context_distribution(
            site=s_key,
            habitat=h_key,
            elevation_m=elev,
            timestamp=timestamp,
            season=seas,
        )
        if species and species in prior and prior:
            peak = max(prior.values())
            rel = float(prior[species] / max(1e-9, peak))
        else:
            rel = 0.5

        climate_factor = 1.0
        if "shola" in h_key and lst_c > 26.0:
            climate_factor = 0.8
        elif "deciduous" in h_key and ndvi < 0.30:
            climate_factor = 0.9

        plausibility = round(float(np.clip(rel * climate_factor, 0.05, 1.0)), 4)
        if species is not None and confidence >= 0.60 and plausibility < 0.45:
            eco_anom = 1.0
        else:
            eco_anom = round(float(np.clip(0.65 - plausibility, 0.0, 1.0)), 4)

        if species is None:
            flag = "unassigned_context"
            flag_text = (
                f"Site {s_key} ({h_key}, {round(elev)}m, {seas}): NDVI={ndvi:.2f}, EVI={evi:.2f}, "
                f"mean temp={lst_c:.1f}C. {THERMAL_GUARDRAIL_NOTE}"
            )
        elif plausibility >= 0.60:
            flag = "ecologically_plausible"
            flag_text = (
                f"'{species}' is plausible for {s_key} ({h_key}, {round(elev)}m, {seas}; "
                f"plausibility={plausibility:.2f}, NDVI={ndvi:.2f}, temp={lst_c:.1f}C). "
                f"{THERMAL_GUARDRAIL_NOTE}"
            )
        else:
            flag = "habitat_or_elevation_anomaly"
            flag_text = (
                f"Unusual site/habitat pairing for '{species}' at {s_key} ({h_key}, {round(elev)}m, {seas}; "
                f"plausibility={plausibility:.2f}); soft prior applied without excluding detection. "
                f"{THERMAL_GUARDRAIL_NOTE}"
            )

        ctx = HabitatContext(
            habitat=h_key,
            elevation_m=round(elev, 1),
            lst_c=round(lst_c, 2),
            ndvi=round(ndvi, 4),
            evi=round(evi, 4),
            season=seas,
            plausibility=plausibility,
            eco_anomaly=eco_anom,
            source=self.telemetry["source_str"],
            can_detect_animals=False,
            note=THERMAL_GUARDRAIL_NOTE,
        )
        return ctx, flag, flag_text


def fit_ecological_prior(
    manifest_df: pd.DataFrame,
    classes: list[str],
    cfg: AppConfig,
    project_root: Path | None = None,
) -> EcologicalPriorModel:
    """Build catalog-grounded ecological prior fit strictly on known biological train rows."""
    root = project_root or Path(__file__).resolve().parents[2]
    catalog_dir = cfg.paths.resolve(cfg.paths.catalog_dir, root=root)
    telemetry = _load_catalog_telemetry(catalog_dir)

    train_bio = manifest_df[
        (manifest_df["split"] == "train")
        & (manifest_df["is_labelled"] == True)
        & (~manifest_df["is_noise"].astype(bool))
    ]
    assert_splits_allowed(train_bio["split"].tolist(), {"train"}, context="fit_ecological_prior")

    class_set = set(classes)
    full_counts: dict[tuple[str, str, str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    site_hab_counts: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    habitat_counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    elev_counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    season_counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    global_counts: dict[str, float] = {c: 0.5 for c in classes}

    for _, row in train_bio.iterrows():
        sp = str(row.get("species_label") or "").strip().lower()
        if sp not in class_set:
            continue
        site = str(row.get("site") or "").strip()
        hab = str(row.get("habitat") or "").strip()
        seas = _season_from_timestamp(row.get("timestamp"))
        elev_val = row.get("elevation")
        elev_band = _elevation_band(float(elev_val) if pd.notna(elev_val) else None)

        full_counts[(site, hab, elev_band, seas)][sp] += 1.0
        site_hab_counts[(site, hab)][sp] += 1.0
        habitat_counts[hab][sp] += 1.0
        elev_counts[elev_band][sp] += 1.0
        season_counts[seas][sp] += 1.0
        global_counts[sp] += 1.0

    tot = sum(global_counts.values())
    global_dist = {c: v / tot for c, v in global_counts.items()} if tot > 0 else {}
    max_w = min(float(cfg.fusion.habitat_prior_weight), MAX_ALLOWED_PRIOR_WEIGHT)

    return EcologicalPriorModel(
        classes=sorted(classes),
        telemetry=telemetry,
        full_counts={k: dict(v) for k, v in full_counts.items()},
        site_hab_counts={k: dict(v) for k, v in site_hab_counts.items()},
        habitat_counts={k: dict(v) for k, v in habitat_counts.items()},
        elev_counts={k: dict(v) for k, v in elev_counts.items()},
        season_counts={k: dict(v) for k, v in season_counts.items()},
        global_dist=global_dist,
        max_weight=max_w,
    )
