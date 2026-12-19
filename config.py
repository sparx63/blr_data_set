"""Shared configuration for the Beyond the Canopy pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
CACHE = ROOT / "cache"
OUT = ROOT / "outputs"
THEME = ROOT / "app" / "static" / "theme"

for directory in (RAW, CLEAN, CACHE, OUT, OUT / "figures", OUT / "spectrograms", OUT / "narration"):
    directory.mkdir(parents=True, exist_ok=True)

DATA_MODE = "working"  # working | official
SEED = 42
SR = 48000
WIN_S = 3.0
HOP_S = 1.5
HOLDOUT_FRAC = 0.2
CLAP_ID = "laion/clap-htsat-unfused"
DINO_ID = "facebook/dinov2-small"
USE_PRETRAINED = True

# Decision thresholds are overwritten by validation calibration when available.
TH_NOISE = 0.55
TH_NOV = 0.55
NOV_BAND = 0.12
Q_MIN = 0.22
CONFLICT_CONF = 0.50

STATE_COLORS = {
    "KNOWN": "#7dce82",
    "NOVEL": "#e8c872",
    "NOISE": "#8aa0b8",
    "AMBIGUOUS": "#e39a6a",
}

# Nilgiris demo sites used when public records have no GPS.
SITES = [
    {"site": "Ooty_Shola", "lat": 11.4102, "lon": 76.6950, "elevation_m": 2240, "habitat": "shola_forest"},
    {"site": "Avalanche", "lat": 11.3000, "lon": 76.5833, "elevation_m": 2100, "habitat": "montane_grassland"},
    {"site": "Mudumalai", "lat": 11.5623, "lon": 76.5345, "elevation_m": 980, "habitat": "moist_deciduous"},
    {"site": "Pykara", "lat": 11.4540, "lon": 76.5980, "elevation_m": 2080, "habitat": "shola_grassland"},
    {"site": "Coonoor", "lat": 11.3530, "lon": 76.7959, "elevation_m": 1850, "habitat": "tea_forest_edge"},
    {"site": "Sigur", "lat": 11.5167, "lon": 76.7667, "elevation_m": 900, "habitat": "dry_deciduous"},
]

# Cached land-surface temperature and NDVI for demo sites.
# These are habitat context values, not animal detections.
HABITAT_CACHE = {
    "Ooty_Shola": {"lst_c": 14.8, "ndvi": 0.71},
    "Avalanche": {"lst_c": 16.2, "ndvi": 0.58},
    "Mudumalai": {"lst_c": 27.4, "ndvi": 0.64},
    "Pykara": {"lst_c": 15.6, "ndvi": 0.66},
    "Coonoor": {"lst_c": 18.1, "ndvi": 0.52},
    "Sigur": {"lst_c": 29.8, "ndvi": 0.41},
}
