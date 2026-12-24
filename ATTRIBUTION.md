# Data, Model & Open-Source Attribution

All code, configs, and original benchmarks are provided for Ooty Hacks 2026 Mission 02. External datasets and models remain under their respective upstream licences and MUST be attributed cleanly when redistributed.

## Bundled Curated Media & Proxy Datasets
- **Full Per-File Media Attribution Table:** [`media/ATTRIBUTION.csv`](media/ATTRIBUTION.csv)
- **Full Source Audit & API Terms:** [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md)
- **ESC-50 Environmental Audio (`CC BY-NC 3.0` / Freesound `CC0`, `CC BY`):** Used as proxy wildlife/noise acoustic clips. Site names (`Sigur`, `Avalanche`, `Ooty_Shola`, `Pykara`, `Coonoor`, `Mudumalai`) are synthetic demo labels, never original recording locations.
- **LILA BC Caltech Camera Traps (`CDLA-Permissive-1.0`):** Used as proxy camera-trap frames with MegaDetector crops.
- **Xeno-canto API v3 Recordings (`CC` licences without `ND`):** `42` curated real avian recordings documented per-ID with recordist and licence in [`outputs/twist_u1_eval.json`](outputs/twist_u1_eval.json) and [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md).
- **iNaturalist Nilgiris Research-Grade Extension (`CC0` / `CC BY` / `CC BY-NC` / `CC BY-SA`):** Kept explicitly flagged (`is_camera_trap=false`).
- **Satellite Context (`MODIS` / `Open-Meteo`):** Macro-habitat covariates (`can_detect_animals: false`).

## Pretrained Foundation Models (Frozen Feature Extraction Only)
- **CLAP** (`laion/clap-htsat-unfused`) — primary bioacoustic open-set embedding backbone.
- **BirdNET 3.0** — biological-vs-non-biological acoustic gate & bird call hints.
- **BioCLIP 2** (`imageomics/bioclip-2`) — visual wildlife embedding backbone.
- **MegaDetector MDV5A** (`megadetector`) — animal/person/vehicle bounding-box detector with low-quality empty-frame ambiguity safeguards.
