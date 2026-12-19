# Biodiversity source catalogue

This folder is the classified library of forest, plant, bird, and animal sources for the Ooty / Nilgiris work in this repository.

The Beyond the Canopy app remains in the repository root. This catalogue sits beside it and does not replace the hackathon pipeline.

## What is stored here

Small open tables are in [`data/`](data/README.md):

- SeasonWatch tree phenology for the Nilgiris bounding box
- MODIS NDVI and EVI for the six Nilgiris demo sites
- State of India's Birds 2026 result tables
- CamTrapAsia captures, study metadata, and species traits
- Western Ghats mammal occurrences
- Anamalai fruiting-tree, bird, and mammal records
- Kerala Bird Atlas CSV conversion from Kaggle
- Flora of Kerala observations, WII herbarium specimens, and India forest-cover spreadsheets
- Protected Areas of India, including Mudumalai and Mukurthi
- FSD50K ground-truth and clip metadata
- AudioSet class labels, ontology, evaluation segments, and balanced training segments
- FSC22 metadata
- A 500-row AnimalSpeak caption sample
- WCS Camera Traps annotation zip, species list, and splits
- SWG Camera Traps annotation zip and class list
- Snapshot Serengeti species list and train/val split
- Open-Meteo daily weather for the six Nilgiris demo sites in 2024

ESC-50 and the Caltech Camera Traps annotation zip were already stored for the Beyond the Canopy demo. Catalogue folders [`data/mixed/esc50/`](data/mixed/esc50/README.md) and [`data/animals/caltech_camera_traps/`](data/animals/caltech_camera_traps/README.md) point at those existing files.

Large archives stay with their publishers. [`scripts/download_open_data.py`](scripts/download_open_data.py) fetches the open files that can be refreshed without an account, including the full SeasonWatch Darwin Core archive into [`downloads/seasonwatch.zip`](downloads/seasonwatch.zip).

The comparison of plan datasets with this repository is in [`PLAN_DATASETS.md`](PLAN_DATASETS.md).

## Classification

Every source is tagged on six axes: life, record type, place, season, access, and storage. The human-readable index is [`CLASSIFICATION.md`](CLASSIFICATION.md). The same records are in [`sources.csv`](sources.csv) and [`sources.json`](sources.json).

```bash
python catalog/scripts/list_sources.py --life birds --scope india
python catalog/scripts/download_open_data.py
python catalog/scripts/build_index.py
```

## Practical core for the Nilgiris

- Forest through the year: MODIS NDVI/EVI locally, or Sentinel-2 with the JRC Global Forest Cover mask
- Trees and seasons: SeasonWatch
- Birds: State of India's Birds, plus eBird after access is granted
- Animals: Western Ghats mammal records, Anamalai frugivory records, and CamTrapAsia
- Kerala dry and wet seasons: Kerala Bird Atlas CSV conversion stored in this catalogue. The Dryad archive still asks for a login.
- Western Ghats bird audio: BirdCLEF 2024 on Kaggle, after sign-in and the competition rules
- Multi-taxa soundscapes: BirdCLEF+ 2025 on Kaggle, after sign-in and the competition rules
- Noise and forest sound labels: ESC-50 locally, plus FSD50K, AudioSet, and FSC22 metadata stored in this catalogue
- Camera-trap metadata: WCS and SWG annotation zips, Snapshot Serengeti species and splits, Caltech annotations already stored for the demo, and CamTrapAsia tables
- Ecological context: Open-Meteo daily sample for the six Nilgiris sites; GBIF Backbone, IUCN assessments, SRTM, and WorldClim stay with their publishers

Kaggle dataset pages were checked on 19 December 2026. Small tables that the public Kaggle API returned without an account are stored under `data/`. The website download URL redirected to a login page. Large Kaggle extracts, including the 15.84 GB India eBird file, the 23.43 GB BirdCLEF 2024 audio, the 12.38 GB BirdCLEF+ 2025 audio, and the 61.55 GB RFCx audio, stay on Kaggle.

BioCLIP 2 is catalogued as a model, not as an observation table. Its training dataset, TreeOfLife-200M, is catalogued separately.

## India seasons

Local seasonal labels use the monsoon calendar:

| Season | Months |
|---|---|
| Winter | December-February |
| Summer | March-May |
| Southwest monsoon | June-September |
| Northeast monsoon | October-November |

Citations and licenses are in [`CITATIONS.md`](CITATIONS.md).
