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

Large archives stay with their publishers. [`scripts/download_open_data.py`](scripts/download_open_data.py) fetches the open files that can be refreshed without an account, including the full SeasonWatch Darwin Core archive into [`downloads/seasonwatch.zip`](downloads/seasonwatch.zip).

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

Kaggle dataset pages were checked on 19 December 2026. Small tables that the public Kaggle API returned without an account are stored under `data/`. The website download URL redirected to a login page. Large Kaggle extracts, including the 15.84 GB India eBird file and the 23.43 GB BirdCLEF audio, stay on Kaggle.

## India seasons

Local seasonal labels use the monsoon calendar:

| Season | Months |
|---|---|
| Winter | December-February |
| Summer | March-May |
| Southwest monsoon | June-September |
| Northeast monsoon | October-November |

Citations and licenses are in [`CITATIONS.md`](CITATIONS.md).
