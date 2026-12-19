# Local data

These folders hold the open tables that fit in this repository.

| Folder | Life | What is inside | Rows checked on 19 December 2026 |
|---|---|---|---|
| `plants_forests/seasonwatch/` | Plants and forests | Nilgiris SeasonWatch occurrences and measurements, plus dataset metadata | 4,343 occurrences; 43,430 measurements |
| `plants_forests/modis_nilgiris/` | Plants and forests | MODIS NDVI and EVI for six Nilgiris sites, 2023-01-01 to 2026-11-17 | 1,080 rows |
| `birds/soib_2026/` | Birds | State of India's Birds 2026 national, state, protected-area, and habitat tables | 44 files |
| `animals/camtrapasia/` | Animals | CamTrapAsia captures, metadata, and traits | 4,554 capture rows; 239 studies; 374 trait rows |
| `animals/western_ghats_mammals/` | Animals | Western Ghats mammal Darwin Core archive | 4,139 occurrence rows |
| `animals/anamalai_frugivory/` | Mixed | Anamalai trees, birds, and mammals | 2,640 occurrence rows |
| `birds/kerala_bird_atlas_csv/` | Birds | Kerala Bird Atlas CSV conversion from Kaggle | 300,882 records; 492 names; 361 species details |
| `plants_forests/flora_of_kerala/` | Plants and forests | Flora of Kerala observations and plant info | 384 observations; 251 plant-info rows |
| `plants_forests/wii_herbarium/` | Plants and forests | WII herbarium Darwin Core archive from the Kaggle mirror | 4,591 occurrence rows |
| `plants_forests/forest_cover_india_2019/` | Plants and forests | State forest cover for 2019 and 1987-2013 | 37 state rows in each spreadsheet |
| `plants_forests/india_forest_cover_compilation/` | Plants and forests | Secondary India forest-cover compilation | 18 national rows; 36 state rows |
| `mixed/protected_areas_india/` | Mixed | Protected Areas of India as of January 2023 | 998 rows |
| `mixed/fsd50k/` | Mixed | FSD50K ground truth, clip metadata, and documentation | 40,966 dev clips; 10,231 eval clips; 200 classes |
| `mixed/audioset/` | Mixed | AudioSet class labels, ontology, eval segments, and balanced train segments | 527 classes; 20,371 eval rows; 22,160 balanced-train rows |
| `mixed/fsc22/` | Mixed | FSC22 metadata CSV | 2,025 rows; 27 classes |
| `mixed/animalspeak/` | Mixed | AnimalSpeak caption sample | 500 rows |
| `mixed/esc50/` | Mixed | Pointer to the existing ESC-50 copy under `data/raw/ESC-50-master/` | 2,000 WAV files; 2,000 metadata rows |
| `mixed/open_meteo_nilgiris/` | Mixed | Open-Meteo daily weather for six Nilgiris sites in 2024 | 2,196 rows |
| `animals/wcs_camera_traps/` | Animals | WCS Camera Traps annotation zip, species list, and splits | species list 676 rows; splits train 2,507, val 313, test 314 |
| `animals/swg_camera_traps/` | Animals | SWG Camera Traps annotation zip and class list | 120 class rows |
| `animals/snapshot_serengeti/` | Animals | Snapshot Serengeti species list and seasons 1-6 splits | 61 species rows; train 179, val 46 |
| `animals/caltech_camera_traps/` | Animals | Pointer to the existing Caltech annotation zip and working image subset | zip 9,013,179 bytes; 180 working JPEG frames |

The full SeasonWatch archive is stored as `catalog/downloads/seasonwatch.zip`. The zip is under GitHub's 100 MB file limit; the uncompressed tables are about 925 MB.

WCS and SWG annotation zips are stored because the unpacked JSON files exceed GitHub's 100 MB limit. Snapshot Serengeti combined annotation archives also exceed that limit and were not stored. Audio for FSD50K, FSC22, BirdSet, and the Kaggle competitions was not stored.

Kaggle copies stored here were downloaded on 19 December 2026 through the public dataset API, without a Kaggle account. Each folder has its own README with the page URL, license note, and row counts.

Refresh or rebuild the open files:

```bash
python catalog/scripts/download_open_data.py
```
