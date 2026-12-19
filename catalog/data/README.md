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

The full SeasonWatch archive is stored as `catalog/downloads/seasonwatch.zip`. The zip is under GitHub's 100 MB file limit; the uncompressed tables are about 925 MB.

Kaggle copies stored here were downloaded on 19 December 2026 through the public dataset API, without a Kaggle account. Each folder has its own README with the page URL, license note, and row counts.

Refresh or rebuild the open files:

```bash
python catalog/scripts/download_open_data.py
```
