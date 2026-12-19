# Plan datasets compared with this repository

Checked on 19 December 2026 against `PLAN-1.md` and `PLAN-2.md`, the catalogue, and the files on disk. A catalogue link is not the same as stored data.

| Plan dataset | Already classified | Already stored | Action taken |
|---|---|---|---|
| BirdCLEF+ 2025 | No | No | Added catalogue record `birdclef-2025`. Kaggle data page lists 38,295 files and 12.38 GB, license CC BY-NC-SA 4.0. Download needs a Kaggle sign-in and the competition rules, so no files were stored. |
| BirdCLEF 2024 | Yes, `birdclef-2024` | No | Left the existing record. Data page lists 32,907 files and 23.43 GB. Competition login and rules are required, so no files were stored. |
| Xeno-canto | Yes, `xeno-canto` | No | Left the existing bird-sound record and noted that API v3 requires a registered key. A request without a key returned HTTP 401. No audio is stored. The plans describe Xeno-canto as multi-taxa; this catalogue keeps it as bird sounds, matching the publisher collection. |
| BirdSet | No | No | Added catalogue record `birdset`. Hugging Face card license is CC BY-NC 4.0. Split sizes on the card include XCL at 484 GB, so audio was not stored. |
| BEANS | No | No | Added catalogue record `beans`. The GitHub README says a full download needs about 300 GB and that some components need a Kaggle token. Benchmark code is MIT. Files were not stored. |
| RFCx Species Audio Detection | No | No | Added catalogue record `rfcx-species-audio-detection`. Kaggle data page lists 6,786 files and 61.55 GB. License is Subject to Competition Rules. No files were stored. |
| AnimalSpeak | No | No | Added catalogue record `animalspeak` and stored a 500-row sample. The full `AnimalSpeak_limited.csv` has 894,256 rows and 241,412,019 bytes, over GitHub's 100 MB limit. |
| ESC-50 | No | Yes, under `data/raw/ESC-50-master/` | Added catalogue record `esc-50` and a catalogue README that points at the existing copy. Checked copy: 2,000 WAV files and 2,000 metadata rows. Audio was not copied again. |
| FSC22 | No | No | Added catalogue record `fsc22` and stored the metadata CSV. Checked file: 2,025 rows, 27 classes, 75 clips per class. IEEE DataPort lists the audio archive at 1.25 GB, so audio was not stored. |
| FSD50K | No | No | Added catalogue record `fsd50k` and stored the ground-truth, metadata, and documentation files. Checked ground truth: 40,966 dev rows and 10,231 eval rows. Audio archives are multi-gigabyte and were not stored. |
| AudioSet | No | No | Added catalogue record `audioset` and stored class labels, ontology, eval segments, and balanced train segments. Checked eval rows: 20,371. Checked balanced-train rows: 22,160. The unbalanced train CSV is 101,468,408 bytes and was not stored. |
| WCS Camera Traps | No as its own record; LILA portal was already classified | No | Added catalogue record `wcs-camera-traps` and stored the annotation zip, species list, and splits. Zip is 45,284,440 bytes. Unpacked JSON is 838,398,029 bytes and was not stored. Images stay with LILA. |
| SWG Camera Traps | No as its own record; LILA portal was already classified | No | Added catalogue record `swg-camera-traps` and stored the annotation zip and class list. Zip is 61,639,652 bytes. Unpacked JSON is 1,060,404,177 bytes and was not stored. Images stay with LILA. |
| Snapshot Serengeti | Yes, `snapshot-serengeti` | No | Updated the existing record to a local sample and stored the 61-row species list and the seasons 1-6 train/val split. Combined JSON zip is 188,504,736 bytes and was not stored. No images are stored. |
| Caltech Camera Traps | No as its own record; LILA portal was already classified | Yes, annotation zip and a 180-image working subset | Added catalogue record `caltech-camera-traps` and a catalogue README that points at the existing files. Zip is 9,013,179 bytes. Unpacked JSON is 120,832,679 bytes and stays untracked. |
| iNaturalist research-grade | Yes, `inaturalist` | No | Left the existing record. A research-grade observation query for the Nilgiris bounding box returned 23,406 records on 19 December 2026. Those records were not downloaded. |
| BioCLIP 2 / TreeOfLife | No | No | Added two records. BioCLIP 2 is classified as a derived product because it is a pretrained model, not an observation table. TreeOfLife-200M is classified as the training dataset. The catalogue parquet is 16,763,039,700 bytes and was not stored. Model weights were not stored. |
| GBIF | Yes, animal and bird occurrence records | No | Left the occurrence records and added `gbif-backbone` for the taxonomic backbone named in the plans. Backbone zip is 971,465,842 bytes and was not stored. A Nilgiris bounding-box occurrence search returned 705,347 records; those records were not downloaded. |
| IUCN Red List | Yes, spatial range maps | No | Left the spatial record and added `iucn-red-list` for assessments and the API. The API requires an account and key. The Red List site lists 180,090 assessed species and version 2026-2. No Red List table is stored. |
| Open-Meteo / SRTM / WorldClim | No | No | Added three records. Stored a 2,196-row Open-Meteo daily sample for the six Nilgiris demo sites in 2024. SRTM download needs an Earthdata login, so tiles were not stored. WorldClim's about page says redistribution needs prior permission, so climate grids were not stored. Open-Meteo elevation uses Copernicus DEM GLO-90, not SRTM. |
| CamTrapAsia | Yes, `camtrapasia` | Yes, `catalog/data/animals/camtrapasia/` | Left the existing record and tables. Checked captures 4,554 rows, metadata 239 rows, traits 374 rows. |

The catalogue now has 78 sources. Small open tables stored in this pass are listed in [`data/README.md`](data/README.md). Citations are in [`CITATIONS.md`](CITATIONS.md).
