# Files in this repository

This catalogue describes the tracked files in the Bengaluru/Nilgiris biodiversity data set and the Beyond the Canopy project. Counts below were computed from the working tree with `git ls-files` and by reading table files. Identical media clips are grouped by folder, naming pattern, and file type.

Before this file was added, `git ls-files` listed **2,733** tracked files. The research papers were later moved to [sparx63/blr_research](https://github.com/sparx63/blr_research) and are no longer tracked here:

| Group | Tracked files |
|---|---:|
| `data/` working pack, ESC-50, and clean tables | 2,563 |
| `catalog/` source index and open tables | 145 |
| `src/` pipeline modules | 13 |
| `app/` dashboard | 12 |
| `outputs/` tracked results | 5 |
| `scripts/` | 2 |
| Repository root files | 6 |

Local files that stay out of Git are listed at the end.

## Root

| Path | Content |
|---|---|
| `README.md` | Project overview for Beyond the Canopy: setup, run commands, working dataset, outputs, limitations, and a pointer to the biodiversity catalogue. |
| `FILES.md` | This file. Path-by-path description of tracked documents, tables, scripts, archives, and bulk folders. |
| `config.py` | Shared pipeline settings: data folders, sample rate 48 kHz, 3.0 s windows with 1.5 s hop, CLAP and DINOv2 model IDs, decision thresholds, six Nilgiris demo sites, and cached land-surface temperature and NDVI for those sites. |
| `schema.json` | Example observation record showing the dashboard contract: audio, image, habitat, fusion state, cluster, priority, explanation, and evidence fields. |
| `requirements.txt` | Python packages for the pipeline and dashboard, including numpy, pandas, torch, transformers, librosa, FastAPI, UMAP, and HDBSCAN. |
| `.env.example` | Optional ElevenLabs settings. `ELEVENLABS_API_KEY` is empty by default; `ELEVENLABS_VOICE_ID` names the fallback voice. |
| `.gitignore` | Ignores the virtualenv, caches, `.env`, the ESC-50 zip, the unpacked Caltech JSON, generated figures/spectrograms/narration, and NumPy caches. Keeps `catalog/downloads/seasonwatch.zip`. |

## Beyond the Canopy application (`app/`)

| Path | Content |
|---|---|
| `app/__init__.py` | Marks the dashboard package. |
| `app/server.py` | FastAPI server titled Beyond the Canopy. Serves the dashboard, prediction/metrics/UMAP/audit APIs, media files, optional ElevenLabs speech, and a what-if endpoint that recomputes a record after dropping audio or image. Binds to `0.0.0.0` and `PORT` or 8000. |
| `app/static/index.html` | Dashboard shell: hero, tabs (Clearing, Known trails, Echoes, Camera traps, Unnamed groves, Habitat, Priority), observation drawer, and footer note that satellite maps describe habitat. |
| `app/static/app.js` | Browser logic that loads `/api/predictions`, `/api/metrics`, and `/api/umap`, renders the tabs, plays audio and spectrograms, and draws the cluster scatter. |
| `app/static/styles.css` | Dashboard theme: moss/night palette, hero layout, cards, badges for KNOWN, NOVEL, NOISE, and AMBIGUOUS. |
| `app/static/theme/meadow-ruins.jpg` | Hero artwork. Three stacked scenes: ruined stone arches in a flower meadow, a tree island in grassland, and isolated trees with a broken column. Used as `hero-art` in `index.html`. |
| `app/static/theme/rune-gate.jpg` | Illustration of a person walking through a stone arch carved with runes onto a sunlit path. Shown on the overview card “How to read a trail”. |
| `app/static/theme/shola-ruins.jpg` | Four stacked forest plates: a figure among vine-covered pillars, flowers on mossy wood, plant sprites, and stylised trees. Shown on the clusters card “What a cluster is not”. |
| `app/static/theme/gorilla.jpg` | Low-poly gorilla standing in grass with a second gorilla behind, among tall trunks. Tracked theme art; the current HTML and JavaScript do not reference it. |
| `app/static/theme/stag.jpg` | Low-poly stag with pale antlers in dry grass against dark rock. Tracked theme art; the current HTML and JavaScript do not reference it. |
| `app/static/theme/valley.jpg` | Stylised ravine with stone ruins, vines, lanterns, a wooden bridge, and a distant glowing structure. Tracked theme art; the current HTML and JavaScript do not reference it. |
| `app/static/theme/wildlife-gathering.jpg` | Low-poly animals on grass: moose, bear, cougar, tiger, deer, wolf, fox, bison, raccoon, and rabbit. Tracked theme art; the current HTML and JavaScript do not reference it. |

## Pipeline (`src/`)

| Path | Content |
|---|---|
| `src/__init__.py` | Package docstring for the Beyond the Canopy modules. |
| `src/audio.py` | Loads mono audio, cuts overlapping windows, computes noise features, builds CLAP embeddings or a handcrafted mel/MFCC fallback, and can write mel spectrograms. |
| `src/vision.py` | Scores image quality from blur, brightness, and contrast; applies a cheap animal-presence heuristic; embeds frames with DINOv2 or a ResNet-18 fallback. |
| `src/heads.py` | Trains calibrated logistic-regression classifiers on frozen embeddings, plus a noise-versus-biology classifier. |
| `src/openset.py` | Novelty score from max softmax, nearest-neighbour distance, and entropy, then the four-way decision: NOISE, AMBIGUOUS, NOVEL, or KNOWN. |
| `src/fusion.py` | Late fusion of audio and image probabilities, with modality dropout and a conflict check when the two sensors disagree. |
| `src/habitat.py` | Looks up cached Nilgiris site habitat, builds a species-given-habitat prior from training rows, and scores ecological plausibility. Notes that thermal pixels cannot detect animals. |
| `src/discovery.py` | Clusters unfamiliar embeddings with UMAP and HDBSCAN (PCA/DBSCAN fallback) and flags clusters dominated by one device, site, or hour. |
| `src/priority.py` | Investigation score from novelty, cluster support, quality, ecological anomaly, modality agreement, and rarity, down-weighted for artefacts, noise, and known labels. |
| `src/explain.py` | Nearest training references, spectrogram PNGs, and a template rationale for each observation. |
| `src/evaluate.py` | Metrics on frozen splits: known accuracy and F1, candidate accuracy, open-set AUROC, unknown recall, and noise F1. |
| `src/audit.py` | Row counts, missing values, split and species tallies, missing media paths, and light cleaning of species names and duplicate observation IDs. |
| `src/run_pipeline.py` | End-to-end runner: load observations, embed media, train heads, fuse, cluster, score priority, write explanations, and save `outputs/predictions.json`, `outputs/umap_novel.csv`, and `outputs/metrics.json`. |

## Scripts (`scripts/`)

| Path | Content |
|---|---|
| `scripts/bootstrap_demo_data.py` | Builds the public working pack. Ensures ESC-50 and Caltech metadata exist, copies selected ESC-50 clips, downloads a Caltech camera-trap subset, assigns Nilgiris demo sites, pairs a few audio/image rows by label, and freezes `data/clean/observations.csv`, `splits.json`, and `dataset_summary.json`. Held-out unknowns are sheep, frog, fox, and bobcat. |
| `scripts/run_all.sh` | Activates `.venv`, then runs bootstrap, the pipeline, and the dashboard server. |

## Working dataset (`data/`)

### Clean tables (`data/clean/`)

| Path | Content |
|---|---|
| `data/clean/observations.csv` | **557** observation rows. Columns: `obs_id`, `timestamp`, `site`, `device`, `lat`, `lon`, `elevation_m`, `habitat`, `month`, `audio_file`, `image_file`, `species`, `is_noise`, `modality`, `source`, `pair_note`, `split`. Sources in this copy: ESC-50 audio, Caltech Camera Traps images, and a small set of label-joined pairs. GPS is reassigned to the six Nilgiris demo sites. |
| `data/clean/splits.json` | Frozen observation IDs: `train` 272, `val_known` 96, `test_known` 57, `test_unknown` 68, `test_noise` 64. |
| `data/clean/dataset_summary.json` | Summary of those 557 rows: split counts, species counts, source counts, and the unknown species list `bobcat`, `fox`, `frog`, `sheep`. |

### Raw archives and ESC-50 (`data/raw/`)

| Path | Content |
|---|---|
| `data/raw/caltech_camera_traps.json.zip` | **9,013,179** byte zip with one member, `caltech_images_20210113.json`. Caltech Camera Traps / LILA annotations used to choose the working image subset. The unpacked JSON exceeds GitHub’s 100 MB limit and is not tracked. |
| `data/raw/ESC-50-master/` | Vendored ESC-50 environmental-sound dataset. **2,011** tracked files: 2,000 WAV clips plus the metadata and repository files below. |

ESC-50 support files:

| Path | Content |
|---|---|
| `data/raw/ESC-50-master/README.md` | Dataset description: 2,000 five-second Freesound clips, 50 classes, 40 clips per class, five folds, and the WAV naming convention. |
| `data/raw/ESC-50-master/LICENSE` | CC BY-NC license for ESC-50, CC BY for the ESC-10 subset, and per-clip Freesound attribution. |
| `data/raw/ESC-50-master/meta/esc50.csv` | **2,000** rows. Columns: `filename`, `fold`, `target`, `category`, `esc10`, `src_file`, `take`. This copy has 50 categories and 40 files per category. |
| `data/raw/ESC-50-master/meta/esc50-human.xlsx` | Crowdsourced human classification results. Sheets: `Summary, confusion matrix` (173 rows), `By class, recording` (2,105), `By worker` (178), `Raw data` (6,577). |
| `data/raw/ESC-50-master/esc50.gif` | Animated preview used by the ESC-50 README. |
| `data/raw/ESC-50-master/tests/test_dataset.py` | ESC-50 dataset integrity tests (file list, audio load, spectrogram figures). |
| `data/raw/ESC-50-master/requirements.txt` | Packages used by the ESC-50 tests: librosa, matplotlib, numpy, pandas, seaborn, tqdm. |
| `data/raw/ESC-50-master/pytest.ini` | Pytest options for the ESC-50 tests. |
| `data/raw/ESC-50-master/.circleci/config.yml` | Original ESC-50 CircleCI job that installs fonts and runs the dataset tests. |
| `data/raw/ESC-50-master/.github/stale.yml` | Original GitHub stale-issue settings from the ESC-50 repository. |
| `data/raw/ESC-50-master/.gitignore` | Original ESC-50 ignore rules for IDE and notebook files. |

**Bulk ESC-50 audio** — folder `data/raw/ESC-50-master/audio/`

- Count: **2,000** `.wav` files.
- Naming pattern: `{fold}-{freesound_id}-{take}-{class_id}.wav`, for example `1-100032-A-0.wav`.
- Content of each file: one 5-second environmental recording. The README states 44.1 kHz mono WAV. Labels live in `meta/esc50.csv`, not in a sidecar next to each clip.

### Working media (`data/raw/working/`)

**548** tracked files used by the demo observations.

**Working audio** — folder `data/raw/working/audio/`

- Count: **368** `.wav` files.
- Naming pattern: same ESC-50 names as the parent dataset, for example `1-100032-A-0.wav`.
- Content of each file: a copy of one ESC-50 clip selected for the working pack (animal calls used as species labels, plus environmental noise classes).

**Working images** — folder `data/raw/working/images/`

- Count: **180** `.jpg` files.
- Naming pattern: Caltech Camera Traps UUID filenames, `{uuid}.jpg`, for example `5858bf5b-23d2-11e8-a6a3-ec086b02610b.jpg`.
- Content of each file: one camera-trap frame. Frames include night infrared scenes; some show an animal and some are empty or nearly empty. Species labels are in `data/clean/observations.csv`. Bootstrap keeps up to 18 images for each of coyote, raccoon, deer, opossum, dog, cat, bird, fox, bobcat, and empty.

## Tracked outputs (`outputs/`)

Generated spectrograms, figures, and narration are gitignored. These five result files are tracked:

| Path | Content |
|---|---|
| `outputs/predictions.json` | **557** observation records. Each record has site, split, audio and/or image evidence, habitat context, fusion state, cluster, novelty, quality, priority, explanation, and nearest references. This is the dashboard contract. |
| `outputs/metrics.json` | Scores on the frozen splits for this run, including candidate accuracy, open-set AUROC, noise F1, state counts, calibrated novelty thresholds, artefact associations, and the dataset summary. |
| `outputs/audit.json` | Audit of the 557-row table: duplicates, missing-value rates, split counts, species counts, and missing media paths (0 missing audio, 0 missing image in this copy). |
| `outputs/umap_novel.csv` | **83** rows for novel or ambiguous observations. Columns: `obs_id`, `x`, `y`, `cluster`, `artefact`, `state`. |
| `outputs/demo_examples.json` | One example observation for each demo beat: `known_pair`, `noise`, `novel`, `conflict`, and `ambiguous`. |

## Research papers

The papers are stored in the separate repository [sparx63/blr_research](https://github.com/sparx63/blr_research). They are not tracked in this data repository.

## Biodiversity catalogue (`catalog/`)

**145** tracked files: catalogue documents, scripts, open tables, and one download archive.

### Catalogue documents

| Path | Content |
|---|---|
| `catalog/README.md` | Catalogue overview: stored tables, classification axes, Nilgiris practical core, season calendar, and download commands. |
| `catalog/CLASSIFICATION.md` | Human-readable index of **78** sources on six axes: life, record type, place, season, access, and storage. Includes class counts and a source table. |
| `catalog/CITATIONS.md` | Citations and licenses for tables stored in the repository, plus notes on sources that stay with their publishers. |
| `catalog/PLAN_DATASETS.md` | Comparison of the datasets named in the project plans with catalogue records and files stored in this repository. |
| `catalog/sources.csv` | **78** source rows. Columns include `id`, `name`, `life`, `record_type`, `scope`, `season`, `access`, `storage`, `license`, `platform`, `url`, `coverage`, `seasonal`, `local_path`, and `notes`. |
| `catalog/sources.json` | Same 78 sources as JSON, with `title`, `source_count`, `axes`, and `sources`. |
| `catalog/data/README.md` | Inventory of vendored open tables, with folder purpose and the row counts checked when the tables were stored. |

### Catalogue scripts

| Path | Content |
|---|---|
| `catalog/scripts/list_sources.py` | Prints catalogue sources filtered by life, record type, scope, season, access, storage, or a text query. |
| `catalog/scripts/download_open_data.py` | Refreshes open files that need no account: CamTrapAsia, State of India’s Birds 2026, Western Ghats mammals, Anamalai frugivory, SeasonWatch (full zip plus Nilgiris sample), and MODIS NDVI/EVI for the six demo sites. |
| `catalog/scripts/build_index.py` | Holds the 78 classified source records and writes `sources.csv`, `sources.json`, and `CLASSIFICATION.md`. |

### Catalogue download (`catalog/downloads/`)

| Path | Content |
|---|---|
| `catalog/downloads/seasonwatch.zip` | **59,116,258** byte SeasonWatch Darwin Core archive. Members: `occurrence.txt` (**957,050** data rows), `measurementorfacts.txt` (**9,570,500** data rows), `eml.xml`, and `meta.xml`. The uncompressed tables are too large to vendor; the Nilgiris sample is stored under `catalog/data/plants_forests/seasonwatch/`. |

### Plants and forests tables

#### SeasonWatch Nilgiris sample — `catalog/data/plants_forests/seasonwatch/`

| Path | Content |
|---|---|
| `README.md` | Bounding box, file list, citation, and license for the Nilgiris SeasonWatch sample. |
| `occurrence_nilgiris.tsv` | **4,343** Darwin Core occurrence rows for trees inside latitude 11.10–11.72 and longitude 76.20–77.05. |
| `measurementorfacts_nilgiris.tsv` | **43,430** leaf, flower, and fruit measurement rows keyed by occurrence `id`. Columns: `id`, `measurementType`, `measurementValue`. |
| `eml.xml` | Ecological Metadata Language record for the SeasonWatch dataset. |
| `meta.xml` | Darwin Core archive descriptor pointing at `eml.xml` and the occurrence core. |

#### MODIS Nilgiris — `catalog/data/plants_forests/modis_nilgiris/`

| Path | Content |
|---|---|
| `README.md` | Sites, date span, scale factor, and the note that these values are habitat context. |
| `modis_nilgiris_ndvi_evi.csv` | **1,080** rows of MOD13Q1 16-day NDVI and EVI for Ooty_Shola, Avalanche, Mudumalai, Pykara, Coonoor, and Sigur. Columns include `site`, coordinates, `band`, `calendar_date`, `india_season`, `raw_value`, `scaled_value`, and `valid`. |

#### Flora of Kerala — `catalog/data/plants_forests/flora_of_kerala/`

| Path | Content |
|---|---|
| `README.md` | Kaggle source, licenses, and notes that the observations are mostly from Kochi, Ernakulam, and Alappuzha. |
| `my-observations.csv` | **384** citizen-science plant observations with date, scientific name, family, license, coordinates, place, and image URLs. |
| `plant_info.csv` | **251** species rows with English, Malayalam, Sanskrit, Tamil, and other names, taxonomy, conservation status, and native flag. |
| `district.geojson` | Kerala district polygons: **14** features with `DISTRICT`, `ST_NM`, and census codes. |

#### WII herbarium — `catalog/data/plants_forests/wii_herbarium/`

| Path | Content |
|---|---|
| `README.md` | Kaggle mirror, GBIF DOI, license, and notes on Tamil Nadu and Nilgiris locality matches. |
| `occurrence.txt` | **4,591** GBIF-interpreted Darwin Core occurrence rows for preserved herbarium specimens. |
| `verbatim.txt` | **4,591** verbatim Darwin Core rows as supplied before GBIF interpretation. |
| `multimedia.txt` | Multimedia table header only; this copy has **0** data rows. |
| `meta.xml` | Darwin Core archive descriptor. |
| `metadata.xml` | Short EML metadata for the dataset. |
| `9e7ea106-0bf8-4087-bb61-dfe4f29e0f17.xml` | Full EML metadata using the GBIF dataset UUID as the filename. |
| `citations.txt` | Publisher citation: Adhikari B S (2019), WII Herbarium Dataset, DOI 10.15468/dhouv6. |
| `rights.txt` | Dataset rights: Creative Commons Attribution 4.0. |

#### Forest cover in India 2019 — `catalog/data/plants_forests/forest_cover_india_2019/`

| Path | Content |
|---|---|
| `README.md` | Kaggle source, ENVIS credit, sheet sizes, and license. |
| `Forest.xlsx` | Sheet `Details`: header plus **37** state/UT rows. Columns: State/UTs, geographical area, very dense / moderately dense / open / total forest, percentage of geographical area, and scrub. This copy is the 2019 state table. |
| `Forest Coverage (1987-2013).xlsx` | Sheet `Details`: header plus **37** state/UT rows. Columns: State/UTs and forest-cover years 1987, 1989, 1991, 1993, 1995, 1997, 1999, 2001, 2003, 2005, 2007, 2011, 2013. |

#### India forest cover compilation — `catalog/data/plants_forests/india_forest_cover_compilation/`

Secondary compilation, not an original Forest Survey of India publication.

| Path | Content |
|---|---|
| `README.md` | Kaggle source, license, and citation caution. |
| `01_fsi_national_forest_cover.csv` | **18** national report rows, 1987–2023, with forest-cover area, density classes, method-break flag, and verification status. |
| `02_fsi_state_forest_cover.csv` | **36** state rows with geographical area and forest cover for 2017, 2021, and 2023, plus 2023 tree cover. |
| `03_fsi_mangroves_2023.csv` | **5** mangrove-change rows for 2021–2023. |
| `04_fsi_quality_indicators.csv` | **18** forest-quality indicator rows. |
| `05_gfw_tree_cover_loss_india.csv` | **24** yearly India tree-cover-loss rows from Global Forest Watch figures. |
| `06_gfw_state_loss_2001_2024.csv` | **5** state tree-cover-loss rows for 2001–2024. |
| `07_gfw_summary_indicators.csv` | **8** Global Forest Watch summary indicators. |
| `08_fao_fra_2025_india.csv` | **6** FAO Forest Resources Assessment indicator rows for India. |
| `09_diversion_and_compensatory_afforestation.csv` | **12** forest-diversion and compensatory-afforestation indicator rows. |
| `10_green_india_mission_cag_2026.csv` | **4** Green India Mission target, achievement, and shortfall rows. |
| `11_policy_timeline.csv` | **17** policy or event rows with year and type. |
| `12_sources.csv` | **25** source rows mapping compilation files to publisher URLs. |
| `13_india_states_boundaries.geojson` | India state polygons: **37** features with a `name` property. |
| `14_state_risk_drivers.csv` | **36** state rows flagging shifting cultivation, mining belt, FCA 2023 border exposure, and fire proneness. |

### Bird tables

#### Kerala Bird Atlas CSV — `catalog/data/birds/kerala_bird_atlas_csv/`

| Path | Content |
|---|---|
| `README.md` | Dryad original, Kaggle CSV conversion, license, and date span. |
| `kba_data.csv` | **300,882** atlas records. Columns: `Common.Name`, `Date`, `Time`, `n.observers`, `County`, `Sub.cell`, `Season`, `DEM`, `Cell.ID`, `List.ID`. |
| `kba_names.csv` | **492** name-mapping rows: common name, scientific name, action, and assigned atlas name. |
| `kba_species.details.csv` | **361** species rows with resident status, IUCN status, distribution, SoIB status, order, family, and endemicity. |

#### State of India’s Birds 2026 — `catalog/data/birds/soib_2026/`

**44** files: a publisher README, one workbook, and **42** extent CSVs. Each CSV is one species-assessment table. National and subnational files share the SoIB status, taxonomy, trend, and range fields; the India file also carries national-only fields such as distribution-range size status.

| Path | Content |
|---|---|
| `01_README_2026.txt` | Publisher note: interim 2026 results, workbook layout, and the per-extent CSV files. |
| `02_SoIB_2026_main_v0.xlsx` | Full workbook. Sheets: `README` (65 rows) plus India, Woodland, Cropland, ONEs, PAs, and each state or union territory listed below. India sheet has 1,383 rows including the header, matching the 1,382-species India CSV. |

State, habitat, and national CSVs, with data-row counts:

| Path | Rows |
|---|---:|
| `catalog/data/birds/soib_2026/SoIB_2026_India_v0.csv` | 1,382 |
| `catalog/data/birds/soib_2026/SoIB_2026_PAs_v0.csv` | 756 |
| `catalog/data/birds/soib_2026/SoIB_2026_West_Bengal_v0.csv` | 693 |
| `catalog/data/birds/soib_2026/SoIB_2026_Uttarakhand_v0.csv` | 603 |
| `catalog/data/birds/soib_2026/SoIB_2026_Arunachal_Pradesh_v0.csv` | 594 |
| `catalog/data/birds/soib_2026/SoIB_2026_Assam_v0.csv` | 565 |
| `catalog/data/birds/soib_2026/SoIB_2026_Himachal_Pradesh_v0.csv` | 507 |
| `catalog/data/birds/soib_2026/SoIB_2026_Woodland_v0.csv` | 473 |
| `catalog/data/birds/soib_2026/SoIB_2026_Maharashtra_v0.csv` | 459 |
| `catalog/data/birds/soib_2026/SoIB_2026_Uttar_Pradesh_v0.csv` | 458 |
| `catalog/data/birds/soib_2026/SoIB_2026_Karnataka_v0.csv` | 452 |
| `catalog/data/birds/soib_2026/SoIB_2026_Sikkim_v0.csv` | 452 |
| `catalog/data/birds/soib_2026/SoIB_2026_Haryana_v0.csv` | 447 |
| `catalog/data/birds/soib_2026/SoIB_2026_Tamil_Nadu_v0.csv` | 435 |
| `catalog/data/birds/soib_2026/SoIB_2026_Manipur_v0.csv` | 431 |
| `catalog/data/birds/soib_2026/SoIB_2026_Kerala_v0.csv` | 425 |
| `catalog/data/birds/soib_2026/SoIB_2026_Jammu_and_Kashmir_v0.csv` | 421 |
| `catalog/data/birds/soib_2026/SoIB_2026_Gujarat_v0.csv` | 412 |
| `catalog/data/birds/soib_2026/SoIB_2026_Andhra_Pradesh_v0.csv` | 411 |
| `catalog/data/birds/soib_2026/SoIB_2026_Goa_v0.csv` | 400 |
| `catalog/data/birds/soib_2026/SoIB_2026_Madhya_Pradesh_v0.csv` | 392 |
| `catalog/data/birds/soib_2026/SoIB_2026_Rajasthan_v0.csv` | 392 |
| `catalog/data/birds/soib_2026/SoIB_2026_Odisha_v0.csv` | 385 |
| `catalog/data/birds/soib_2026/SoIB_2026_Telangana_v0.csv` | 385 |
| `catalog/data/birds/soib_2026/SoIB_2026_Meghalaya_v0.csv` | 370 |
| `catalog/data/birds/soib_2026/SoIB_2026_Punjab_v0.csv` | 367 |
| `catalog/data/birds/soib_2026/SoIB_2026_Chhattisgarh_v0.csv` | 363 |
| `catalog/data/birds/soib_2026/SoIB_2026_Nagaland_v0.csv` | 338 |
| `catalog/data/birds/soib_2026/SoIB_2026_Delhi_v0.csv` | 337 |
| `catalog/data/birds/soib_2026/SoIB_2026_Bihar_v0.csv` | 313 |
| `catalog/data/birds/soib_2026/SoIB_2026_Mizoram_v0.csv` | 308 |
| `catalog/data/birds/soib_2026/SoIB_2026_Tripura_v0.csv` | 301 |
| `catalog/data/birds/soib_2026/SoIB_2026_Jharkhand_v0.csv` | 299 |
| `catalog/data/birds/soib_2026/SoIB_2026_Ladakh_v0.csv` | 272 |
| `catalog/data/birds/soib_2026/SoIB_2026_Chandigarh_v0.csv` | 250 |
| `catalog/data/birds/soib_2026/SoIB_2026_Puducherry_v0.csv` | 235 |
| `catalog/data/birds/soib_2026/SoIB_2026_Daman_and_Diu_v0.csv` | 220 |
| `catalog/data/birds/soib_2026/SoIB_2026_Andaman_and_Nicobar_Islands_v0.csv` | 198 |
| `catalog/data/birds/soib_2026/SoIB_2026_Dadra_and_Nagar_Haveli_v0.csv` | 184 |
| `catalog/data/birds/soib_2026/SoIB_2026_ONEs_v0.csv` | 118 |
| `catalog/data/birds/soib_2026/SoIB_2026_Cropland_v0.csv` | 98 |
| `catalog/data/birds/soib_2026/SoIB_2026_Lakshadweep_v0.csv` | 58 |

`ONEs` is the Other Natural Ecosystems extent. `PAs` is the protected-area extent. Naming pattern: `SoIB_2026_{Extent}_v0.csv`.

### Animal tables

#### CamTrapAsia — `catalog/data/animals/camtrapasia/`

| Path | Content |
|---|---|
| `CamTrapAsia_Captures_20231031.csv` | **4,554** survey-by-taxon capture rows with survey ID, record count, coordinates, country, and taxonomy. |
| `CamTrapAsia_Metadata_20231031.csv` | **239** study rows: site, effort, cameras, forest type, authors, and landscape covariates. |
| `CamTrapAsia_Traits_20231031.csv` | **374** taxon trait rows: taxonomy, adult mass, diet, trophic level, activity, habitat breadth, and IUCN status. |

#### Western Ghats mammals — `catalog/data/animals/western_ghats_mammals/`

| Path | Content |
|---|---|
| `occurrence.txt` | **4,139** Darwin Core occurrence rows for mammals, and a few reptiles, mainly from the Anamalai Hills, south-eastern Nilgiris, and Sakleshpur, November 2023–February 2026. |
| `eml.xml` | GBIF EML metadata for “Occurrence records of mammals from the Western Ghats…”. |
| `meta.xml` | Darwin Core archive descriptor. |

#### Anamalai frugivory — `catalog/data/animals/anamalai_frugivory/`

| Path | Content |
|---|---|
| `occurrence.txt` | **2,640** Darwin Core occurrence rows for fruiting trees and their bird and mammal visitors or seed predators in the Anamalai Hills. |
| `eml.xml` | GBIF EML metadata for “Fruiting trees and their bird and mammalian visitors and seed predators in the Anamalai Hills, India”. |
| `meta.xml` | Darwin Core archive descriptor. |

### Mixed tables

#### Protected areas of India — `catalog/data/mixed/protected_areas_india/`

| Path | Content |
|---|---|
| `README.md` | WII ENVIS source as of January 2023, type counts, and Mudumalai / Mukurthi notes. |
| `protected_sites_india.csv` | **998** protected-area rows. Columns: name, state/UT, type, year of creation, and area in square kilometres. No coordinates. |

#### FSD50K metadata — `catalog/data/mixed/fsd50k/`

Ground-truth, clip metadata, and documentation extracted from the Zenodo archives. Audio was not stored.

| Path | Content |
|---|---|
| `README.md` | Zenodo DOI, checked counts, citation, and license note. |
| `FSD50K.ground_truth/dev.csv` | **40,966** development clip rows. Columns: `fname`, `labels`, `mids`, `split`. |
| `FSD50K.ground_truth/eval.csv` | **10,231** evaluation clip rows. Columns: `fname`, `labels`, `mids`. |
| `FSD50K.ground_truth/vocabulary.csv` | **200** class rows, no header. Columns: index, class label, AudioSet mid. |
| `FSD50K.metadata/dev_clips_info_FSD50K.json` | **40,966** development clip records with title, description, tags, license, and uploader. |
| `FSD50K.metadata/eval_clips_info_FSD50K.json` | **10,231** evaluation clip records. |
| `FSD50K.metadata/class_info_FSD50K.json` | **200** class records. |
| `FSD50K.metadata/pp_pnp_ratings_FSD50K.json` | **51,197** clip rating records. |
| `FSD50K.metadata/collection/collection_dev.csv` | **40,966** raw development annotation rows. |
| `FSD50K.metadata/collection/collection_eval.csv` | **10,231** raw evaluation annotation rows. |
| `FSD50K.metadata/collection/vocabulary_collection_dev.csv` | **354** collection class rows, no header. |
| `FSD50K.metadata/collection/vocabulary_collection_eval.csv` | **362** collection class rows, no header. |
| `FSD50K.doc/README.md` | Publisher dataset description. |
| `FSD50K.doc/LICENSE-DATASET` | Dataset license text: CC BY 4.0 for FSD50K as a whole. |

#### AudioSet label tables — `catalog/data/mixed/audioset/`

| Path | Content |
|---|---|
| `README.md` | Download URLs, checked counts, citation, and license note. |
| `class_labels_indices.csv` | **527** class rows. Columns: `index`, `mid`, `display_name`. |
| `eval_segments.csv` | **20,371** evaluation segment rows after three comment lines. |
| `balanced_train_segments.csv` | **22,160** balanced training segment rows after three comment lines. |
| `ontology.json` | **632** AudioSet ontology records. |

#### FSC22 metadata — `catalog/data/mixed/fsc22/`

| Path | Content |
|---|---|
| `README.md` | IEEE DataPort DOI, GitHub source, checked counts, citation, and license note. |
| `Metadata_V1.0_FSC22.csv` | **2,025** clip rows and 27 classes, 75 clips per class. Columns: `Source File Name`, `Dataset File Name`, `Class ID`, `Class Name`. |

#### AnimalSpeak sample — `catalog/data/mixed/animalspeak/`

| Path | Content |
|---|---|
| `README.md` | Hugging Face source, full-file counts, sample rule, and license. |
| `AnimalSpeak_limited_sample_500.csv` | First **500** data rows of `AnimalSpeak_limited.csv`. Columns include `caption`, `url`, `source`, `recordist`, `species_common`, and `species_scientific`. |

#### ESC-50 pointer — `catalog/data/mixed/esc50/`

| Path | Content |
|---|---|
| `README.md` | Points at `data/raw/ESC-50-master/`. Checked copy: 2,000 WAV files and 2,000 metadata rows. Audio was not copied again. |

#### Open-Meteo Nilgiris sample — `catalog/data/mixed/open_meteo_nilgiris/`

| Path | Content |
|---|---|
| `README.md` | API docs, sites, elevation note, citation, and license. |
| `open_meteo_nilgiris_2024_daily.csv` | **2,196** daily rows: 366 days in 2024 for Ooty Shola, Avalanche, Mudumalai, Pykara, Coonoor, and Sigur. Columns include site, coordinates, elevation, date, temperature, and precipitation. |

#### WCS Camera Traps — `catalog/data/animals/wcs_camera_traps/`

| Path | Content |
|---|---|
| `README.md` | LILA page, stored files, citation, and license. |
| `wcs_camera_traps.json.zip` | **45,284,440** byte zip. One member, `wcs_camera_traps.json`, uncompressed size 838,398,029 bytes. The unpacked JSON is not tracked. |
| `wcs_specieslist.csv` | **676** category-count rows, no header, including empty. |
| `wcs_splits.json` | Recommended splits: train 2,507, val 313, test 314. |

#### SWG Camera Traps — `catalog/data/animals/swg_camera_traps/`

| Path | Content |
|---|---|
| `README.md` | LILA page, stored files, citation, and license. |
| `swg_camera_traps.zip` | **61,639,652** byte zip. One member, `swg_camera_traps.1.1.json`, uncompressed size 1,060,404,177 bytes. The unpacked JSON is not tracked. |
| `swg_camera_traps_classes.txt` | **120** category-count rows, no header. |

#### Snapshot Serengeti sample — `catalog/data/animals/snapshot_serengeti/`

| Path | Content |
|---|---|
| `README.md` | LILA page, stored files, archives not stored, citation, and license. |
| `SnapshotSerengeti_S1-11_v2.1.species_list.csv` | **61** category-count rows, no header. |
| `SnapshotSerengetiSplits_v0.json` | Seasons 1-6 train/val splits: train 179, val 46. |

#### Caltech Camera Traps pointer — `catalog/data/animals/caltech_camera_traps/`

| Path | Content |
|---|---|
| `README.md` | Points at `data/raw/caltech_camera_traps.json.zip` (**9,013,179** bytes) and the 180 working JPEG frames. The unpacked JSON stays untracked. |

## Files present locally and not tracked

These paths are ignored or were left out because they exceed GitHub’s 100 MB file limit:

| Path | Why it is absent from Git |
|---|---|
| `.env` | Local secrets, including an optional ElevenLabs key. |
| `.venv/` | Local Python environment. |
| `data/raw/esc50.zip` | ESC-50 download archive, larger than 100 MB. The extracted dataset is tracked under `data/raw/ESC-50-master/`. |
| `data/raw/cct_meta/caltech_images_20210113.json` | Unpacked Caltech annotations, larger than 100 MB. The zip is tracked. |
| WCS and SWG unpacked annotation JSON | Larger than 100 MB. The zips are tracked under `catalog/data/animals/`. |
| Snapshot Serengeti combined annotation zips | Larger than 100 MB. Only the species list and split file are tracked. |
| AnimalSpeak full CSV, FSD50K audio, FSC22 audio, BirdSet audio, TreeOfLife parquet, and GBIF backbone zip | Larger than GitHub’s 100 MB file limit, or not downloaded. |
| `outputs/spectrograms/`, `outputs/figures/`, `outputs/narration/` | Generated during a pipeline or dashboard run. |
| `cache/`, `.cache/`, `*.npy` | Feature caches. |
| `__pycache__/`, `*.pyc` | Python bytecode. |

Citations for reused tables are in [`catalog/CITATIONS.md`](catalog/CITATIONS.md). Pipeline setup is in [`README.md`](README.md).
