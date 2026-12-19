# Classification

This catalogue classifies 78 forest, plant, bird, and animal sources. Each source has one value on each axis.

## Axes

| Axis | Meaning |
|---|---|
| `life` | Plants and forests, birds, animals, or mixed records |
| `record_type` | What the source actually is: a data table, map product, platform, catalogue, report, checklist, or live view |
| `scope` | Global, India, Western Ghats, Nilgiris, another region, or field sites |
| `season` | Through the year, four seasons or months, phenology, annual, or a single map |
| `access` | Open download, login, request, or paid |
| `storage` | Full table in this repo, a local sample, a download script, or publisher only |

India seasons used with the local samples follow the monsoon calendar: winter December-February, summer March-May, southwest monsoon June-September, and northeast monsoon October-November.

## Counts

### Life

| Class | Sources |
|---|---:|
| `animals` | 13 |
| `birds` | 14 |
| `mixed` | 19 |
| `plants_forests` | 32 |

### Record type

| Class | Sources |
|---|---:|
| `camera_trap` | 6 |
| `catalogue` | 5 |
| `checklist` | 1 |
| `derived_product` | 14 |
| `field_network` | 2 |
| `live_view` | 1 |
| `ml_dataset` | 16 |
| `occurrence_dataset` | 10 |
| `platform` | 5 |
| `range_map` | 2 |
| `report` | 2 |
| `satellite_product` | 5 |
| `survey_dataset` | 8 |
| `tracking` | 1 |

### Place

| Class | Sources |
|---|---:|
| `field` | 2 |
| `global` | 45 |
| `india` | 11 |
| `nilgiris` | 2 |
| `regional` | 12 |
| `western_ghats` | 6 |

### Season

| Class | Sources |
|---|---:|
| `annual` | 10 |
| `four_season` | 8 |
| `phenology` | 5 |
| `static` | 21 |
| `time_series` | 34 |

### Access

| Class | Sources |
|---|---:|
| `login` | 13 |
| `open` | 60 |
| `request` | 5 |

### Storage

| Class | Sources |
|---|---:|
| `external` | 56 |
| `local_sample` | 7 |
| `vendored` | 15 |

## Plants and forests

| Source | Type | Place | Season | Access | In this repo |
|---|---|---|---|---|---|
| [Sentinel-2 L2A Harmonized](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) | `satellite_product` | `global` | `time_series` | `open` | `publisher` |
| [Harmonized Landsat Sentinel-2 (HLS)](https://hls.gsfc.nasa.gov/data-products/) | `satellite_product` | `global` | `time_series` | `login` | `publisher` |
| [Landsat Collection 2 Level-2](https://developers.google.com/earth-engine/guides/landsat) | `satellite_product` | `global` | `time_series` | `open` | `publisher` |
| [MODIS MOD13Q1 vegetation indices](https://modis.ornl.gov/rst/api/v1/) | `satellite_product` | `nilgiris` | `time_series` | `open` | `data/plants_forests/modis_nilgiris/modis_nilgiris_ndvi_evi.csv` |
| [MODIS MCD12Q2 land cover dynamics](https://www.earthdata.nasa.gov/data/catalog/lpcloud-mcd12q2-061) | `derived_product` | `global` | `phenology` | `open` | `publisher` |
| [Copernicus Land Surface Phenology](https://land.copernicus.eu/en/products/vegetation/land-surface-phenology-2014-present-raster-300m-global-yearly-version-2) | `derived_product` | `global` | `phenology` | `login` | `publisher` |
| [NASA VIP phenology](https://data.nasa.gov/dataset/vegetation-index-and-phenology-vip-phenology-ndvi-yearly-global-0-05deg-cmg-v004-1dc79) | `derived_product` | `global` | `phenology` | `open` | `publisher` |
| [Dynamic World V1](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1) | `derived_product` | `global` | `time_series` | `open` | `publisher` |
| [JRC Global Forest Cover 2020](https://forobs.jrc.ec.europa.eu/GFC) | `derived_product` | `global` | `static` | `open` | `publisher` |
| [Hansen Global Forest Change v1.13](https://developers.google.com/earth-engine/datasets/catalog/UMD_hansen_global_forest_change_2025_v1_13) | `derived_product` | `global` | `annual` | `open` | `publisher` |
| [ESA WorldCover 10 m](https://esa-worldcover.org/en/data-access) | `derived_product` | `global` | `static` | `open` | `publisher` |
| [MODIS MCD12Q1 land cover](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MCD12Q1) | `derived_product` | `global` | `annual` | `open` | `publisher` |
| [Copernicus CGLS-LC100](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_Landcover_100m_Proba-V-C3_Global) | `derived_product` | `global` | `annual` | `open` | `publisher` |
| [ESA CCI Land Cover](https://climate.esa.int/en/projects/land-cover/data/) | `derived_product` | `global` | `annual` | `open` | `publisher` |
| [JRC Tropical Moist Forest](https://forobs.jrc.ec.europa.eu/TMF/data) | `derived_product` | `global` | `annual` | `open` | `publisher` |
| [GlobalGeoTree](https://huggingface.co/datasets/yann111/GlobalGeoTree) | `ml_dataset` | `global` | `four_season` | `open` | `publisher` |
| [SSL4EO-S12 v1.1](https://huggingface.co/datasets/embed2scale/SSL4EO-S12-v1.1) | `ml_dataset` | `global` | `four_season` | `open` | `publisher` |
| [SSL4EO-EU-Forest](https://huggingface.co/datasets/dm4eo/ssl4eo_eu_forest) | `ml_dataset` | `regional` | `four_season` | `open` | `publisher` |
| [TreeSatAI Time Series](https://huggingface.co/datasets/IGNF/TreeSatAI-Time-Series) | `ml_dataset` | `regional` | `time_series` | `open` | `publisher` |
| [TreeUQ](https://huggingface.co/datasets/mammmarahmed/TreeUQ) | `ml_dataset` | `regional` | `four_season` | `open` | `publisher` |
| [PhenoCam Dataset v3](https://www.earthdata.nasa.gov/data/catalog/ornl-cloud-phenocam-v3-2389-3) | `field_network` | `field` | `time_series` | `open` | `publisher` |
| [FLUXNET and regional flux towers](https://fluxnet.org/data/fluxnet2015-dataset/) | `field_network` | `field` | `time_series` | `login` | `publisher` |
| [SeasonWatch India](https://doi.org/10.15468/kdtw96) | `occurrence_dataset` | `india` | `phenology` | `open` | `data/plants_forests/seasonwatch/` |
| [India State of Forest Report 2023](https://fsi.nic.in/uploads/isfr2023/isfr_book_eng-vol-2_2023.pdf) | `report` | `india` | `static` | `open` | `publisher` |
| [Western Ghats forest area 2013 and 2023](https://dataful.in/datasets/20720/) | `survey_dataset` | `western_ghats` | `static` | `open` | `publisher` |
| [FSI Forest Type Atlas 2020](https://www.fsi.nic.in/reading-material) | `report` | `india` | `static` | `request` | `publisher` |
| [OpenForest catalogue](https://github.com/RolnickLab/OpenForest) | `catalogue` | `global` | `annual` | `open` | `publisher` |
| [awesome-forests](https://github.com/blutjens/awesome-forests) | `catalogue` | `global` | `static` | `open` | `publisher` |
| [Flora of Kerala](https://www.kaggle.com/datasets/gowthamvkakkatteth/flora-of-kerala) | `occurrence_dataset` | `regional` | `time_series` | `open` | `data/plants_forests/flora_of_kerala/` |
| [WII Herbarium Dataset](https://www.kaggle.com/datasets/ashvin864/herbarium-dataset-wildlife-institute-of-india) | `occurrence_dataset` | `india` | `static` | `open` | `data/plants_forests/wii_herbarium/` |
| [Forest Cover in India](https://www.kaggle.com/datasets/arjunprasadsarkhel/forest-cover-in-india) | `survey_dataset` | `india` | `static` | `open` | `data/plants_forests/forest_cover_india_2019/` |
| [India forest cover compilation](https://www.kaggle.com/datasets/pritish509/india-forest-cover) | `survey_dataset` | `india` | `annual` | `open` | `data/plants_forests/india_forest_cover_compilation/` |
## Birds

| Source | Type | Place | Season | Access | In this repo |
|---|---|---|---|---|---|
| [GBIF bird occurrences](https://doi.org/10.15468/dl.wwjsf4) | `occurrence_dataset` | `global` | `time_series` | `open` | `publisher` |
| [eBird Basic Dataset](https://ebird.org/about/download-ebird-data-products) | `occurrence_dataset` | `global` | `time_series` | `request` | `publisher` |
| [eBird Observation Dataset](https://doi.org/10.15468/aomfnb) | `occurrence_dataset` | `global` | `time_series` | `open` | `publisher` |
| [eBird Status and Trends](https://science.ebird.org/en/status-and-trends/download-data) | `derived_product` | `global` | `four_season` | `request` | `publisher` |
| [Xeno-canto bird sounds](https://www.gbif.org/dataset/b1047888-ae52-4179-9dd5-5448ea342a24) | `occurrence_dataset` | `global` | `time_series` | `open` | `publisher` |
| [BirdLife range and habitat maps](https://datazone.birdlife.org/dataset-information) | `range_map` | `global` | `static` | `request` | `publisher` |
| [North American Breeding Bird Survey](https://www.usgs.gov/data/2026-release-north-american-breeding-bird-survey-dataset-1966-2025) | `survey_dataset` | `regional` | `annual` | `open` | `publisher` |
| [Christmas Bird Count](https://www.audubon.org/community-science/christmas-bird-count/explore-christmas-bird-count-data) | `survey_dataset` | `regional` | `annual` | `request` | `publisher` |
| [State of India's Birds](https://doi.org/10.5281/zenodo.23657926) | `survey_dataset` | `india` | `annual` | `open` | `data/birds/soib_2026/` |
| [Kerala Bird Atlas 2015-2020](https://doi.org/10.5061/dryad.zpc866t8g) | `survey_dataset` | `western_ghats` | `four_season` | `login` | `publisher` |
| [eBird India checklist](https://ebird.org/region/IN/illustrated-checklist) | `live_view` | `india` | `time_series` | `open` | `publisher` |
| [Kerala Bird Atlas CSV conversion](https://www.kaggle.com/datasets/jishnukoliyadan/kerala-bird-atlas-20152020) | `survey_dataset` | `western_ghats` | `four_season` | `open` | `data/birds/kerala_bird_atlas_csv/` |
| [BirdCLEF 2024 Western Ghats bird audio](https://www.kaggle.com/competitions/birdclef-2024) | `ml_dataset` | `western_ghats` | `time_series` | `login` | `publisher` |
| [BirdSet](https://huggingface.co/datasets/DBD-research-group/BirdSet) | `ml_dataset` | `global` | `time_series` | `open` | `publisher` |
## Animals

| Source | Type | Place | Season | Access | In this repo |
|---|---|---|---|---|---|
| [GBIF animal occurrences](https://www.gbif.org/occurrence/search) | `platform` | `global` | `time_series` | `open` | `publisher` |
| [Movebank animal tracking](https://www.movebank.org/cms/movebank-content/access-data) | `platform` | `global` | `time_series` | `login` | `publisher` |
| [Movebank Data Repository](https://www.movebank.org/cms/movebank-content/data-repository) | `tracking` | `global` | `time_series` | `open` | `publisher` |
| [IUCN Red List spatial data](https://www.iucnredlist.org/resources/spatial-data) | `range_map` | `global` | `static` | `login` | `publisher` |
| [LILA BC camera traps](https://lila.science/datasets) | `camera_trap` | `global` | `time_series` | `open` | `publisher` |
| [Wildlife Insights public downloads](https://www.wildlifeinsights.org/get-started/download/public-downloads) | `platform` | `global` | `time_series` | `login` | `publisher` |
| [Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti) | `camera_trap` | `regional` | `time_series` | `open` | `data/animals/snapshot_serengeti/` |
| [CamTrapAsia](https://doi.org/10.5281/zenodo.10780971) | `camera_trap` | `regional` | `time_series` | `open` | `data/animals/camtrapasia/` |
| [Western Ghats mammal occurrences](https://doi.org/10.15468/yv8qss) | `occurrence_dataset` | `western_ghats` | `time_series` | `open` | `data/animals/western_ghats_mammals/` |
| [Zoological Survey of India fauna checklists](https://zsi.gov.in/impo-link/17?page=3) | `checklist` | `india` | `static` | `open` | `publisher` |
| [WCS Camera Traps](https://lila.science/datasets/wcscameratraps) | `camera_trap` | `global` | `time_series` | `open` | `data/animals/wcs_camera_traps/` |
| [SWG Camera Traps 2018-2020](https://lila.science/datasets/swg-camera-traps) | `camera_trap` | `regional` | `time_series` | `open` | `data/animals/swg_camera_traps/` |
| [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps) | `camera_trap` | `regional` | `time_series` | `open` | `../data/raw/caltech_camera_traps.json.zip` |
## Mixed life

| Source | Type | Place | Season | Access | In this repo |
|---|---|---|---|---|---|
| [iNaturalist research-grade observations](https://www.gbif.org/dataset/50c9509d-22c7-4a22-a47d-8c48425ef4a7) | `occurrence_dataset` | `global` | `time_series` | `open` | `publisher` |
| [Anamalai fruiting trees, birds, and mammals](https://doi.org/10.15468/2bqrzp) | `occurrence_dataset` | `western_ghats` | `phenology` | `open` | `data/animals/anamalai_frugivory/` |
| [India Biodiversity Portal](https://indiabiodiversity.org/) | `platform` | `india` | `time_series` | `login` | `publisher` |
| [Protected Areas of India](https://www.kaggle.com/datasets/krviswanathan/protected-areas-of-india) | `catalogue` | `india` | `static` | `open` | `data/mixed/protected_areas_india/` |
| [BirdCLEF+ 2025](https://www.kaggle.com/competitions/birdclef-2025) | `ml_dataset` | `regional` | `time_series` | `login` | `publisher` |
| [BEANS: The Benchmark of Animal Sounds](https://github.com/earthspecies/beans) | `ml_dataset` | `global` | `time_series` | `open` | `publisher` |
| [RFCx Species Audio Detection](https://www.kaggle.com/c/rfcx-species-audio-detection) | `ml_dataset` | `regional` | `time_series` | `login` | `publisher` |
| [AnimalSpeak](https://huggingface.co/datasets/davidrrobinson/AnimalSpeak) | `ml_dataset` | `global` | `time_series` | `open` | `data/mixed/animalspeak/` |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | `ml_dataset` | `global` | `static` | `open` | `../data/raw/ESC-50-master/` |
| [FSC22](https://doi.org/10.21227/40ds-0z76) | `ml_dataset` | `global` | `static` | `open` | `data/mixed/fsc22/` |
| [FSD50K](https://doi.org/10.5281/zenodo.4060432) | `ml_dataset` | `global` | `static` | `open` | `data/mixed/fsd50k/` |
| [AudioSet](https://research.google.com/audioset/download.html) | `ml_dataset` | `global` | `static` | `open` | `data/mixed/audioset/` |
| [BioCLIP 2](https://huggingface.co/imageomics/bioclip-2) | `derived_product` | `global` | `static` | `open` | `publisher` |
| [TreeOfLife-200M](https://huggingface.co/datasets/imageomics/TreeOfLife-200M) | `ml_dataset` | `global` | `static` | `open` | `publisher` |
| [GBIF Backbone Taxonomy](https://doi.org/10.15468/39omei) | `catalogue` | `global` | `static` | `open` | `publisher` |
| [IUCN Red List assessments and API](https://api.iucnredlist.org/) | `catalogue` | `global` | `static` | `login` | `publisher` |
| [Open-Meteo weather and elevation API](https://open-meteo.com/en/docs) | `platform` | `nilgiris` | `time_series` | `open` | `data/mixed/open_meteo_nilgiris/` |
| [NASA SRTM Global 1 arc second V003](https://doi.org/10.5067/MEASURES/SRTM/SRTMGL1.003) | `satellite_product` | `global` | `static` | `login` | `publisher` |
| [WorldClim 2.1 historical climate](https://www.worldclim.org/data/worldclim21.html) | `derived_product` | `global` | `four_season` | `open` | `publisher` |

Machine-readable index: [`sources.json`](sources.json) and [`sources.csv`](sources.csv).
