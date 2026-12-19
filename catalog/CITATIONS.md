# Citations and licenses

Use the publisher citation when you reuse a table. Local samples keep the original license.

## Tables stored in this repository

### SeasonWatch

SeasonWatch Citizen Scientist Network (2026). SeasonWatch - Tree Phenology Dataset (India). Nature Conservation Foundation. GBIF. https://doi.org/10.15468/kdtw96

License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The files in `data/plants_forests/seasonwatch/` are the Nilgiris bounding-box sample of the Darwin Core archive published at https://cloud.gbif.org/asia/resource?r=seasonwatch-ncfindia. The full archive downloaded on 19 December 2026 contained 957,050 occurrence records.

### MODIS MOD13Q1

Didan, K. MODIS/Terra Vegetation Indices 16-Day L3 Global 250 m SIN Grid V061. NASA EOSDIS Land Processes DAAC.

Local sample downloaded from the ORNL DAAC MODIS web service: https://modis.ornl.gov/rst/api/v1/

The sample covers six Nilgiris coordinates used by this project: Ooty Shola, Avalanche, Mudumalai, Pykara, Coonoor, and Sigur.

### State of India's Birds 2026

State of India's Birds Partnership. State of India's Birds: Range, trends, and conservation status. Zenodo. https://doi.org/10.5281/zenodo.23657926

Concept DOI: https://doi.org/10.5281/zenodo.11124589

License: MIT

Portal: https://stateofindiasbirds.in/

### CamTrapAsia

Mendes, Calebe and Luskin, Matthew. CamTrapAsia: a dataset of tropical forest vertebrate communities from 239 camera trapping studies. Zenodo. https://doi.org/10.5281/zenodo.10780971

License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The vendored captures table has 4,554 survey-by-taxon rows. The dataset description reports 278,260 records of 371 species.

### Western Ghats mammals

Nature Conservation Foundation (2026). Occurrence records of mammals from the Western Ghats (primarily Sakleshpur, Anamalais and Nilgiris, India) between November 2023 and February 2026. GBIF. https://doi.org/10.15468/yv8qss

License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

IPT: https://cloud.gbif.org/asia/resource?r=anam-mammals-2023-26

### Anamalai fruiting trees, birds, and mammals

Gopal, A., Mudappa, D., Raman, T. R. S., and Naniwadekar, R. Fruiting trees and their bird and mammalian visitors and seed predators in the Anamalai Hills, India. GBIF. https://doi.org/10.15468/2bqrzp

License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

IPT: https://cloud.gbif.org/asia/resource?r=ncf-ncbs-frugivory-anamalais

### Kerala Bird Atlas CSV conversion

Jha, A., Nameer, P. O., and Praveen, J. Kerala Bird Atlas 2015-2020. Dryad. https://doi.org/10.5061/dryad.zpc866t8g

License: CC0

Kaggle CSV conversion by Jishnu: https://www.kaggle.com/datasets/jishnukoliyadan/kerala-bird-atlas-20152020

The files in `data/birds/kerala_bird_atlas_csv/` are the CSV tables from that Kaggle page. `kba_data.csv` has 300,882 records.

### Flora of Kerala

Gowtham V Kakkatteth. Flora of Kerala. Kaggle. https://www.kaggle.com/datasets/gowthamvkakkatteth/flora-of-kerala

License on the Kaggle page: Apache 2.0. Observation rows in the downloaded file list `cc-by-sa`.

District boundaries in the same download are credited on the Kaggle page to Sajjad Anwar: https://github.com/geohacker/kerala/tree/master/geojsons

### WII Herbarium Dataset

Adhikari B S (2019). WII Herbarium Dataset. Wildlife Institute of India. GBIF. https://doi.org/10.15468/dhouv6

License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Kaggle mirror used for the download: https://www.kaggle.com/datasets/ashvin864/herbarium-dataset-wildlife-institute-of-india

The vendored `occurrence.txt` has 4,591 records.

### Forest Cover in India

Arjun Prasad Sarkhel. Forest Cover in India. Kaggle. https://www.kaggle.com/datasets/arjunprasadsarkhel/forest-cover-in-india

The Kaggle page credits ENVIS RP on Forestry and Forest Related Livelihoods.

License: [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)

### India forest cover compilation

Pritish Dugar. India Forest Cover & Reforestation 1987-2036. Kaggle. https://www.kaggle.com/datasets/pritish509/india-forest-cover

License on the Kaggle page: MIT. The page asks users to credit the original sources listed in `12_sources.csv`. This is a secondary compilation, not the Forest Survey of India report.

### Protected Areas of India

Krishnamurthy Viswanathan. Protected Areas of India. Kaggle. https://www.kaggle.com/datasets/krviswanathan/protected-areas-of-india

The Kaggle page cites the National Wildlife Database Centre, Wildlife Institute of India, January 2023: https://wiienvis.nic.in/Database/Protected_Area_854.aspx

License: Kaggle lists Other and points to https://wiienvis.nic.in/Content/Copyright_166.aspx

### FSD50K

Fonseca, E., Favory, X., Pons, J., Font, F., and Serra, X. (2020). FSD50K (Version 1.0). Zenodo. https://doi.org/10.5281/zenodo.4060432

License: FSD50K as a whole is CC BY 4.0. Individual clips keep the Freesound licenses recorded in the clip-info files.

The files in `data/mixed/fsd50k/` are the ground-truth, metadata, and documentation archives. Checked ground-truth rows: 40,966 development clips and 10,231 evaluation clips. Audio archives were not stored.

### AudioSet

Gemmeke, J. F., Ellis, D. P. W., Freedman, D., Jansen, A., Lawrence, W., Moore, R. C., Plakal, M., and Ritter, M. Audio Set: An ontology and human-labeled dataset for audio events. ICASSP 2017.

Download page: https://research.google.com/audioset/download.html

License: AudioSet dataset CC BY 4.0; ontology CC BY-SA 4.0.

The files in `data/mixed/audioset/` are class labels, the ontology, evaluation segments, and balanced training segments. Checked segment rows: 20,371 evaluation and 22,160 balanced train. The unbalanced training CSV was not stored.

### FSC22

Bandara, M., Jayasundara, R., Ariyarathne, I., Meedeniya, D., and Perera, C. FSC22 Dataset. IEEE DataPort. https://doi.org/10.21227/40ds-0z76

IEEE DataPort license: Creative Commons Attribution. The GitHub LICENSE file is CC0 1.0.

GitHub: https://github.com/IRMIOT/FSC22

The file in `data/mixed/fsc22/` is the metadata CSV with 2,025 rows. Audio was not stored.

### AnimalSpeak

Robinson, D. AnimalSpeak. Hugging Face. https://huggingface.co/datasets/davidrrobinson/AnimalSpeak

License: CC BY-NC-SA 4.0

The file in `data/mixed/animalspeak/` is the first 500 data rows of `AnimalSpeak_limited.csv`. The full file checked on 19 December 2026 has 894,256 rows.

### WCS Camera Traps

Wildlife Conservation Society. WCS Camera Traps. LILA BC. https://lila.science/datasets/wcscameratraps

License: Community Data License Agreement (permissive variant)

The files in `data/animals/wcs_camera_traps/` are the class-level annotation zip, species list, and recommended splits. Images were not stored.

### SWG Camera Traps

SWG (2021). Northern and Central Annamites Camera Traps 2.0. IUCN SSC Asian Wild Cattle Specialist Group's Saola Working Group. Hosted by LILA BC. https://lila.science/datasets/swg-camera-traps

License: Community Data License Agreement (permissive variant)

The files in `data/animals/swg_camera_traps/` are the class-level annotation zip and the 120-row class list. Images were not stored.

### Snapshot Serengeti

Swanson, A. B., Kosmala, M., Lintott, C. J., Simpson, R. J., Smith, A., and Packer, C. (2015). Snapshot Serengeti, high-frequency annotated camera trap images of 40 mammalian species in an African savanna. Scientific Data 2: 150026.

LILA BC: https://lila.science/datasets/snapshot-serengeti

License: Community Data License Agreement (permissive variant)

The files in `data/animals/snapshot_serengeti/` are the species list and the seasons 1-6 train/val split. Images and the combined annotation archives were not stored.

### Open-Meteo Nilgiris sample

Zippenfenig, P. (2023). Open-Meteo.com Weather API. Zenodo. https://doi.org/10.5281/ZENODO.7970649

License: CC BY 4.0. Attribute Open-Meteo and the underlying weather and elevation sources. License page: https://open-meteo.com/en/license

The file in `data/mixed/open_meteo_nilgiris/` has 2,196 daily rows for six Nilgiris sites in 2024. Elevation values come from Copernicus DEM GLO-90.

### ESC-50 and Caltech Camera Traps already stored for the demo

Piczak, K. J. ESC: Dataset for Environmental Sound Classification. ACM Multimedia 2015. Dataset: https://github.com/karolpiczak/ESC-50. License: CC BY-NC for ESC-50; CC BY for ESC-10.

Beery, S., Van Horn, G., and Perona, P. Recognition in Terra Incognita. ECCV 2018. Caltech Camera Traps on LILA BC: https://lila.science/datasets/caltech-camera-traps. License: Community Data License Agreement (permissive variant).

Catalogue READMEs under `data/mixed/esc50/` and `data/animals/caltech_camera_traps/` point at the existing demo files. Those files were not copied again.

## Sources indexed but kept at the publisher

The remaining sources are listed with their access pages in [`CLASSIFICATION.md`](CLASSIFICATION.md) and [`sources.csv`](sources.csv). Download those files from the publisher and follow that publisher's license.

Kerala Bird Atlas publisher archive: Jha, A., Nameer, P. O., and Praveen, J. (2021). Kerala Bird Atlas 2015-2020: features, outcomes and implications of a citizen-science project. Dryad. https://doi.org/10.5061/dryad.zpc866t8g. License CC0. Dryad currently asks for a login before file download. Project page: https://birdcount.in/kerala-bird-atlas/. The CSV conversion stored in this repository is cited above.

BirdCLEF 2024: Klinck, H., and others. BirdCLEF 2024. Kaggle. https://www.kaggle.com/competitions/birdclef-2024. License CC BY-NC-SA 4.0. The data page requires a Kaggle sign-in and acceptance of the competition rules. Files were not downloaded.

BirdCLEF+ 2025: Klinck, H., Cañas, J. S., Demkin, M., Dane, S., Kahl, S., and Denton, T. BirdCLEF+ 2025. Kaggle. https://www.kaggle.com/competitions/birdclef-2025. License CC BY-NC-SA 4.0. The data page lists 38,295 files and 12.38 GB and requires a Kaggle sign-in and the competition rules. Files were not downloaded.

RFCx Species Audio Detection: Rainforest Connection. Kaggle. https://www.kaggle.com/c/rfcx-species-audio-detection. License: Subject to Competition Rules. The data page lists 6,786 files and 61.55 GB. Files were not downloaded.

BirdSet: Rauch, L., and others. BirdSet. Hugging Face. https://huggingface.co/datasets/DBD-research-group/BirdSet. Card license CC BY-NC 4.0. Audio was not stored.

BEANS: Hagiwara, M., and others. BEANS: The Benchmark of Animal Sounds. https://github.com/earthspecies/beans. Benchmark code is MIT. Component dataset licenses vary. The full download was not stored.

BioCLIP 2: Gu, J., and others. BioCLIP 2. Hugging Face. https://huggingface.co/imageomics/bioclip-2. DOI https://doi.org/10.57967/hf/5765. License MIT. This is a model, not an observation table. Weights were not stored.

TreeOfLife-200M: Imageomics. https://huggingface.co/datasets/imageomics/TreeOfLife-200M. Compilation license CC0; source image licenses vary. The catalogue parquet was not stored.

GBIF Backbone Taxonomy: GBIF Secretariat (2023). Checklist dataset. https://doi.org/10.15468/39omei. License CC BY 4.0. The backbone zip was not stored.

IUCN Red List assessments: IUCN 2026. IUCN Red List of Threatened Species. Version 2026-2. https://www.iucnredlist.org/. API: https://api.iucnredlist.org/. An account and API key are required. No assessment table is stored. Spatial range maps remain cited by the existing IUCN spatial record.

NASA SRTM Global 1 arc second V003: NASA JPL (2013). NASA Land Processes Distributed Active Archive Center. https://doi.org/10.5067/MEASURES/SRTM/SRTMGL1.003. Download requires an Earthdata login. Tiles were not stored.

WorldClim 2.1: Fick, S. E., and Hijmans, R. J. (2017). WorldClim 2. International Journal of Climatology. https://doi.org/10.1002/joc.5086. Data page: https://www.worldclim.org/data/worldclim21.html. The about page says redistribution is not allowed without prior permission. Files were not stored.

Kaggle mirrors noted on existing catalogue records, and not stored again here:

- State of India's Birds 2020: https://www.kaggle.com/datasets/usharengaraju/state-of-indias-birds-2020
- eBird Indian Birds Observations: https://www.kaggle.com/datasets/arjunbasandrai/ebird-indian-birds-observations
- Xeno-Canto Birds from India: https://www.kaggle.com/datasets/gpreda/xenocanto-birds-from-india
