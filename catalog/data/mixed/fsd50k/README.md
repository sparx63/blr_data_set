# FSD50K metadata tables

Open ground-truth and clip-metadata files from FSD50K, downloaded from Zenodo on 19 December 2026. The audio archives were not stored: they are split across multi-gigabyte zip parts.

Publisher: https://doi.org/10.5281/zenodo.4060432

Downloaded files, with sizes listed on the Zenodo page:

- `FSD50K.ground_truth.zip` (334.7 kB)
- `FSD50K.metadata.zip` (6.7 MB)
- `FSD50K.doc.zip` (7.0 kB)

Counts checked after extraction:

- `FSD50K.ground_truth/dev.csv`: 40,966 clip rows
- `FSD50K.ground_truth/eval.csv`: 10,231 clip rows
- `FSD50K.ground_truth/vocabulary.csv`: 200 class rows, no header
- `FSD50K.metadata/dev_clips_info_FSD50K.json`: 40,966 clip records
- `FSD50K.metadata/eval_clips_info_FSD50K.json`: 10,231 clip records
- `FSD50K.metadata/class_info_FSD50K.json`: 200 class records
- `FSD50K.metadata/pp_pnp_ratings_FSD50K.json`: 51,197 clip records
- `FSD50K.metadata/collection/collection_dev.csv`: 40,966 clip rows
- `FSD50K.metadata/collection/collection_eval.csv`: 10,231 clip rows
- `FSD50K.metadata/collection/vocabulary_collection_dev.csv`: 354 class rows
- `FSD50K.metadata/collection/vocabulary_collection_eval.csv`: 362 class rows

The Zenodo page reports 51,197 Freesound clips in 200 classes drawn from the AudioSet Ontology, totalling 108.3 hours.

License: `FSD50K.doc/LICENSE-DATASET` states that FSD50K as a whole is released under CC BY 4.0. Individual clips keep the Freesound licenses recorded in the clip-info JSON files, including CC0, CC-BY, CC-BY-NC, and Sampling+.

Citation: Fonseca, E., Favory, X., Pons, J., Font, F., and Serra, X. (2020). FSD50K (Version 1.0). Zenodo. https://doi.org/10.5281/zenodo.4060432
