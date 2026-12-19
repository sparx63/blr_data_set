# AudioSet label tables

Open AudioSet CSV label files and the AudioSet ontology, downloaded on 19 December 2026. YouTube audio and the 2.4 GB feature archive were not stored.

Download page: https://research.google.com/audioset/download.html

CSV files:

- https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv
- https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/eval_segments.csv
- https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/balanced_train_segments.csv

Ontology: https://raw.githubusercontent.com/audioset/ontology/master/ontology.json

Counts checked in the stored files:

- `class_labels_indices.csv`: 527 class rows
- `eval_segments.csv`: 20,371 segment rows after the three comment lines. The file header reports `num_segs=20371`. The download page text says 20,383 segments.
- `balanced_train_segments.csv`: 22,160 segment rows after the three comment lines. The file header reports `num_segs=22160`. The download page text says 22,176 segments.
- `ontology.json`: 632 ontology records

The unbalanced training CSV is 101,468,408 bytes and lists about 2.04 million segments. It was not stored.

License on the download page: AudioSet dataset CC BY 4.0; ontology CC BY-SA 4.0.

Citation: Gemmeke, J. F., Ellis, D. P. W., Freedman, D., Jansen, A., Lawrence, W., Moore, R. C., Plakal, M., and Ritter, M. Audio Set: An ontology and human-labeled dataset for audio events. ICASSP 2017. Download page: https://research.google.com/audioset/download.html
