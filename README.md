# Beyond the Canopy

Mission 02 biodiversity discovery platform for Ooty Hacks 2026.

Tracked files and folder contents are listed in [`FILES.md`](FILES.md).

The system identifies known species from wildlife audio and camera-trap images, separates noise, flags unfamiliar observations instead of force-classifying them, clusters unknown patterns, and ranks observations for scientific review.

## What this is not

- Satellite thermal maps describe habitat (land-surface temperature and vegetation). They do not detect individual animals.
- ElevenLabs speaks explanations and can narrate a demo. It does not understand animal language or confirm a species by calling wildlife.
- Paired demo rows join public datasets by label. Those sensors were not co-located.

## Working dataset

Until official hackathon files arrive, the model is developed and tested on a disclosed public pack:

- ESC-50 animal and environmental recordings
- A Caltech Camera Traps / LILA image subset
- Frozen splits in `data/clean/splits.json`: `train`, `val_known`, `test_known`, `test_unknown`, `test_noise`

Held-out species (`sheep`, `frog`, `fox`, `bobcat`) act as fake unknowns.

## Setup

```bash
uv venv --python /usr/bin/python3.12 --system-site-packages .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Optional: copy `.env.example` to `.env` and set `ELEVENLABS_API_KEY`.

## Run

```bash
source .venv/bin/activate
python scripts/bootstrap_demo_data.py
python src/run_pipeline.py
python app/server.py
```

Open http://127.0.0.1:8000

One-command path after the dataset exists:

```bash
python src/run_pipeline.py && python app/server.py
```

## Outputs

- `outputs/predictions.json` — dashboard contract
- `outputs/metrics.json` — scores on the frozen test splits
- `outputs/umap_novel.csv` — unnamed-cluster plot
- `outputs/demo_examples.json` — one observation for each demo beat

Current working-set scores after the frozen split:

- Known top-1 accuracy: 0.911
- Open-set AUROC: 0.812
- Noise F1: 0.952

## Limitations

Public audio and camera-trap sources cover different species lists. Single-modality rows are expected. Official data can replace `data/clean/observations.csv` if the same columns are provided.

## Biodiversity source catalogue

Classified forest, plant, bird, and animal sources for the Nilgiris are in [`catalog/`](catalog/README.md). Small open tables are stored there. Larger archives stay with their publishers and can be refreshed with `python catalog/scripts/download_open_data.py`.

## Research papers

The literature used for this project is in [`research/`](research/README.md). The set covers passive acoustic monitoring, bird and animal sound recognition, noise handling, camera-trap detection, and a few related ecological papers from the same upload. Each PDF is stored with a short description of what the paper found and how it relates to this pipeline.
