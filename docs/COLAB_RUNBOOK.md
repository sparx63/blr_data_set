# Colab / Kaggle Embedding Extraction Runbook

Use this workflow when official hackathon datasets exceed comfortable laptop CPU extraction times (especially full `BioCLIP 2` ViT-L/14 visual encoding over thousands of camera-trap frames or `CLAP` secondary audio embeddings).

Both local and Colab/Kaggle runs execute the **exact same script** (`scripts/extract_embeddings.py`) and write content-hash keyed `.npz` files into `cache/audio/` and `cache/vision/`.

---

## 1. What to Upload to Colab / Kaggle

Upload or clone ONLY the `blr_data_set` repo plus the clean data artifacts:
1. Branch `v2` of `blr_data_set` (includes `configs/`, `src/`, `scripts/`).
2. Manifest + raw/clean media referenced by `file_path` in `data/clean/observations_manifest.parquet`:
   - `data/clean/observations_manifest.parquet`
   - `data/clean/splits.json`
   - `data/raw/...` (or mounted Google Drive / Kaggle Input dataset path)

---

## 2. Exact Notebook Cells (Colab / Kaggle)

### Cell 1 — Clone `v2` & install dependencies
```python
!git clone -b v2 https://github.com/sparx63/blr_data_set.git
%cd blr_data_set
!pip install -q birdnet==1.7.0 megadetector==10.0.29 open-clip-torch==4.3.0 transformers==4.57.6 onnxruntime librosa soundfile scikit-learn pyyaml pydantic joblib pandas pyarrow
```

### Cell 2 — Stage dataset / manifest (if stored in Google Drive or Kaggle Input)
```python
# Example: copy or symlink raw media and manifest into ./data/
# !cp -r /content/drive/MyDrive/beyond_canopy/data/* ./data/
!ls -lh data/clean/observations_manifest.parquet
```

### Cell 3 — Prefetch model weights
```python
!python scripts/prefetch_models.py --config configs/default.yaml
# Optional: include secondary CLAP + DINOv2-small fallback:
# !python scripts/prefetch_models.py --config configs/default.yaml --include-optional
```

### Cell 4 — Run identical bulk embedding extractor (`cache/*.npz`)
```python
# Full BioCLIP 2 + MegaDetector + BirdNET 3.0:
!python scripts/extract_embeddings.py --config configs/default.yaml --save-media

# Optional: also extract CLAP secondary audio embeddings:
# !python scripts/extract_embeddings.py --config configs/default.yaml --secondary-audio
```

### Cell 5 — Package `cache/` for download back to laptop
```python
!zip -rq cache_bundle.zip cache/ outputs/spectrograms/ outputs/crops/
from google.colab import files
files.download("cache_bundle.zip")
```

---

## 3. After Downloading Back Locally

Unzip `cache_bundle.zip` inside `blr_data_set/` so files land at:
- `blr_data_set/cache/audio/*.npz`
- `blr_data_set/cache/vision/*.npz`

Then train calibrated heads locally on CPU in seconds with zero re-embedding:
```powershell
.\.venv\Scripts\python.exe -m src.models.train --config configs/default.yaml
```
`src.models.train` automatically resolves matching `content_hash` cache entries from `cache/*.npz`.
