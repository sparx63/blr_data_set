# Beyond the Canopy — Committed Proxy Demo Pack (`[PROXY DATA]`)

Small, self-contained evaluation & demo dataset committed under `data/demo_pack/` and mirrored to `../biodiversity_data/`.

## Contents
- `audio/known/`: 9 clean animal recordings from ESC-50 (`bird`, `dog`, `cat`, `cow`, `crow`).
- `audio/noise/`: 5 environmental/anthropogenic noise recordings from ESC-50 (`rain`, `wind`, `chainsaw`, `engine`, `thunderstorm`).
- `images/known/`: 10 LILA BC Caltech Camera Traps frames covering clear wildlife, blurry frames, dark night/IR frames, and 2 `empty` frames.
- `unknown_test/`: 3 held-out species × 5 samples each (`frog` audio, `sheep` audio, `bobcat` images) strictly excluded—along with all aliases from `configs/taxonomy_aliases.yaml`—from `known_species.yaml`.
- `known_species.yaml`: Known species whitelist with explicit unknown & alias exclusion checks.
- `MANIFEST.csv`: Complete provenance, split, source, licence, URL, and quality notes.

## Honest Disclosure
- **Proxy Data:** Audio (ESC-50, CC BY-NC 3.0) and camera-trap imagery (Caltech Camera Traps / LILA BC, CDLA-Permissive-1.0) are public benchmark datasets, **not** co-located field recordings from Nilgiris sensors.
- **No Sensor Co-Location:** Audio and image files originate from separate public archives; paired multimodal evaluation rows are synthetic proxy joins only.

## Regenerate
```bash
python -m scripts.build_demo_pack
```
