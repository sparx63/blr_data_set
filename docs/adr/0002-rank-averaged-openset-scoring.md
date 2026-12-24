# ADR 0002: Empirically Selected Rank-Averaged Open-Set Scoring

## Status
Accepted (Stage 4 / Stage 4.5 Bake-Off).

## Context
Hand-tuned linear blends of raw MSP, energy, kNN cosine distance, and Mahalanobis scores scale inconsistently across modalities (audio `CLAP` vs camera-trap `BioCLIP 2`) and leak assumptions across unseen taxa.

## Decision
Compute all four open-set signals (`MSP`, `energy`, `kNN cosine`, `Ledoit-Wolf Mahalanobis`) fit strictly on `train`, rank their AUROC without peeking at `test_*` splits (`val_known`/`calib`-safe), rank-average the top 1–2 methods per modality (`src/openset/evaluate.py`), and calibrate acceptance/novelty thresholds strictly on `calib` (`90%` target known-class recall).

## Consequences
- Eliminates magic hand-tuned weights and adapts cleanly per modality (`0.9645` audio AUROC, `0.8379` camera-trap AUROC across 4 multi-set evaluations vs `0.0%` unknown flag rate on forced-guess softmax).
- Small sample counts (`n < 30`) remain explicitly annotated `low-n, indicative`.
