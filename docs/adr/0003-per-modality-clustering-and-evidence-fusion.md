# ADR 0003: Separate-Space Clustering and Evidence-Aware Late Fusion

## Status
Accepted (Stage 5 & Final Stage U).

## Context
Audio and camera-trap observations are rarely co-located in real field deployments, and naive cross-modal mismatch rules falsely mark legitimate distinct animals (e.g., bird vocalization + passing deer) as contradictory conflicts.

## Decision
1. Cluster unfamiliar observations strictly inside each modality's **own** PCA -> HDBSCAN space (`src/discovery/cluster.py`) and flag clusters explained by device/site/hour (`Cramer's V` / chi-square) rather than hiding them.
2. Fuse audio and vision ONLY when explicit `link_id` or site+time proximity rules apply (`src/fusion/fuse.py`), classifying paired evidence into `supporting_same_event`, `independent_same_habitat` (non-conflict), or `contradictory_same_subject`.

## Consequences
- Missing optional modalities never reduce confidence; paired simulated demos (`PAIR_*`) are explicitly tagged `SIMULATED`.
