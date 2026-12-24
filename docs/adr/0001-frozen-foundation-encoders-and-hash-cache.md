# ADR 0001: Frozen Foundation Encoders with Content-Hash `.npz` Cache

## Status
Accepted (Stage 3, maintained through v2.2).

## Context
Ooty Hacks Mission 02 runs under a CPU-only local/free-tier constraint (`<= 512 MB` RAM on Render serving). Training deep multimodal backbones end-to-end violates compute budgets and risks overfitting on small bioacoustic/camera-trap splits (`n < 30` per class).

## Decision
Extract fixed-dimension features offline once via frozen pretrained models (`CLAP`, `BirdNET 3.0`, `BioCLIP 2`, `MegaDetector MDV5A`), persist per-observation `.npz` artifacts keyed by SHA-256 content hash under `cache/`, and run downstream heads, open-set scoring, discovery, and API serving strictly on cached embeddings without weights loaded at serving time (`ENABLE_LIVE_ANALYZE=0`).

## Consequences
- Cache hits serve in **`~7.9 ms`** cleanly offline and eliminate redundant neural inference.
- Pretrained foundation corpora may overlap upstream public taxa; disclosed explicitly as a proxy limitation everywhere in reports and README.
