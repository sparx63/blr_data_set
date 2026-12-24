# Beyond the Canopy — API & Data Contract

**Version:** `2.2.0` (`543` canonical observations)  
**Contract Principle:** Canonical v2 contract only (`known | potential_unknown | noise | ambiguous`). **Use the live API server** (`uvicorn app.server:app --port 7860` or `https://beyond-the-canopy.onrender.com`) for frontend development — `app/mock_server.py` only holds legacy v2.0 fixture stubs (`9` rows) and lacks v2.1/v2.2 routes (`/api/events`, `/api/review/queue`, `/api/ghost/*`).

---

## 1. Input Observation Contract (`observations.csv` / JSON)

Each row in the input table (`data/clean/observations.csv` or official drop-in CSV) MUST conform to:

| Field | Type | Required | Description |
|---|---|---|---|
| `obs_id` | `string` | Yes | Unique observation identifier (e.g., `OBS_000123`, `AUD_1-100032-A-0`). |
| `timestamp` | `string` (ISO-8601) | Yes | Local/UTC capture time (e.g., `2026-12-19T06:42:00`). |
| `site` | `string` | Yes | Site identifier (e.g., `Ooty_Shola`, `Mudumalai`). |
| `device` | `string` | Yes | Recorder or camera trap ID (e.g., `REC_04`, `CAM_12`). |
| `lat`, `lon` | `number` | Yes | Decimal degrees WGS84. |
| `elevation_m` | `number` | No | Elevation in meters (defaults from site table if omitted). |
| `habitat` | `string` | No | Habitat class (e.g., `shola_forest`, `montane_grassland`). |
| `month` | `integer` (`1..12`) | No | Observation month (derived from `timestamp` if omitted). |
| `audio_file` | `string` (`""` if absent) | Yes | Path relative to project root (`.wav`, `.flac`, `.ogg`, `.mp3`; short clips or long soundscapes). |
| `image_file` | `string` (`""` if absent) | Yes | Path relative to project root (`.jpg`, `.png`, `.webp`). |
| `video_file` | `string` (`""` if absent) | No | Path relative to project root (`.mp4`, `.avi`, `.mov`; sampled frames evaluated via vision pipeline). |
| `link_id` | `string \| null` | No | Explicit co-location/pairing key; fusion occurs only when explicit link columns (`obs_id`, `link_id`, or `site`+`timestamp` window) match. |
| `modality` | `"audio" \| "image" \| "video" \| "both"` | No | Derived from media columns if omitted. |
| `split` | `"train" \| "cal_known" \| "val_known" \| "test_known" \| "test_unknown" \| "test_noise" \| "unlabeled"` | Yes | Evaluation / inference split. |
| `species` | `string \| null` | No | Ground-truth label (`null` or `""` for unlabeled field data). |
| `is_noise` | `boolean \| null` | No | Ground-truth noise/empty flag (`null` for unlabeled). |
| `source` | `string` | No | Provenance dataset (e.g., `ESC-50`, `Caltech Camera Traps`, `Official_2026`). |
| `pair_note` | `string` | No | Sensor pairing provenance note (e.g., co-located vs label-joined demo pair). |

---

## 2. Prediction Record JSON Schema (`outputs/predictions.json`)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://beyond-the-canopy.local/schemas/prediction.v2.json",
  "title": "ObservationPrediction",
  "type": "object",
  "required": [
    "obs_id",
    "timestamp",
    "site",
    "device",
    "split",
    "lat",
    "lon",
    "state",
    "species",
    "confidence",
    "investigation_priority",
    "cluster_id",
    "missing_modality_flags",
    "evidence",
    "fusion",
    "habitat",
    "cluster",
    "explanation"
  ],
  "properties": {
    "obs_id": { "type": "string" },
    "timestamp": { "type": "string", "format": "date-time" },
    "site": { "type": "string" },
    "device": { "type": "string" },
    "split": { "type": "string" },
    "lat": { "type": "number" },
    "lon": { "type": "number" },
    "true_species": { "type": ["string", "null"] },
    "pair_note": { "type": ["string", "null"] },

    "state": {
      "type": "string",
      "enum": ["known", "potential_unknown", "noise", "ambiguous"]
    },
    "species": {
      "type": ["string", "null"],
      "description": "Resolved species name when state=='known'; null for potential_unknown and noise; optional candidate for ambiguous."
    },
    "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
    "investigation_priority": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
    "priority_breakdown": {
      "type": "object",
      "properties": {
        "novelty_term": { "type": "number" },
        "cluster_support_term": { "type": "number" },
        "quality_term": { "type": "number" },
        "eco_anomaly_term": { "type": "number" },
        "agreement_term": { "type": "number" },
        "rarity_term": { "type": "number" },
        "penalties": { "type": "array", "items": { "type": "string" } }
      }
    },
    "cluster_id": {
      "type": ["string", "null"],
      "description": "Scoped cluster ID e.g. 'aud_0', 'img_2', or null when not clustered (known/noise/unclustered outlier)."
    },

    "missing_modality_flags": {
      "type": "object",
      "required": [
        "audio_missing",
        "image_missing",
        "audio_unreadable",
        "image_unreadable",
        "single_modality_fallback"
      ],
      "properties": {
        "audio_missing": { "type": "boolean" },
        "image_missing": { "type": "boolean" },
        "audio_unreadable": { "type": "boolean" },
        "image_unreadable": { "type": "boolean" },
        "video_missing": { "type": "boolean" },
        "single_modality_fallback": { "type": "boolean" }
      }
    },

    "audio": {
      "type": ["object", "null"],
      "properties": {
        "file": { "type": "string" },
        "sample_rate_hz": { "type": "integer" },
        "duration_s": { "type": "number" },
        "windows": { "type": "integer" },
        "bio_gate_passed": { "type": "boolean" },
        "is_noise": { "type": "boolean" },
        "p_noise": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "noise_ratio": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "wind_burst_score": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "overlap_count": { "type": "integer", "minimum": 0 },
        "quality": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "novelty": { "type": "number" },
        "top_species": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["species", "prob"],
            "properties": {
              "species": { "type": "string" },
              "prob": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
            }
          }
        },
        "birdnet_top_hints": {
          "type": "array",
          "items": {
            "type": "object",
            "properties": {
              "label": { "type": "string" },
              "score": { "type": "number" }
            }
          }
        },
        "spectrogram_url": { "type": ["string", "null"] }
      }
    },

    "image": {
      "type": ["object", "null"],
      "properties": {
        "file": { "type": "string" },
        "crop_url": { "type": ["string", "null"] },
        "quality": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "blur_var": { "type": "number" },
        "brightness": { "type": "number" },
        "bio_gate_passed": { "type": "boolean" },
        "animal_found": { "type": "boolean" },
        "detector_category": {
          "type": "string",
          "enum": ["animal", "person", "vehicle", "empty"]
        },
        "detector_confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "bbox_xywh_norm": {
          "type": ["array", "null"],
          "items": { "type": "number" },
          "minItems": 4,
          "maxItems": 4
        },
        "is_noise": { "type": "boolean" },
        "p_noise": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "novelty": { "type": "number" },
        "top_species": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["species", "prob"],
            "properties": {
              "species": { "type": "string" },
              "prob": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
            }
          }
        }
      }
    },

    "habitat": {
      "type": "object",
      "required": ["habitat", "elevation_m", "lst_c", "ndvi", "plausibility", "source", "can_detect_animals"],
      "properties": {
        "habitat": { "type": "string" },
        "elevation_m": { "type": "number" },
        "lst_c": { "type": "number" },
        "ndvi": { "type": "number" },
        "evi": { "type": ["number", "null"] },
        "season": { "type": ["string", "null"] },
        "plausibility": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "eco_anomaly": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "source": { "type": "string" },
        "can_detect_animals": { "const": false },
        "note": { "type": "string" }
      }
    },

    "fusion": {
      "type": "object",
      "required": ["state", "species", "candidate", "confidence", "modalities_used", "conflict", "plausibility"],
      "properties": {
        "state": { "type": "string", "enum": ["known", "potential_unknown", "noise", "ambiguous"] },
        "species": { "type": ["string", "null"] },
        "candidate": { "type": ["string", "null"] },
        "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "modalities_used": { "type": "array", "items": { "type": "string", "enum": ["audio", "image"] } },
        "conflict": { "type": "boolean" },
        "conflict_detail": { "type": ["string", "null"] },
        "plausibility": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "openset_scores": {
          "type": "object",
          "properties": {
            "novelty_fused": { "type": "number" },
            "threshold_applied": { "type": "number" },
            "band": { "type": "number" },
            "scoring_methods_used": { "type": "array", "items": { "type": "string" } },
            "msp_score": { "type": ["number", "null"] },
            "energy_score": { "type": ["number", "null"] },
            "knn_cosine_dist": { "type": ["number", "null"] },
            "mahalanobis_dist": { "type": ["number", "null"] },
            "embedder_disagreement": { "type": ["number", "null"] }
          }
        }
      }
    },

    "cluster": {
      "type": "object",
      "required": ["cluster_id", "modality_space", "size", "artefact_flag", "reasons"],
      "properties": {
        "cluster_id": { "type": ["string", "null"] },
        "modality_space": { "type": ["string", "null"], "enum": ["audio", "image", null] },
        "size": { "type": "integer", "minimum": 0 },
        "artefact_flag": { "type": "boolean" },
        "reasons": { "type": "array", "items": { "type": "string" } }
      }
    },

    "evidence": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["kind", "modality", "summary"],
        "properties": {
          "kind": {
            "type": "string",
            "enum": [
              "nearest_reference",
              "foundation_hint",
              "acoustic_feature",
              "detector_crop",
              "habitat_prior",
              "conflict_alert",
              "artefact_alert"
            ]
          },
          "modality": { "type": "string", "enum": ["audio", "image", "habitat", "fusion"] },
          "summary": { "type": "string" },
          "label": { "type": ["string", "null"] },
          "score": { "type": ["number", "null"] },
          "distance": { "type": ["number", "null"] },
          "ref_obs_id": { "type": ["string", "null"] },
          "media_url": { "type": ["string", "null"] }
        }
      }
    },

    "explanation": { "type": "string" },
    "review_status": {
      "type": ["object", "null"],
      "properties": {
        "status": { "type": "string", "enum": ["unreviewed", "confirmed", "reassigned", "flagged_noise", "novel_candidate"] },
        "reviewer_species": { "type": ["string", "null"] },
        "notes": { "type": ["string", "null"] },
        "updated_at": { "type": ["string", "null"], "format": "date-time" }
      }
    }
  }
}
```

---

## 3. Mock Examples for All Four States

Frontend developers can copy these 4 objects directly as mock fixtures.

### 3.1 `known` (Audio + Image Agreed)
```json
{
  "obs_id": "PAIR_nilgiri_thrush_01",
  "timestamp": "2026-12-19T06:42:00",
  "site": "Ooty_Shola",
  "device": "NODE_04",
  "split": "test_known",
  "lat": 11.4102,
  "lon": 76.695,
  "true_species": "myophonus_horsfieldii",
  "pair_note": "co-located acoustic + camera trap trigger",
  "state": "known",
  "species": "myophonus_horsfieldii",
  "confidence": 0.91,
  "investigation_priority": 0.09,
  "priority_breakdown": {
    "novelty_term": 0.14,
    "cluster_support_term": 0.15,
    "quality_term": 0.84,
    "eco_anomaly_term": 0.0,
    "agreement_term": 1.0,
    "rarity_term": 0.3,
    "penalties": ["known_state_downweight"]
  },
  "cluster_id": null,
  "missing_modality_flags": {
    "audio_missing": false,
    "image_missing": false,
    "audio_unreadable": false,
    "image_unreadable": false,
    "single_modality_fallback": false
  },
  "audio": {
    "file": "data/working/audio/nilgiri_01.wav",
    "sample_rate_hz": 32000,
    "duration_s": 5.0,
    "windows": 3,
    "bio_gate_passed": true,
    "is_noise": false,
    "p_noise": 0.06,
    "noise_ratio": 0.0,
    "wind_burst_score": 0.08,
    "overlap_count": 1,
    "quality": 0.88,
    "novelty": -0.62,
    "top_species": [
      { "species": "myophonus_horsfieldii", "prob": 0.89 },
      { "species": "turdus_simillimus", "prob": 0.07 }
    ],
    "birdnet_top_hints": [
      { "label": "Myophonus horsfieldii_Malabar Whistling-Thrush", "score": 0.86 }
    ],
    "spectrogram_url": "/media/spectrogram/PAIR_nilgiri_thrush_01.png"
  },
  "image": {
    "file": "data/working/images/nilgiri_01.jpg",
    "crop_url": "/media/crop/PAIR_nilgiri_thrush_01.jpg",
    "quality": 0.81,
    "blur_var": 312.4,
    "brightness": 0.44,
    "bio_gate_passed": true,
    "animal_found": true,
    "detector_category": "animal",
    "detector_confidence": 0.94,
    "bbox_xywh_norm": [0.31, 0.42, 0.24, 0.31],
    "is_noise": false,
    "p_noise": 0.03,
    "novelty": -0.51,
    "top_species": [
      { "species": "myophonus_horsfieldii", "prob": 0.84 },
      { "species": "turdus_simillimus", "prob": 0.09 }
    ]
  },
  "habitat": {
    "habitat": "shola_forest",
    "elevation_m": 2240.0,
    "lst_c": 14.8,
    "ndvi": 0.71,
    "evi": 0.48,
    "season": "winter",
    "plausibility": 0.96,
    "eco_anomaly": 0.0,
    "source": "modis_nilgiris_ndvi_evi + soib_2026_Tamil_Nadu",
    "can_detect_animals": false,
    "note": "Satellite LST and NDVI describe habitat context only and cannot detect individual animals."
  },
  "fusion": {
    "state": "known",
    "species": "myophonus_horsfieldii",
    "candidate": "myophonus_horsfieldii",
    "confidence": 0.91,
    "modalities_used": ["audio", "image"],
    "conflict": false,
    "conflict_detail": null,
    "plausibility": 0.96,
    "openset_scores": {
      "novelty_fused": -0.57,
      "threshold_applied": 0.85,
      "band": 0.15,
      "msp_score": 0.09,
      "energy_score": -4.2,
      "knn_cosine_dist": 0.11,
      "mahalanobis_dist": 1.8
    }
  },
  "cluster": { "cluster_id": null, "modality_space": null, "size": 0, "artefact_flag": false, "reasons": [] },
  "evidence": [
    {
      "kind": "nearest_reference",
      "modality": "audio",
      "summary": "Matches training call AUD_ref_017 (cosine distance 0.11)",
      "label": "myophonus_horsfieldii",
      "score": 0.89,
      "distance": 0.11,
      "ref_obs_id": "AUD_ref_017",
      "media_url": "/media/spectrogram/PAIR_nilgiri_thrush_01.png"
    },
    {
      "kind": "detector_crop",
      "modality": "image",
      "summary": "MegaDetector isolated animal box (0.94); BioCLIP 2 matched myophonus_horsfieldii",
      "label": "myophonus_horsfieldii",
      "score": 0.94,
      "distance": 0.14,
      "ref_obs_id": "IMG_ref_042",
      "media_url": "/media/crop/PAIR_nilgiri_thrush_01.jpg"
    },
    {
      "kind": "habitat_prior",
      "modality": "habitat",
      "summary": "Shola forest at 2240 m in winter matches SoIB Tamil Nadu prior (plausibility 0.96)",
      "label": "shola_forest",
      "score": 0.96,
      "distance": null,
      "ref_obs_id": null,
      "media_url": null
    }
  ],
  "explanation": "State known (0.91). Audio (BirdNET 3.0) and cropped camera-trap image (BioCLIP 2) agree on myophonus_horsfieldii. Habitat plausibility 0.96 in Ooty_Shola (LST 14.8 C, NDVI 0.71; satellite context only).",
  "review_status": { "status": "unreviewed", "reviewer_species": null, "notes": null, "updated_at": null }
}
```

### 3.2 `potential_unknown` (Clustered Acoustic Anomaly, Image Missing)
```json
{
  "obs_id": "AUD_unknown_frog_04",
  "timestamp": "2026-12-19T21:14:00",
  "site": "Avalanche",
  "device": "REC_02",
  "split": "test_unknown",
  "lat": 11.3,
  "lon": 76.5833,
  "true_species": "frog",
  "pair_note": "audio-only field recording",
  "state": "potential_unknown",
  "species": null,
  "confidence": 0.24,
  "investigation_priority": 0.87,
  "priority_breakdown": {
    "novelty_term": 0.91,
    "cluster_support_term": 0.88,
    "quality_term": 0.79,
    "eco_anomaly_term": 0.25,
    "agreement_term": 0.35,
    "rarity_term": 0.70,
    "penalties": []
  },
  "cluster_id": "aud_1",
  "missing_modality_flags": {
    "audio_missing": false,
    "image_missing": true,
    "audio_unreadable": false,
    "image_unreadable": false,
    "single_modality_fallback": true
  },
  "audio": {
    "file": "data/working/audio/1-121951-A-8.wav",
    "sample_rate_hz": 32000,
    "duration_s": 5.0,
    "windows": 3,
    "bio_gate_passed": true,
    "is_noise": false,
    "p_noise": 0.09,
    "noise_ratio": 0.0,
    "wind_burst_score": 0.11,
    "overlap_count": 2,
    "quality": 0.79,
    "novelty": 1.64,
    "top_species": [
      { "species": "insects", "prob": 0.31 },
      { "species": "chirping_birds", "prob": 0.19 }
    ],
    "birdnet_top_hints": [
      { "label": "Raorchestes_Bush Frog sp.", "score": 0.62 }
    ],
    "spectrogram_url": "/media/spectrogram/AUD_unknown_frog_04.png"
  },
  "image": null,
  "habitat": {
    "habitat": "montane_grassland",
    "elevation_m": 2100.0,
    "lst_c": 16.2,
    "ndvi": 0.58,
    "evi": 0.39,
    "season": "winter",
    "plausibility": 0.35,
    "eco_anomaly": 0.25,
    "source": "modis_nilgiris_ndvi_evi",
    "can_detect_animals": false,
    "note": "Satellite LST and NDVI describe habitat context only and cannot detect individual animals."
  },
  "fusion": {
    "state": "potential_unknown",
    "species": null,
    "candidate": "insects",
    "confidence": 0.24,
    "modalities_used": ["audio"],
    "conflict": false,
    "conflict_detail": null,
    "plausibility": 0.35,
    "openset_scores": {
      "novelty_fused": 1.64,
      "threshold_applied": 0.85,
      "band": 0.15,
      "msp_score": 0.69,
      "energy_score": -0.8,
      "knn_cosine_dist": 0.44,
      "mahalanobis_dist": 7.9
    }
  },
  "cluster": {
    "cluster_id": "aud_1",
    "modality_space": "audio",
    "size": 7,
    "artefact_flag": false,
    "reasons": []
  },
  "evidence": [
    {
      "kind": "foundation_hint",
      "modality": "audio",
      "summary": "Biological call passed gate (p_noise=0.09) but lies outside known training bank (novelty 1.64 > 1.00). BirdNET 3.0 zero-shot hints at amphibian vocalization.",
      "label": "Raorchestes_Bush Frog sp.",
      "score": 0.62,
      "distance": 0.44,
      "ref_obs_id": "AUD_ref_091",
      "media_url": "/media/spectrogram/AUD_unknown_frog_04.png"
    }
  ],
  "explanation": "State potential_unknown. Strong biological acoustic pattern far from all known training species; assigned to audio cluster aud_1 (7 recordings across 3 sites, no recorder artefact flagged). Not force-classified.",
  "review_status": { "status": "unreviewed", "reviewer_species": null, "notes": null, "updated_at": null }
}
```

### 3.3 `noise` (Empty Frame / Wind / Engine)
```json
{
  "obs_id": "IMG_empty_night_09",
  "timestamp": "2026-12-19T02:18:00",
  "site": "Sigur",
  "device": "CAM_09",
  "split": "test_noise",
  "lat": 11.5167,
  "lon": 76.7667,
  "true_species": "noise",
  "pair_note": "camera-trap image only",
  "state": "noise",
  "species": null,
  "confidence": 0.96,
  "investigation_priority": 0.04,
  "priority_breakdown": {
    "novelty_term": 0.05,
    "cluster_support_term": 0.15,
    "quality_term": 0.31,
    "eco_anomaly_term": 0.0,
    "agreement_term": 0.35,
    "rarity_term": 0.3,
    "penalties": ["noise_state_downweight"]
  },
  "cluster_id": null,
  "missing_modality_flags": {
    "audio_missing": true,
    "image_missing": false,
    "audio_unreadable": false,
    "image_unreadable": false,
    "single_modality_fallback": true
  },
  "audio": null,
  "image": {
    "file": "data/working/images/empty_09.jpg",
    "crop_url": null,
    "quality": 0.31,
    "blur_var": 82.0,
    "brightness": 0.18,
    "bio_gate_passed": false,
    "animal_found": false,
    "detector_category": "empty",
    "detector_confidence": 0.96,
    "bbox_xywh_norm": null,
    "is_noise": true,
    "p_noise": 0.96,
    "novelty": 0.12,
    "top_species": []
  },
  "habitat": {
    "habitat": "dry_deciduous",
    "elevation_m": 900.0,
    "lst_c": 29.8,
    "ndvi": 0.41,
    "evi": 0.25,
    "season": "winter",
    "plausibility": 0.4,
    "eco_anomaly": 0.0,
    "source": "modis_nilgiris_ndvi_evi",
    "can_detect_animals": false,
    "note": "Satellite LST and NDVI describe habitat context only and cannot detect individual animals."
  },
  "fusion": {
    "state": "noise",
    "species": null,
    "candidate": null,
    "confidence": 0.96,
    "modalities_used": ["image"],
    "conflict": false,
    "conflict_detail": null,
    "plausibility": 0.4,
    "openset_scores": { "novelty_fused": 0.12, "threshold_applied": 0.85, "band": 0.15, "msp_score": null, "energy_score": null, "knn_cosine_dist": null, "mahalanobis_dist": null }
  },
  "cluster": { "cluster_id": null, "modality_space": null, "size": 0, "artefact_flag": false, "reasons": [] },
  "evidence": [
    {
      "kind": "detector_crop",
      "modality": "image",
      "summary": "MegaDetector found no animal/person/vehicle above threshold (empty=0.96); biological gate rejected frame.",
      "label": "empty",
      "score": 0.96,
      "distance": null,
      "ref_obs_id": null,
      "media_url": "/media/image/data/working/images/empty_09.jpg"
    }
  ],
  "explanation": "State noise (0.96). MegaDetector classified frame as empty with no animal detections; routed out of species and novelty discovery queues.",
  "review_status": null
}
```

### 3.4 `PAIR_conflict_dog_cat` (Real Verified Output — Evidence-Aware Non-Conflict)
```json
{
  "obs_id": "PAIR_conflict_dog_cat",
  "timestamp": "2026-12-19T15:26:00",
  "site": "Mudumalai",
  "device": "PAIR_DEMO",
  "split": "test_known",
  "lat": 11.58,
  "lon": 76.53,
  "true_species": "conflict",
  "pair_note": "synthetic_cross_species_pair (proxy sensors not co-located)",
  "state": "known",
  "species": "dog",
  "confidence": 0.7773,
  "investigation_priority": 0.42,
  "cluster_id": null,
  "audio": {
    "file": "data/raw/working/audio/1-32318-A-0.wav",
    "bio_gate_passed": true,
    "top_species": [{ "species": "dog", "prob": 1.0 }],
    "birdnet_top_hints": [{ "label": "Canis familiaris_Domestic Dog", "score": 0.854 }]
  },
  "image": {
    "file": "data/raw/working/images/coyote_example.jpg",
    "detector_category": "animal",
    "top_species": [{ "species": "coyote", "prob": 0.44 }]
  },
  "fusion": {
    "state": "known",
    "species": "dog",
    "candidate": "dog",
    "confidence": 0.7773,
    "modalities_used": ["audio", "image"],
    "association_type": "independent_same_habitat",
    "association_reason": "Cross-taxon non-conflict in same habitat (terrestrial_carnivore 'dog' 1.00 + coyote 'coyote' 0.44); treated as independent co-occurring observations.",
    "associated_taxa": ["coyote", "dog"],
    "conflict": false,
    "conflict_detail": null,
    "plausibility": 0.4109,
    "openset_scores": {
      "novelty_fused": -0.4723,
      "threshold_applied": 1.2082,
      "band": 0.15,
      "scoring_methods_used": ["energy", "knn", "mahalanobis", "msp"],
      "msp_score": 0.5597,
      "energy_score": -3.4949,
      "knn_cosine_dist": 0.12,
      "mahalanobis_dist": 43.7105
    }
  },
  "explanation": "Observation PAIR_conflict_dog_cat is classified as known 'dog' (confidence=0.78, novelty=-0.47 < threshold 1.21, modalities=audio,image). Nearest training neighbor is 'dog' (cosine distance=0.016). Site Mudumalai (moist_deciduous, 980m) has plausibility=0.41, NDVI=0.72, temp=22.7C (habitat context only, does not detect animals).",
  "review_status": null
}
```

---

## 4. FastAPI Endpoints Contract

All live endpoints run on `PORT` (default `7860`, deployed at `https://beyond-the-canopy.onrender.com`; mock fixtures on `app/mock_server.py` are legacy v2.0 only). JSON errors use FastAPI standard `{"detail": "..."}`.

| Method & Path | Purpose | Query / Body Params | Response Shape |
|---|---|---|---|
| `GET /api/health` | Liveness + active model & config status | — | `{"status":"ok","version":"2.0.0","data_mode":"proxy","mock_mode":false,"git_commit":"...","data_run_id":"...","models":{"audio":"clap (birdnet_3_0 bio-gate)","vision_detector":"megadetector-MDV5A","vision_encoder":"bioclip_2 (whole_frame)"},"last_run_at":"...","record_count":543}` |
| `GET /api/predictions` | List observations with filtering & sorting | `state` (`known\|potential_unknown\|noise\|ambiguous`), `site`, `modality` (`audio\|image\|both`), `cluster_id`, `min_priority` (`float`), `search` (`str`), `sort_by` (`priority\|confidence\|timestamp`), `limit` (`int=100`), `offset` (`int=0`) | `{"total":543,"counts_by_state":{"known":249,"potential_unknown":56,"noise":208,"ambiguous":30},"items":[/* ObservationPrediction[] */]}` |
| `GET /api/predictions/{obs_id}` | Full detail for drawer inspection | Path: `obs_id` | Single `ObservationPrediction` object (`404` if missing). |
| `GET /api/metrics` | Evaluation metrics, accuracy reconciliation & calibrated thresholds | — | `{"n_records":543,"known_accuracy":0.7674,"candidate_including_ambiguous":0.7674,"strict_end_to_end":0.6279,"ungated_closed_set":0.8605,"accuracy_reconciliation":{...},"openset_auroc":0.7978,"unknown_recall":0.4792,"noise_f1":0.9574,"state_counts":{...},"thresholds":{"audio_novelty":1.2082,"image_novelty":1.3444,"audio_bio_gate":0.34,"image_detector_min":0.25},"artefact":{...},"dataset":{"is_proxy_data":true,"manifest_rows":548,...}}` |
| `GET /api/umap` | 2D scatter coordinates for `potential_unknown` + `ambiguous` | `modality_space` (`audio\|image`, optional) | `[{"obs_id":"AUD_...","modality_space":"audio","x":2.81,"y":2.62,"cluster_id":"aud_1","artefact_flag":false,"state":"potential_unknown","priority":0.87}]` |
| `GET /api/clusters` | Cluster summaries & artefact diagnostics | — | `{"associations":{"device":{"v":0.73,"flag":true},"site":{"v":0.29,"flag":false},"hour":{"v":0.64,"flag":true}},"clusters":[{"cluster_id":"aud_1","modality_space":"audio","size":7,"artefact_flag":false,"reasons":[],"top_sites":["Avalanche","Ooty_Shola"],"sample_obs_ids":["AUD_..."]}]}` |
| `GET /api/audit` | Data integrity, missing media & split tallies | — | `{"rows":557,"dupe_rows":0,"missing_pct":{...},"splits":{...},"species":{...},"missing_audio_files":0,"missing_image_files":0}` |
| `GET /api/habitat/sites` | Nilgiris sites, LST/NDVI/EVI & weather context | — | `{"can_detect_animals":false,"sites":[{"site":"Ooty_Shola","lat":11.4102,"lon":76.695,"elevation_m":2240,"habitat":"shola_forest","lst_c":14.8,"ndvi":0.71,"evi":0.48}]}` |
| `GET /api/whatif/{obs_id}` | Recompute fusion & open-set state dropping one sensor | Query: `drop` (`audio\|image`) | `{"obs_id":"...","dropped":"audio","state":"known","species":"cat","confidence":0.69,"modalities_used":["image"],"conflict":false,"openset_scores":{...},"note":"Recomputed via calibrated single-modality fusion."}` |
| `POST /api/speak` | Generate/serve spoken rationale (ElevenLabs or browser fallback) | Body: `{"obs_id":"...","text":null}` | `{"mode":"elevenlabs"\|"browser","url":"/media/narration/OBS.mp3","text":"...","reason":"..."}` |
| `POST /api/observations/{obs_id}/review` | Persist scientist triage decision (active-learning log) | Body: `{"status":"confirmed\|reassigned\|flagged_noise\|novel_candidate","reviewer_species":"...","notes":"..."}` | `{"obs_id":"...","review_status":{"status":"novel_candidate","reviewer_species":null,"notes":"Distinct call","updated_at":"2026-12-19T15:30:00Z"}}` |
| `POST /api/pipeline/run` | Trigger config-driven re-run on new/updated data | Body: `{"config_path":"configs/default.yaml","input_csv":null}` | `{"job_id":"run_20261219_1530","status":"running"}` (`202 Accepted`) |
| `GET /api/pipeline/status` | Poll background pipeline run | `job_id` (optional) | `{"job_id":"run_20261219_1530","status":"succeeded","stage":"complete","progress":1.0,"error":null}` |
| `GET /media/{kind}/{name:path}` | Serve raw/derived media (`audio`, `image`, `spectrogram`, `crop`, `narration`) | Path: `kind`, `name` | Binary media response (`audio/wav`, `image/jpeg`, `image/png`, `audio/mpeg`), restricted via `Path.is_relative_to`. |

---

## 5. Extended v2.1 Endpoints, Typed Extensions & Verified Examples

**OpenAPI Specification:** Regenerated from `app.server:app` via `python -m scripts.export_openapi` -> [docs/openapi.json](openapi.json).  
**Live Base URL:** `https://beyond-the-canopy.onrender.com` (Render free tier; cold wake ~30–60 s).  
**CORS Allowed Origins:** `http://localhost:5173`, `http://localhost:3000`, `http://127.0.0.1:5173`, `http://127.0.0.1:3000`, and `https://*.vercel.app` (`allow_origin_regex="https://.*\\.vercel\\.app"`).

### 5.1 `AudioDetail.events` & `GET /api/events` (`AudioEventInterval`)
Every `ObservationPrediction.audio` includes `events: AudioEventInterval[]` (`waveform_separation_claimed: false`).

```json
{
  "obs_id": "AUD_1-15689-A-4",
  "waveform_separation_claimed": false,
  "events": [
    {
      "event_id": "AUD_1-15689-A-4_ev_01",
      "start_s": 0.0,
      "end_s": 5.0,
      "duration_s": 5.0,
      "label": "Hyla meridionalis_Mediterranean Tree Frog",
      "canonical_label": "mediterranean_tree_frog",
      "confidence": 0.8019,
      "peak_score": 0.8181,
      "mean_quality": 0.9979,
      "bio_gate_passed": true,
      "mean_p_biological": 0.8658,
      "window_count": 3,
      "window_indices": [0, 1, 2],
      "evidence": "3 overlapping 3.0s window(s) [0.00s–5.00s], peak=0.818, mean_quality=1.00, p_bio=0.87; multi-label window scoring (no waveform separation).",
      "waveform_separation_claimed": false
    }
  ]
}
```

Summary response (`GET /api/events?include_simulated=true`):
```json
{
  "available": true,
  "waveform_separation_claimed": false,
  "audio_observations_processed": 368,
  "total_events_detected": 254,
  "overlap_eval": {
    "available": true,
    "simulated": true,
    "waveform_separation_claimed": false,
    "n_files": 6,
    "n_gt_intervals": 12,
    "n_pred_intervals": 12,
    "low_n_indicative": true,
    "interval_precision": 1.0,
    "interval_recall": 1.0,
    "interval_f1": 1.0,
    "mean_matched_iou": 0.7176,
    "overlap_pair_detection_rate": 1.0
  },
  "simulated_overlap_examples": [],
  "by_obs_id": {}
}
```

### 5.2 Evidence-Aware `FusionDetail` Extensions (`Observations`)
`FusionDetail` exposes typed pair classification (`single_modality | independent_same_habitat | supporting_same_event | contradictory_same_subject`), `association_reason: string | null`, `associated_taxa: string[]`, and `missing_optional_modality_note: string | null`. Missing optional modalities do **not** lower confidence (`single_modality_conf_scale: 1.0`).

### 5.3 `GET /api/registry` (`UnknownCandidateRegistry`)
```json
{
  "updated_at": "2026-12-19T22:08:26+00:00",
  "promotion_thresholds": {
    "min_recurrence": 6,
    "min_coherence": 0.74,
    "min_stability_ari": 0.75,
    "min_bio_share": 0.75,
    "require_no_artefact": true,
    "min_prototype_sim": 0.65,
    "support_radius_scale": 0.82
  },
  "total_entries": 5,
  "promoted_count": 2,
  "candidate_count": 3,
  "entries": [
    {
      "unknown_id": "UNKNOWN-AUD-02",
      "cluster_id": "aud_1",
      "modality": "audio",
      "status": "promoted",
      "recurrence": 15,
      "coherence": 0.8456,
      "stability_ari": 0.8988,
      "bio_share": 1.0,
      "artefact_flag": false,
      "nearest_known_species": "pig",
      "nearest_known_distance": 0.4445,
      "is_confirmed_species": false,
      "discovery_note": "Potential discovery candidate pending expert verification; not a confirmed species."
    }
  ]
}
```

### 5.4 `GET /api/before-after`, `GET /api/report`, `GET /api/adaption`, `GET /api/unknown-proof`, `GET /api/twist-u1`
- **`GET /api/before-after`:** Returns `run_id`, `accuracy_reconciliation`, `old_test_known` (`before` vs `after`, `forgetting_accuracy_drop`), `new_class_intrusion`, `held_out_recording_eval` (`3-split` mean ± std), `runtime`, and `twist_u1_real_and_stress`.
- **`GET /api/report?format=json|html`:** Returns `{available, html_url, markdown, html, before_after, registry}` (or standalone HTML page when `format=html`).
- **`GET /api/adaption`:** Returns `{enabled, quality, explanations_audit, twist_audit, usage_log_count, usage_log[]}`.
- **`GET /api/unknown-proof`:** Returns `{runs[], summary}` from `outputs/unknown_proof.json` (4 held-out species runs vs forced-guess baseline).
- **`GET /api/twist-u1`:** Returns `{available, counts: {total: 70, real_xeno_canto: 42, simulated: 28}, real_novel_wildlife, variant_vs_candidate, simulated_degradation_vs_snr, real_xeno_canto_attribution}`.
- **`GET /api/xc-openset`:** Returns `{available, total_recordings, species_counts, n_held_out_sets, pretrained_encoder_disclosure, summary, runs[]}` from `outputs/xc_openset_eval.json` (AUROC, AUPR, FPR@95, unknown detection @ 90% known recall, known FRR, bootstrap 95% CIs across 4 same-family held-out Xeno-canto wildlife splits).

### 5.5 Immutable Audit Trail & Separate Human Review Endpoints
- **`POST /api/observations/{obs_id}/review`:** Body accepts `{action: "confirm"|"reject"|"correct_species"|"mark_uncertain"|"annotate_event_interval"|"review_cluster", reviewer, reason, corrected_species?, event_interval?: {start_s, end_s, label}, cluster_id?, cluster_verdict?}` (also supports legacy `{status, reviewer_species, notes}`). Appends separately to `outputs/reviews_store.jsonl`; never mutates AI predictions. Returns `{obs_id, review_status, action_record}`.
- **`GET /api/observations/{obs_id}/history`:**
  ```json
  {
    "obs_id": "AUD_1-15689-A-4",
    "original_ai_output": { "obs_id": "AUD_1-15689-A-4", "state": "potential_unknown", "confidence": 0.99 },
    "audit_trail": [ { "event_id": "aud_...", "file_hashes": {}, "models_and_versions": {}, "preprocessing_params": {}, "scores_and_thresholds": {}, "gate_result": {}, "openset_scores": {}, "modalities": {}, "final_decision": {}, "cluster_membership": {}, "registry_id": "UNKNOWN-AUD-02", "priority_breakdown": {} } ],
    "reassessments": [ { "run_id": "...", "before_state": "potential_unknown", "after_state": "known", "after_label": "UNKNOWN-AUD-02" } ],
    "human_reviews": [],
    "ai_output_mutated": false
  }
  ```
- **`GET /api/review/queue`:** Query `limit`, `offset`, `include_reviewed`, `state`, `include_artefacts`. Returns `{total_candidates, unreviewed_count, ephemeral_storage_note, items: ReviewQueueItem[]}`.
- **`GET /api/reviews/export?format=json|jsonl|csv`:** Downloads all human review actions with Render ephemeral-storage reminder header/field.

### 5.6 Media Endpoints (`GET /api/media/...`)
- **`GET /api/media/status/{obs_id}`:** `{ "obs_id": "AUD_1-15689-A-4", "media_included": true, "status": "included", "files": ["audio/AUD_1-15689-A-4.ogg", ...] }`.
- **`GET /api/media/{kind}/{name}`:** Returns file binary (`200 OK`) when included in the `<= 40 MB` curated bundle, OR returns `200 OK` JSON `{ "media_included": false, "status": "media not included", "kind": "...", "requested": "..." }` instead of HTTP 500/404 when unbundled.

### 5.7 Bonus Mission: Ghost Population Endpoints (`v2.2.0`)
- **`GET /api/ghost/summary`:** CAL validation metrics **first** (`bayesian_oof_cv`, `naive_raw_detection_baseline`, `interval_coverage`, `trend_accuracy_bayes_vs_naive`, `optimizer_loss_capture_bayes_vs_greedy_naive_random`), followed by `blind_results`, `cleaning_highlights`, `epistemic_note`, and `frozen_params_sha256`.
- **`GET /api/ghost/audit`:** Complete itemized cleaning log (`normalisations`, `deduplication`, `parsing_and_missing`, `effort_and_suspect`, `join_checks`, `final_row_counts`).
- **`GET /api/ghost/cal-validation`:** Full 5-fold CAL site-CV report (`per_wave_occupancy_and_rmse`, `interval_coverage`, `detection_recovery`, `conditional_independence_check`, `trend_classification_eval`, `optimizer_pseudo_blind_eval`).
- **`GET /api/ghost/detection-model`:** Fitted $p_{11}/p_{10}$ OOF calibration by effort bin & firmware/modality, `model_score` ablation, and standardized covariate effects.
- **`GET /api/ghost/sites`:** Paginated `GhostPsiPage` (`split`, `region`, `site_id`, `species_id`, `wave`, `min_psi`, `limit`, `offset`) returning `psi0`, `psi`, `psi_low`, `psi_high`, `posterior_variance`, `n_usable_surveys`, `total_effort`, `raw_detection_rate`, `any_habitat_imputed`.
- **`GET /api/ghost/trends`:** Paginated `GhostTrendsResponse` (`split`, `region`, `species_id`, `guild`, `trend_class`, `masked_only`) returning `naive_delta`, `delta_psi`, 95% CI, `trend_class` (`GENUINE_LOSS | GHOST_DECLINE | FALSE_INCREASE | STABLE | GENUINE_GAIN | insufficient_data`), `masked_by_false_positives`, `driver_attribution`, plus `cal_aggregates` & `blind_aggregates`.
- **`GET /api/ghost/optimizer`:** BLIND MILP verification plan (`selected_sites[]` with rationale, `total_cost <= 30`, `region_counts`, `constraints_check`, greedy + naive baselines, and CAL pseudo-blind validation).

---

## 6. CHANGELOG
- **`v2.2.0` (`Bonus Mission: The Ghost Population`):**
  - Added `GET /api/ghost/summary`, `/audit`, `/cal-validation`, `/detection-model`, `/sites`, `/trends`, and `/optimizer` (`GhostPsiPage`, `GhostTrendsResponse` Pydantic schemas) serving precomputed 100%-offline Bayesian occupancy, trend, and MILP outputs.
- **`v2.1.0` (`Stage U`):**
  - Added `AudioEventInterval[]` to `AudioDetail.events` and `GET /api/events` (`waveform_separation_claimed: false`).
  - Added evidence-aware association fields (`association_type`, `association_reason`, `associated_taxa`, `missing_optional_modality_note`) to `FusionDetail`; removed automatic species-mismatch `ambiguous` rule and missing-modality confidence penalty (`single_modality_conf_scale: 1.0`). All changes are backward-compatible additive fields.
  - Added `GET /api/twist-u1` (42 real CC Xeno-canto recordings + 28 `simulated=true` stress tests).
  - Added `GET /api/observations/{obs_id}/history`, `GET /api/review/queue`, `GET /api/reviews/export`, and 6 action types on `POST /api/observations/{obs_id}/review` without breaking legacy `{status, reviewer_species, notes}` payloads.
  - Explicit CORS origins for `localhost:5173`, `localhost:3000`, and `https://*.vercel.app` regex; committed `docs/openapi.json`.
- **`v2.0.0` (`Stages 1–6 / R2 / S`):** Canonical lowercase v2 contract (`known | potential_unknown | noise | ambiguous`), `/api/before-after`, `/api/registry`, `/api/report`, `/api/adaption`, `/api/unknown-proof`, curated `/api/media/*` bundle.
