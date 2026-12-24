# Open Data Sources, API Terms & Licences (`[VERIFIED]`)

Checked live against official endpoints and repository metadata before building the Demo Pack and Eval Pack (`2026-12-19`).

| Source | Endpoint / Archive | Auth / Key | Rate Limit & Terms Compliance | Licences Allowed & Attribution | Status in Stage 5A |
|---|---|---|---|---|---|
| **ESC-50** (`karolpiczak/ESC-50`) | Local archive `data/raw/ESC-50-master/` (`2,000` 5s WAV clips, `50` classes) | None | Local static MIT/CC archive; zero API polling | Dataset-wide **CC BY-NC 3.0** (individual Freesound clips **CC0** / **CC BY** per `ESC-50-master/LICENSE`); DOI `10.7910/DVN/YDEPUT` | **USED** (Demo Pack + Eval Pack Audio: all `440` animal + `400+` noise clips) |
| **Caltech Camera Traps (LILA BC)** | `caltech_images_20210113.json` + Azure LILA blob `cct_images/` (`243k+` frames) | None | Direct static blob fetch (throttled workers, cached locally) | **CDLA-Permissive-1.0** (NPS / USGS / Sara Beery / LILA BC) | **USED** (Demo Pack + Eval Pack Vision: camera-trap animals & `empty` / `car`) |
| **iNaturalist API v1** | `https://api.inaturalist.org/v1/observations` | None (free read tier) | Max `60 req/min` (`>=1.0s` sleep), descriptive `User-Agent`, `per_page<=200` | Filtered strictly via `photo_license` / sound `license_code` in `{cc0, cc-by, cc-by-nc, cc-by-sa}`; observer attribution stored in manifest; `null` rejected | **USED (Nilgiris Extension)** — Nilgiris `place_id=100697` / bounding box (`quality_grade=research`). Verified `8,525` CC photos + `78` Nilgiris CC audio recordings (`static.inaturalist.org`). Photos tagged **`image_style=naturalist_field_photo`** (`is_camera_trap=False`) and excluded from camera-trap-only claims. |
| **GBIF Occurrence API v1** | `https://api.gbif.org/v1/occurrence/search` | None (free read tier) | `limit<=300`, `offset<100000`, respectful throttling, `User-Agent` | Only **CC0 1.0**, **CC BY 4.0**, **CC BY-NC 4.0** media accepted; publisher `license` & `rightsHolder` stored per row | **CHECKED / SUPPORTED** — `444` Nilgiris Sound occurrences verified; audio binaries mostly link externally to Xeno-canto (`xeno-canto.org`) so audio download obeys target host rules cleanly without scraping. |
| **Xeno-canto API v3** | `https://xeno-canto.org/api/3/recordings` | **API key required** (`XENO_CANTO_API_KEY` in `.env`) | `key=` auth param; respectful `>=0.5s` pacing & 429 backoff; audio trimmed `<=10s` locally | Only CC licences allowing derivatives (`CC0`, `CC BY`, `CC BY-SA`, `CC BY-NC`, `CC BY-NC-SA`); `-ND` excluded; XC ID, URL, licence & recordist stored per row | **USED (Stage U Real Twist Batch)** — `cnt:India` Western Ghats/Indian wildlife: `3` novel species (`Psilopogon viridis`, `Psilopogon haemacephalus`, `Pycnonotus jocosus`) + `2` reference-variant species (`Corvus splendens` -> `crow`, `Gallus sonneratii` -> `hen`/`rooster`). |

---

## Camera-Trap vs Field-Photo Separation Policy
- Any photo sourced from iNaturalist or GBIF citizen-science observations is explicitly tagged `image_style="naturalist_field_photo"` (`is_camera_trap=False`) in `eval_manifest.parquet`.
- Camera-trap-specific detection/blank-frame/night-IR metrics filter strictly to `is_camera_trap=True` (LILA BC Caltech Camera Traps).
- All Demo & Eval audio+image pairs remain **unpaired single-modality observations** unless explicitly flagged as `synthetic_proxy_pair` from held-back evaluation files; real sensors were never co-located.
