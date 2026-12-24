---
title: Beyond the Canopy
emoji: 🦜
colorFrom: green
colorTo: indigo
sdk: docker
app_port: 7860
short_description: Multimodal biodiversity discovery & open-set wildlife API
---

# Beyond the Canopy

[![CI](https://github.com/gititachihub/beyond-the-canopy/actions/workflows/ci.yml/badge.svg)](https://github.com/gititachihub/beyond-the-canopy/actions/workflows/ci.yml)
[![CodeQL](https://github.com/gititachihub/beyond-the-canopy/actions/workflows/codeql.yml/badge.svg)](https://github.com/gititachihub/beyond-the-canopy/actions/workflows/codeql.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![Backend Coverage 81.04%](https://img.shields.io/badge/backend%20coverage-81.04%25-brightgreen)
![Frontend Coverage 88.29%](https://img.shields.io/badge/frontend%20coverage-88.29%25-brightgreen)
![Security Secrets 0](https://img.shields.io/badge/secrets%20scan-0%20leaks-success)

Mission 02 multimodal biodiversity discovery platform for Ooty Hacks 2026.

The platform ingests acoustic recordings and camera-trap imagery, separates non-biological noise, classifies known wildlife with calibrated probabilities, flags unfamiliar observations as `potential_unknown` or `ambiguous` instead of force-classifying them, clusters candidate unknown taxa per modality (`PCA -> HDBSCAN`), checks for sensor/site artefacts, ranks triage priority with full per-factor breakdowns, and generates deterministic number-backed explanations.

- **Canonical Deployment Links:**
  - **Live Dashboard (Vercel SPA):** `https://beyond-the-canopy-frontend.vercel.app`
  - **Live API & Root Explorer (Render Docker):** `https://beyond-the-canopy.onrender.com` (Interactive docs: `/docs`, Health: `/api/health`)
  - **Submission slides (PPTX in repo):** `submission/Beyond_the_Canopy_slides.pptx`
  - **Submission slides (PDF):** `https://drive.google.com/file/d/1yyf85c8bz4FkfC8ZQX-JSf6whO-cCPBM/view?usp=sharing`
  - **Demo video:** `https://drive.google.com/file/d/1bGqY-ajlCQOyK5UVTTWJNGJLM8TaZvfr/view?usp=sharing`
  - **Drive folder:** `https://drive.google.com/drive/folders/1NekoMzWB-6l0Ea_82iufL4VPF-uwowg7`

## Architecture

```mermaid
flowchart LR
    RAW["Audio / Images / Video / Tables"] --> DATA["Stage 2: Discover, Audit, Clean & Zero-Leakage Splits"]
    DATA --> EXT["Stage 3: CLAP + BirdNET 3.0 Gate / MegaDetector MDV5A + BioCLIP 2"]
    EXT --> CACHE["Content-Hash Cache (.npz)"]
    CACHE --> HEAD["Calibrated Heads (Temp Scaling) & Two-Stage Gate"]
    HEAD --> OS["Stage 4: Rank-Avg Open-Set + Support-Masked Fusion + Ecology Prior"]
    OS --> DISC["Stage 5: Per-Modality PCA->HDBSCAN, Artefact Chi2/V, Priority & Evidence"]
    DISC --> API["Stage 6: FastAPI v2 API + Curated <=40MB Media Bundle"]
```

## 60-Second Quickstart (API + Frontend)

```bash
# 1) Serve the API from precomputed outputs (works offline, no model weights required)
python -m venv .venv
.venv\Scripts\activate  # or: source .venv/bin/activate
pip install -r requirements.serve.txt
uvicorn app.server:app --host 0.0.0.0 --port 7860

# Or build and run the hardened non-root Docker image:
# docker build -t beyond-the-canopy . && docker run -p 7860:7860 beyond-the-canopy

# 2) Run the React dashboard locally in a second terminal
cd frontend && npm ci && npm run dev
```

## Full Pipeline & Verification Commands

```bash
pip install -r requirements.txt
pytest tests --cov=src --cov=app -q

# One-command full rebuild on any data folder (Stage 2 -> 3 -> 4 -> 5 -> media bundle)
python -m src.pipeline.run_all --config configs/default.yaml --root data/raw/working

# Smoke-test every live endpoint
python -m scripts.smoke_deploy --url http://127.0.0.1:7860
```

## Engineering, Security & Verification Docs

- **Quality & Rubric:** [Evaluation Criteria](docs/EVALUATION_CRITERIA.md), [Quality Scorecard](docs/QUALITY_SCORECARD.md), [Traceability Matrix](docs/TRACEABILITY.md), [Toolchain Evidence](docs/TOOLS_USED.md), [Test Report](docs/TEST_REPORT.md), [Performance Report](docs/PERFORMANCE.md), [Delivery Status](docs/DELIVERY_STATUS.md)
- **Security & Governance:** [Security Policy](SECURITY.md), [Threat Model](docs/THREAT_MODEL.md), [Contributing](CONTRIBUTING.md), [Changelog](CHANGELOG.md), [Attribution](ATTRIBUTION.md), [Citation](CITATION.cff)
- **Architecture Decisions:** [ADRs (0001–0006)](docs/adr/) — dual audio encoders, `PCA -> HDBSCAN`, calibrated rank-average open-set, evidence-aware fusion, offline Ghost occupancy, and Adaption optional isolation.
- **Note:** `docs/Beyond_the_Canopy_Project_Report.pdf` is omitted from the clean public Git export due to size/history hygiene; all verified numbers and architecture details live in [docs/WRITEUP.md](docs/WRITEUP.md).

## Measured Metrics (Proxy Evaluation Data)

Current **proxy working-set scores** (`543` indexed observations across `ESC-50` + `Caltech Camera Traps` `[PROXY DATA]` on zero-leakage frozen `v2` splits; note `n < 30` per-modality slices are `low-n, indicative`):

- **Primary — Strict end-to-end gated `test_known` accuracy (`n=43`):** **`0.6279`** (`27/43`, `95% CI [0.535, 0.721]`). The earlier score was **`0.5581`** (`24/43`). The audio gate change was informed by inspecting held-out `test_known` errors (`n=23`, `11/23 -> 14/23`) before fitting `audio_min_quality_floor: 0.04` on `calib` (`n=19` bio + `n=25` noise). **`0.6279` is not an untouched test result.** Audio `0.6087` `n=23 low-n`, Vision `0.6500` `n=20 low-n`.
- **Secondary — Candidate-inclusive gated accuracy (`n=43`):** `0.7674` (`33/43`; counts `species OR candidate` on non-noise rows, matching Stage 4 `drop_modality.full`)
- **Secondary — Ungated closed-set accuracy (`n=43`):** `0.8605` (`37/43`; Audio `CLAP` = `1.000` `n=23 low-n`, Vision `BioCLIP 2` = `0.700` `n=20 low-n`, ignoring gates & open-set)
- **Open-set Rank-Avg AUROC (`test_known` vs held-out `test_unknown`):** Audio = `0.955` (`n=55`) | Vision = `0.640` (`n=56`)
- **Multi-set Unknown-Detection Proof (`data/eval_pack/`, 4 withheld sets/modality, `>=30` test items each; vs forced-guess softmax = `0.0%` unknown):**
  - Audio (`ESC-50` `clap`): AUROC `0.9645 ± 0.0215`, unknown flagged `@90%` known recall = `90.2% ± 8.0%`
  - Vision (`Caltech Camera Traps` only, `bioclip_2 whole_frame`): AUROC `0.8379 ± 0.0270`, unknown flagged `@90%` known recall = `42.3% ± 4.2%` (`61.5%` rejected `!=known`)
- **Real Xeno-canto Same-Family & Twist U1 (`42` real CC-no-ND recordings + `28` `[SIMULATED]` rows):** 4-set sister-species AUROC mean **`0.6777 ± 0.1007`** (CLAP; up to `0.8504` on `set_1_sister_barbet_and_koel`); Twist U1 unseen wildlife `13/30` (`43.3%`) flagged `potential_unknown` (`17/30` rejected from known). Known-species variants (`n=12`): crow `4/6` known, Grey Junglefowl mapped to rooster `4/6` known (`8/12` combined). Clip-level states are in [docs/WRITEUP.md](docs/WRITEUP.md). A BirdNET embedding ablation on the 84 clips was not run.
- **`/api/drift`:** not implemented. Live `GET /api/drift` on 24 Dec 2026 returned HTTP `404`.
- **Twist R2 / S Incremental Promotion (3 recording-disjoint splits, zero forgetting):** Old strict acc `0.6279 -> 0.6279` (drop `0.0`, `0/43` intrusion); held-out recording Recall `0.849 ± 0.009`, Precision `1.000`, ARI `0.747 ± 0.026` (vs BEFORE `81.8%` flagged `potential_unknown`, `8.8%` forced into old known).
- **Bonus Ghost Population (`100%` offline, CAL `n=60` sites / `2,400` units):** Bayes OOF Brier **`0.09029`** (vs Naive **`0.29202`**), AUROC **`0.94607`** (vs `0.88828`), trend acc (`n=600`) `76.7%` vs `53.8%`; nominal 95% intervals covered `100%` of CAL units (conservative, wider than nominal 95%). On BLIND (`60` sites, results cannot be verified against truth), MILP selects **`20` sites** (`cost=30/30`, `CENTRAL=6, NORTH=9, SOUTH=5`), matching greedy (`34.89%`) while beating random (`16.74%`) on CAL pseudo-blind capture.

## How We Used Adaption AI

Adaption AI (`adaptionlabs.ai/app`) was used as an optional data-curation and quality-audit layer behind `ADAPTION_API_KEY` (`src/adaption/`, with full offline fallback when absent and every call logged to [outputs/adaption_usage_log.jsonl](outputs/adaption_usage_log.jsonl)). Live `GET /api/adaption` on 24 Dec 2026 returned the usage-log record for `15` Nilgiris species and habitat cards (`dataset_id: 3c2ad452-09b2-458c-9f8c-2448fc8d7881`): `4.0` Grade `D` to `7.7` Grade `B`, `+92.5%`, recorded on 20 Dec. The same payload still reports that the evaluation endpoint no longer returns that run (`404` on the 23 Dec re-query). Twist manifest audits used `b7ea83f1-bdc2-4f29-8d10-b201bacb53fb`. Live Adaption web-app screenshots from the Mithul account are under [docs/adaption/](docs/adaption/EVIDENCE.md): Free plan, credits `1,000` to live ending balance `0`, and dashboard pages 1 and 2. On the 24 Dec 2026 recheck, three datasets were Success: `Beyond the Canopy TN Nilgiris bird profiles` Gain `87.5%` (`4.0` to `7.5`), `eco_profile_queries` Gain `105.0%` (`4.0` to `8.2`), and `nilgiris_weather_summaries` Gain `71%` (`7.0` to `7.5`). Five launched runs were still Running, with Gain not shown: `modis_habitat_summaries`, `beyond_canopy_capture_summaries`, camera trap traits, Kerala Bird Atlas, and Kerala bird profiles. Drafts were left unlaunched. Adaption Gain is a dataset-curation score, not the wildlife model score. Those live screenshots did not show dataset IDs `3c2ad452-09b2-458c-9f8c-2448fc8d7881` or `b7ea83f1-bdc2-4f29-8d10-b201bacb53fb`. See [docs/DELIVERY_STATUS.md](docs/DELIVERY_STATUS.md) and [docs/adaption/CHECKLIST.md](docs/adaption/CHECKLIST.md).

## Important Disclosures & Data Licences

- **Proxy site labels:** Demo site names assigned to proxy and simulated observations (`Sigur`, `Avalanche`, `Ooty_Shola`, `Pykara`, `Coonoor`, `Mudumalai`, flagged `PROXY SITE LABEL` in the API, UI, and reports) are synthetic labels for ecological-prior demonstration and are NOT the true geographic recording locations of the underlying `ESC-50` or `Caltech Camera Traps` files.

- **Pretrained-backbone & proxy disclosure:** Upstream frozen feature encoders (`CLAP`, `BirdNET 3.0`, `BioCLIP 2`, `MegaDetector MDV5A`) were pretrained on broad public natural-history/audio corpora that may include held-out test species. Within Beyond the Canopy, withheld species and all aliases (`configs/taxonomy_aliases.yaml`) are strictly excluded from classifier heads, calibration, open-set thresholds, ecological priors, and Adaption curation. Public evaluation packs use proxy sources whose audio and camera sensors were never co-located (`PAIR_*` rows are synthetic/label-joined demonstrations).
- **Satellite habitat guardrail:** MODIS LST/NDVI/EVI describe habitat context only (`can_detect_animals: false`) and never detect individual animals.
- **Data source licences:** `ESC-50` (`CC BY-NC 3.0` / Freesound `CC0`/`CC BY`), `Caltech Camera Traps / LILA BC` (`CDLA-Permissive-1.0`), `iNaturalist Nilgiris` (`CC0`/`CC BY`/`CC BY-NC`/`CC BY-SA`). See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md), [media/ATTRIBUTION.csv](media/ATTRIBUTION.csv), and [LICENSE](LICENSE).
- **Optional external keys:** `ADAPTION_API_KEY` and `ELEVENLABS_API_KEY` are strictly optional; core inference, discovery, explanations, and TTS browser fallback run offline cleanly. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for Hugging Face Spaces Docker instructions.
