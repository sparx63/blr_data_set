# Beyond the Canopy v2 — Stage Progress & GSD Mission Log

## Stage 1 — Config, Contract & Mock Server (`DONE`)
- **Goal:** Branch `v2`, Python 3.11 `.venv`, pinned `requirements.txt`, `configs/default.yaml` + loader, v2 Pydantic schemas, `scripts/prefetch_models.py`, FastAPI mock server on port `8000`, and `docs/FRONTEND_HANDOFF.md`.
- **Outcome:** Complete (`e4eb43f`, `6befd62`). `pytest` `4 passed in 2.50s`; all 17 live port-8000 endpoints verified.
- **Deviations:** `prefetch_models.py` verified via `--dry-run` (full weights deferred to bulk embedding stage); `outputs/crops/` and `.pytest_cache/` added to `.gitignore`.

---

## Stage 2 — Data Layer (`DONE`)

### Plan & Outcome
- **Goal:** Build a config-driven, leakage-free, format-agnostic data ingestion layer (`src/data/`) capable of scanning any messy folder of audio, images, video, and tables, auditing media & labels, cleaning/normalizing via config rules, emitting a canonical manifest (`parquet` + `csv`) and deterministic group-level splits, and proving it on the baseline proxy pack (`ESC-50` + `Caltech` subset).
- **GSD Mission Tasks (All Done):**
  - `S2-T1`: Added `configs/taxonomy_aliases.yaml` and `data:`/`paths:` config in `configs/default.yaml` + `src/config_loader.py` (plus `openpyxl==3.1.5` in `requirements.txt`).
  - `S2-T2`: Implemented `src/data/discover.py` -> `outputs/data_profile.json`.
  - `S2-T3`: Implemented `src/data/audit.py` -> `outputs/audit_report.json` + `docs/DATA_AUDIT.md`.
  - `S2-T4`: Implemented `src/data/clean.py` -> `outputs/cleaning_log.json`.
  - `S2-T5`: Implemented `src/data/manifest.py` -> `data/clean/observations_manifest.{parquet,csv}` (+ `*_proxy.*` when proxy).
  - `S2-T6`: Implemented `src/data/splits.py` -> `data/clean/splits.json`; fixed `scripts/bootstrap_demo_data.py` leakage (`PAIR_*` drawn exclusively from unused `test_known` files, 543 unique-file rows).
  - `S2-T7`: Implemented `src/data/build.py` CLI and verified on messy fixture + proxy pack (`6 passed in 30.50s` via Ralph Loop in 2 iterations).
- **Proxy Pack Verification (`VERIFIED`):**
  - `python -m src.data.build --config configs/default.yaml --root data/raw/working` -> `548` media rows (`368` audio, `180` image), `0` corrupt, `0` conflicts, `23` near-dup image pairs, `16` labels normalized (`chirping_birds` -> `bird`), splits `{'train': 256, 'calib': 71, 'val_known': 55, 'test_known': 44, 'test_unknown': 70, 'test_noise': 52}` with `0` cross-split content-hash or group leakage.
- **Deviations & Tooling Checks:**
  - `test_unknown` (`70`) includes 2 non-held-out frames (`opossum=1, deer=1`) that shared a synthetic `burst::site::device::timestamp_min` group with held-out frames, kept together by design to prevent burst leakage.
  - `CodeRabbit` & `SonarQube (SonarLint)`: IDE-only extensions without standalone CLIs; self-reviewed diff + ran `ruff check` (minor unused `# noqa: E402` / `RUF046` nits only).
  - `Trivy 0.76.2`: `0` secrets found; flagged upstream CVEs in pinned `requirements.txt` ML packages (`pillow==11.3.0`, `transformers==4.57.6`, `torch==2.8.0+cpu`, `protobuf==3.20.1`).
- **Next:** Stage 3 — Bulk embedding (`scripts/embed_media.py` local + Colab/Kaggle, content-hashed `cache/*.npz`), biological gates, and open-set AUROC benchmarking (`docs/EXPERIMENTS.md`).

---

## Stage 3 — Audio + Vision Engines (`DONE`)

### Plan
- **Goal:** Fix near-duplicate split straddling in `src/data/splits.py`, build modular `src/audio/`, `src/vision/`, and `src/models/` engines with content-hashed caching (`cache/*.npz`), train calibrated known-species heads on `train`/`calib` splits, evaluate on `val_known`/`test_known` (clean vs low-quality), and provide portable local/Colab/Kaggle bulk embedding (`scripts/extract_embeddings.py` + `docs/COLAB_RUNBOOK.md`).
- **GSD Mission Tasks:**
  - `S3-T1`: `[DONE]` Merge near-duplicate image connected components into `group_id` in `src/data/splits.py` / `build.py`, assert zero near-dup split straddling, and regenerate clean proxy manifest & `splits.json`.
  - `S3-T2`: `[DONE]` Update `configs/default.yaml` & `src/config_loader.py` for Stage 3 audio/vision/head/calibration settings.
  - `S3-T3`: `[DONE]` Implement `src/audio/` (`windows.py`, `quality.py`, `features.py`, `embed.py`, `gate.py`) and remove shadowing `src/audio.py`.
  - `S3-T4`: `[DONE]` Implement `src/vision/` (`quality.py`, `detect.py`, `embed.py`) and remove shadowing `src/vision.py`.
  - `S3-T5`: `[DONE]` Implement `src/models/` (`heads.py`, `calibrate.py`, `train.py`) with LR vs MLP selection, `calib` temperature scaling, clean vs low-quality eval, `outputs/metrics.json`, and `docs/EXPERIMENTS.md`.
  - `S3-T6`: `[DONE]` Implement `scripts/extract_embeddings.py` (with sequential audio->vision unload to keep CPU RAM low) & `docs/COLAB_RUNBOOK.md`.
  - `S3-T7`: `[DONE]` Write `tests/test_stage3_engines.py`, pass `pytest` (`14/14`), run Trivy secret scan (`0` secrets), Ruff check, and commit on `v2`.
- **Outcomes & Deviations:**
  - `splits.py` Union-Find eliminated all `14/23` near-duplicate split straddlings on the proxy pack (`0/23` straddle).
  - First `src.models.train` run hit 1 Windows paging-file `OSError(1455)` when BirdNET, MegaDetector, and BioCLIP 2 were all resident; sequential audio->unload->vision extraction resolved it (`548/548` cached, `0` failures).
  - Measured proxy CPU latencies: `180.84 ms/audio_window` (`BirdNET 3.0 ONNX fp32`, `368` clips / `1104` windows) and `2964.79 ms/image` (`MegaDetector MDV5A + BioCLIP 2`, `180` images).
  - Proxy metrics (`test_known`): Audio `logreg` acc `0.9565` / macro-F1 `0.9619` (`noise_catch=1.0`, `n=47`); Vision `mlp` acc `0.65` / macro-F1 `0.6177` (`noise_catch=1.0`, `n=6`).
  - CodeRabbit / SonarLint IDE-only without CLI; Ruff & Trivy ran cleanly (`requirements.txt` pinned upstream deps have `49` Trivy advisories retained for model compatibility).
- **Next:** Stage 4 — Open-Set Scoring, Multimodal Fusion, Ecological Prior, UMAP/HDBSCAN Clustering & Explanations.

---

## Stage 4 — Open-Set Engine + Fusion + Ecology (`DONE`)

### Plan
- **Goal:** Using ONLY Stage 3 cached `.npz` embeddings and trained heads (`outputs/models_bundle.joblib`), build per-modality open-set scorers (`MSP`, `energy`, `kNN cosine`, `Mahalanobis`), evaluate & auto-select best 1-2 scores on AUROC/AUPR/FPR@95TPR, calibrate thresholds strictly on `calib`, implement support-masked late fusion with link-key & conflict checks, build bounded catalog-grounded ecological prior `P(species | site, habitat, elevation, season)`, and run a >=3 withheld-species discovery experiment.
- **GSD Mission Tasks:**
  - `S4-T1`: `[DONE]` Inspected catalog tables (`modis_nilgiris`, `open_meteo_nilgiris`, `soib_2026`, `western_ghats_mammals`) and removed shadowing Stage 0 `src/openset.py` / `src/fusion.py`.
  - `S4-T2`: `[DONE]` Implemented `src/openset/scores.py` (`msp`, `energy`, `knn` cosine, `mahalanobis` Ledoit-Wolf + diagonal fallback) fit strictly on `train` split only (with runtime split assertions), and calibrated normal-rank tail-aware thresholds strictly on `calib`.
  - `S4-T3`: `[DONE]` Implemented `src/openset/evaluate.py` (AUROC, AUPR, FPR@95%TPR on `test_known` vs `test_unknown` + noise vs biological; selects best 1-2 scores by AUROC) & `src/openset/decide.py` (two-stage gate + open-set `known | potential_unknown | ambiguous | noise` decision).
  - `S4-T4`: `[DONE]` Implemented `src/fusion/fuse.py` (support masking across audio/vision vocabularies, explicit `link_id` / `timestamp+site` pairing, missing-modality flags, cross-modal conflict -> `ambiguous` + evidence, drop-modality ablation) and `src/ecology/prior.py` (`P(species | site, habitat, elevation, season)` bounded `<=0.25`, plausibility + plain-language flag + thermal guardrail).
  - `S4-T5`: `[DONE]` Implemented `python -m src.openset.run --config configs/default.yaml` writing contract-validated `outputs/predictions.json` (`543` observations), `outputs/openset_eval.json`, `outputs/metrics.json`, `docs/EXPERIMENTS.md`, and ran 4 withheld-species sets.
  - `S4-T6`: `[DONE]` Wrote `tests/test_stage4_openset_fusion_ecology.py`, passed `pytest` (`19/19`), Trivy (`0` secrets), Ruff, and committed on `v2`.
- **Outcomes & Deviations:**
  - Replaced `[0,1]` hard-clipped rank quantiles in `scores.py` with `calib` normal-rank + tail-exceedance scoring so unfamiliar observations cleanly cross `calib_threshold + novelty_band` (`15` `potential_unknown` detected instead of saturating at `1.0`).
  - Selected top-2 open-set methods by AUROC: `energy` + `msp` (`rank_avg` AUROC `0.7921` audio, `0.5722` vision; noise-vs-bio AUROC `0.8997` audio, `0.9328` vision).
  - Cross-modal conflict detected `1` time (`PAIR_conflict_dog_cat` flagged `ambiguous` with `conflict_alert` evidence). Drop-modality eval recorded (`test_known`: `full=0.5349`, `drop_audio=0.2791`, `drop_image=0.2558`, `paired=1.0`).
  - Withheld-species experiment (`4` sets @ target known recall `0.90`): Audio unknown recall mean `0.6688` (`0.4062..1.0000`, std `0.2330`); Vision unknown recall mean `0.3607` (`0.1389..0.9000`, std `0.3127`).
- **Next:** Stage 5 — UMAP/HDBSCAN Unknown Clustering, Investigation Priority, Narrative Explanations & Interactive Pipeline Integration.

---

## Stage 4.5 — Diagnose + Bake-Off (`DONE`)

### Plan
- **Goal:** Root-cause Vision open-set AUROC (`0.57`, kNN `0.49`, Mahalanobis `0.40`), break down the `287` noise gate rejections across splits/species (tune gate thresholds strictly on `calib` if known recall is hurt), reconcile `0.911` baseline vs `0.535` Stage 4 accuracy, run an identical-split bake-off (Audio: BirdNET 3.0, CLAP/PANNs, concatenated pair, original baseline; Vision: BioCLIP 2 crops, BioCLIP 2 whole-frame, DINOv2-small, original baseline) with bootstrap 95% CIs, expand fusion test pairs if possible, fix real bugs with regression tests, and record decisions in `docs/DECISIONS.md` & `docs/EXPERIMENTS.md`.
- **GSD Mission Tasks:**
  - `S45-T1`: `[DONE]` Vision Bug Hunt identified `25%` (`5/20`) missed MegaDetector animals on `test_known` mixing whole-background & tight-crop frames (`knn std=0.0617` vs `0.0196`) + dark night-IR `empty` misclassifications.
  - `S45-T2`: `[DONE]` Broken-down `287` noise predictions (`81` bio false rejections: `11/24` `test_known` & `12/25` `val_known` audio); fixed quiet/low-freq vocalization guards in `src/audio/gate.py` & calibrated threshold strictly on `calib` (`0.34`), lifting audio `val_known` recall `0.52 -> 0.88` & `test_known` `0.54 -> 0.79` (`noise_vs_bio` AUROC `0.9611`).
  - `S45-T3`: `[DONE]` Reconciled `0.911` (`master` closed-set `candidate_accuracy` with `PAIR_dog_00` leakage; real `known_accuracy` was `0.7143`) vs `0.5349` (Stage 4 Before with zero leakage & broken gate) vs **`0.7674`** (Stage 4.5 After).
  - `S45-T4`: `[DONE]` Executed identical-split bake-off (`500x` stratified bootstrap 95% CIs): selected **`CLAP`** (`1.000` acc, `0.9552` AUROC) and **`BioCLIP 2 whole_frame`** (`0.700` acc, `0.6403` AUROC), keeping all others selectable via `configs/default.yaml`; recorded in `docs/DECISIONS.md` & `docs/EXPERIMENTS.md`.
  - `S45-T5`: `[DONE]` Evaluated `7` agreeing + `1` conflict reserved `test_known` fusion pairs (`full=0.8571`, `drop_audio=0.5714`, `drop_image=0.8571`), added regression tests (`tests/test_stage45_diagnose_bakeoff.py`), passed `pytest` (`22/22`), Ruff, Trivy, and committed on `v2`.

---

## Stage 5 — Discovery + Priority + Explanations (+ Part 0 Hygiene) (`DONE`)

### Plan
- **Goal:**
  - **Part 0 Hygiene:** Make `scripts/run_bakeoff.py` (`python -m scripts.run_bakeoff --config configs/default.yaml`) select model winners strictly on `val_known + calib` (never touching `test_*` for selection, flagging `CI overlap` / keeping default on inconclusive small-N, reporting `n < 30` as `"low-n, indicative"`), fix `README.md` `0.911` claim with honest proxy numbers & splits.
  - **Part 1 Discovery (`src/discovery/`):** Cluster `potential_unknown` (and optionally `ambiguous`) observations per modality in their OWN embedding space (`PCA -> HDBSCAN`, UMAP 2-D visualization only), compute silhouette/bootstrap stability (ARI)/coherence + held-out purity/ARI/NMI, run Cramér's V / chi-square artefact tests (`device`, `site`, `hour`), build rich cluster cards -> `outputs/clusters.json` & `outputs/umap_<modality>.csv`.
  - **Part 2 Priority (`src/priority/`):** Transparent per-factor normalized priority breakdown (`novelty`, `cluster_coherence`, `rarity`, `eco_anomaly`, `quality`, config weights) demoting artefact clusters (never hiding them).
  - **Part 3 Explanations (`src/explain/`):** Deterministic number-backed for/against `evidence[]` items + 2–3 sentence plain-language rationale with zero unbacked claims, preserving Adaption custom-eval compatibility hook.
- **GSD Mission Tasks:**
  - `S5-T1`: `[DONE]` Implemented `scripts/run_bakeoff.py` (val+calib selection, CI-overlap guard, `n<30` warnings), fixed `README.md` proxy scores, logged in `docs/EXPERIMENTS.md`.
  - `S5-T2`: `[DONE]` Removed shadowing `src/discovery.py` / `src/priority.py` / `src/explain.py`; built `src/discovery/cluster.py` (audio & image clustered separately: PCA->HDBSCAN, 2-D UMAP only, stability ARI, purity/ARI/NMI, Cramér's V + chi2 artefact test, rich cluster cards).
  - `S5-T3`: `[DONE]` Built `src/priority/score.py` & `src/explain/explain.py` (normalized breakdowns, artefact demotion, number-grounded for/against evidence, Adaption audit export hook).
  - `S5-T4`: `[DONE]` Ran `python -m src.discovery.run --config configs/default.yaml`: Audio (`n=50`, `3` clusters, silhouette `0.5011`, stability ARI `0.8988`, held-out purity `0.9630` / ARI `0.8279` / NMI `0.7642`, `n_labelled=33`); Image (`n=6`, `2` clusters, silhouette `0.1237`, stability ARI `0.6891`, purity `0.8000` / ARI `0.3182` / NMI `0.6853`, `n_labelled=6` low-n indicative).
  - `S5-T5`: `[DONE]` Passed `pytest` (`28/28`), Ruff (`0` errors), Trivy (`0` secrets), and committed on `v2`.

---

## Stage 5A — Evaluation Data + Unknown-Detection Proof (`DONE`)

### Plan
- **Goal:** Build a credible, reproducible, licence-disclosed evaluation suite (no hidden test peeking):
  1. **Committed DEMO PACK** (`../biodiversity_data/` mirrored to `data/demo_pack/`): `8-10` clean ESC-50 `audio/known/`, `5` ESC-50 `audio/noise/`, `10` LILA BC `images/known/` (clear, blurry, night/IR, 2 empty), `unknown_test/` (3 real species x 5 samples each, strictly absent incl. aliases from `known_species.yaml`), `MANIFEST.csv`, and `README.md`.
  2. **Gitignored EVAL PACK** (`scripts/build_eval_pack.py`): full ESC-50 + expanded LILA BC Caltech Camera Traps (`>= 30` samples in `test_known`, `test_unknown`, `test_noise` per modality, `>= 4` held-out species sets) + Nilgiris/Western Ghats CC-licensed open extension (API terms checked & documented in `docs/DATA_SOURCES.md`; non-camera-trap field photos explicitly flagged and isolated from camera-trap metrics; zero hash/group leakage; held-out names excluded from heads, calibration, prior, and Adaption curation).
  3. **Proof Script (`python -m scripts.prove_unknown --config configs/default.yaml`):** Runs >= 4 withheld-species evaluations end-to-end vs forced-guess softmax argmax baseline (0% unknown recall by definition), outputs `outputs/unknown_proof.json` and `docs/UNKNOWN_PROOF.md` with per-run withheld counts, fixed-known-recall flag rate, known false-flag rate, AUROC + bootstrap 95% CI, mean/spread summary, `"low-n, indicative"` tags for `n < 30`, and explicit pretrained-backbone disclosure.
- **GSD Mission Tasks:**
  - `S5A-T1`: `[DONE]` Audited local raw datasets (`ESC-50`, `LILA BC CCT`) and live open APIs (`iNaturalist` CC photo+audio, `GBIF`, `Xeno-canto` v3 skipped due to missing `XENO_CANTO_API_KEY`); recorded terms/licences in `docs/DATA_SOURCES.md`.
  - `S5A-T2`: `[DONE]` Built committed `data/demo_pack/` & `../biodiversity_data/` (`39` media files + `3` metadata files, `11.68 MB`, alias-clean `known_species.yaml`).
  - `S5A-T3`: `[DONE]` Built gitignored `data/eval_pack/` (`1,124` rows, `0` hash overlap with `demo_pack`, `0` split/group straddling; `556` CCT frames, `542` ESC-50 audio, `26` iNaturalist Nilgiris CC samples tagged `is_nilgiris_extension=True` & non-camera-trap).
  - `S5A-T4`: `[DONE]` Ran `python -m scripts.prove_unknown --config configs/default.yaml` across `4` audio + `4` camera-trap vision held-out sets: Audio AUROC `0.965 ± 0.021` (`90.2%` flagged `@90%` known recall vs `0.0%` forced-guess baseline); Vision AUROC `0.838 ± 0.027` (`42.3%` flagged `@90%` known recall, `61.5%` rejected `!=known` vs `0.0%` forced-guess baseline).
  - `S5A-T5`: `[DONE]` Passed Stage 5A + full regression `pytest` (`32` tests), Ruff lint, and Trivy secret scan (`0` secrets); committed on `v2`.
- **Outcomes & Deviations:**
  - Ralph loop caught two genuine leaks on iteration 1: cross-class shared Freesound `src_file` (`134049`, `234879` hen/rooster) resolved to single groups, and `taxonomy_aliases.yaml` key `synonyms:` vs `aliases:` in `load_alias_table()`. Both fixed cleanly with regression tests.
  - Nilgiris extension (`8` iNat CC audio, `18` iNat CC field photos `is_camera_trap=False`) evaluated separately and flagged `"low-n, indicative"` (`n < 30`).

---

## Stage: Adaption Integration Scaffold (`DONE`)

### Plan & Outcome
- **Goal:** Build a production-clean, zero-credit-waste `src/adaption/` integration scaffold with usage logging, offline/missing-key graceful fallback, catalog curation, 12th-hour schema/alias proposal, explanation grounding audit, synthetic edge-case generation (supported text/metadata modalities only, never in `test_*` splits), and demo documentation (`docs/ADAPTION.md`, `docs/ADAPTION_DEMO.md`).
- **GSD Mission Tasks (All Done):**
  - `SA-T1`..`SA-T8`: Documented verified Adaption limits (`docs/ADAPTION.md`, `docs/ADAPTION_DEMO.md`); added `adaption` paths & budget caps (`max_credit_budget: 25.0`, `max_free_credit_fraction: 0.10`) to `configs/default.yaml` & `src/config_loader.py`; implemented `src/adaption/{client,curate,adapt_schema,audit_explanations,synthetic,run}.py` and `tests/test_adaption.py`.
- **Verification (`VERIFIED`):**
  - `python -m src.adaption.run --step all --dry-run`: `credits_spent=0.0`; `curate` built `100` catalog cards -> `81` deduplicated (`19` removed); `adapt_schema` wrote `configs/taxonomy_aliases_proposed.yaml` (`review_required=True`); `audit_explanations` scored `9/9` (`pass_rate=1.0`); `synthetic` emitted `30` text/image-metadata edge cases (`is_synthetic=True`, zero test-split leakage).
  - `pytest` (Ralph Loop, 1 iter): `9 passed in 34.41s` across `test_stage1.py`, `test_stage2_data.py`, `test_adaption.py`.
- **Deviations & Tooling Checks:**
  - Live Adaption API calls were not triggered (`ADAPTION_API_KEY` not set in `.env`, `integrations.adaption.enabled=false`); dry-run and missing-key `skipped` paths exercised end-to-end with `0` credits spent.
  - `Trivy 0.76.2`: `0` secrets found. `Ruff`: 25 minor style/import-sort nits in `src/adaption/` & `tests/test_adaption.py` (no bugs). `CodeRabbit` & `SonarQube (SonarLint)`: IDE-only without CLIs.
- **Next:** Stage 3 — Bulk embedding (`scripts/embed_media.py` local + Colab/Kaggle, content-hashed `cache/*.npz`), biological gates, and open-set AUROC benchmarking (`docs/EXPERIMENTS.md`).

---

## Stage 6 — Real API + Dashboard Media + Clean Repo + HF Spaces Deploy (`DONE`)

### Plan
- **Goal:** Ship a production-clean, contract-validated backend + curated dashboard media bundle, a single one-command pipeline rebuild CLI, a clean secret-free orphan git export (`<= 50 MB/file`), and a Hugging Face Spaces `cpu-basic` (`2 vCPU / 16 GB RAM / port 7860`) Dockerfile + remote smoke test.
- **GSD Mission Tasks:**
  - `S6-T1`: `[DONE]` Built curated `media/` bundle (`scripts/build_media_bundle.py`): `64` observations across all 4 states & cluster reps (`174` files, `9.216 MB <= 40 MB`: `<=512px` JPG thumbnails & crops, `<=5s` OGG audio, PNG+JSON spectrograms, and `media/ATTRIBUTION.csv`).
  - `S6-T2`: `[DONE]` Replaced legacy `app/server.py` with real v2 FastAPI server (`API_CONTRACT.md` v2 + `/api/health`, `/api/run/status`, `/api/unknown-proof`, `POST /api/analyze`, `/api/media/...` returning clean `{"media_included": false, "status": "media not included"}` JSON without error, mock behind `BEYOND_CANOPY_MOCK=1`, CORS enabled).
  - `S6-T3`: `[DONE]` Built `python -m src.pipeline.run_all --config configs/default.yaml --root <folder>` chaining Stage 2 -> 3 -> 4 -> 5 -> curated media bundle.
  - `S6-T4`: `[DONE]` Added `Dockerfile` (`cpu-basic`, port `7860`, precomputed default + optional `INSTALL_ML_MODELS=1` / `ENABLE_LIVE_ANALYZE=1`), `requirements.serve.txt`, `.dockerignore`, `docs/DEPLOYMENT.md`, `LICENSE`, updated `.env.example` & `README.md`, and `scripts/smoke_deploy.py`.
  - `S6-T5`: `[DONE]` Built `scripts/export_clean_repo.py` generating orphan `main` export at `../beyond_the_canopy_clean/` (`482` files, `74.34 MB` total, `max_file_mb=4.48 MB`, `0` files `> 50 MB`, `0` Trivy secrets). Passed `pytest tests/ -v` (`36 passed`), Ruff (`0` errors), Trivy (`0` secrets on both repos), and live HTTP `smoke_deploy.py` on port `7860` (`SMOKE_EC=0`).
- **Outcomes & Deviations:**
  - Local `docker build` skipped (`DOCKER_MISSING` — Docker Engine/CLI not installed on this Windows host); verified runtime app startup directly via `uvicorn app.server:app --port 7860` in `../beyond_the_canopy_clean/` passing `smoke_deploy.py`.
  - Clean remote push awaits user-supplied `<REPO_URL>` (`export_clean_repo.py --remote <REPO_URL> --push` ready; local orphan repo built on branch `main`).

---

## Stage 6B — Harden, Push Clean Repo to GitHub & Deploy to HF Spaces (`BLOCKED -> SUPERSEDED BY STAGE 6C`)

### Plan
- **Goal:** Harden `Dockerfile` / `requirements.serve.txt` (verify fresh-venv minimal install + smoke test), add Hugging Face Space YAML frontmatter to `README.md` in `beyond_the_canopy_clean/`, rewrite `docs/FRONTEND_HANDOFF.md` for the real API, confirm `<= 10 MB/file` & `0` Trivy secrets, push `beyond_the_canopy_clean` to public GitHub (`beyond-the-canopy`), deploy to public HF Space (`cpu-basic`), and verify all live endpoints via `scripts/smoke_deploy.py`.
- **GSD Mission Tasks:**
  - `S6B-T1`: `[DONE]` Verified `gh` (`gititachihub`); `HF_TOKEN` missing from spawned subshells (`LocalTokenNotFoundError`). Confirmed `0` files `> 10 MB` (`max_file_mb=4.48 MB`) and Trivy `0` secrets on `beyond_the_canopy_clean/`.
  - `S6B-T2`: `[DONE]` Hardened `Dockerfile` (writable `/tmp/*` caches, non-root `user`, `0.0.0.0:7860`), added HF Docker YAML frontmatter to exported `README.md`, rewrote `docs/FRONTEND_HANDOFF.md` for real v2 API, passed minimal `requirements.serve.txt` fresh-venv install + `smoke_deploy.py` (`FRESH_SERVE_SMOKE_EC=0`); `DOCKER_MISSING` locally.
  - `S6B-T3`: `[DONE]` Created public GitHub repo `https://github.com/gititachihub/beyond-the-canopy`, set `origin`, pushed `main` (`GH_PUSH_EC=0`).
  - `S6B-T4`: `[BLOCKED - PLATFORM PAYWALL]` Authenticated as `renzzz123`; `HfApi.create_repo(space_sdk='docker', space_hardware='cpu-basic')` returned `402 Payment Required` (`Static Spaces are free for everyone, but hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription`). Stopped per zero-billing policy.
  - `S6B-T5`: `[SKIPPED - BLOCKED BY S6B-T4]` Recorded live `402` finding & GitHub URL in `docs/DEPLOYMENT.md` and pushed update to GitHub `origin/main`. Local `smoke_deploy.py` passed (`FRESH_SERVE_SMOKE_EC=0`).

---

## Stage 6C — Render Free-Tier Deploy Prep (`DONE`)

### Plan
- **Goal:** Prepare `beyond_the_canopy_clean` & `v2` for Render free-tier Docker deployment (`PORT` default `7860`, `/api/health` returning `git_commit` + `data_run_id`, peak RSS <= 400 MB, `render.yaml`, Trivy clean, pushed to `origin/main`, and live-smoke-tested against `https://beyond-the-canopy.onrender.com/`).
- **GSD Mission Tasks:**
  - `S6C-T1`: `[DONE]` Added `git_commit` & `data_run_id` to `HealthResponse` (`src/schemas.py`), cached `_PREDICTIONS_CACHE` in memory (`app/server.py`), and set `PORT` default `7860` in `app/server.py` & `Dockerfile`.
  - `S6C-T2`: `[DONE]` Added `render.yaml` (`runtime: docker`, `plan: free`, `healthCheckPath: /api/health`), included in `scripts/export_clean_repo.py`, and updated `docs/DEPLOYMENT.md` with Render steps + free-tier idle-sleep caveat.
  - `S6C-T3`: `[DONE]` Measured real Python server RSS on `beyond_the_canopy_clean/` after full smoke + 543-row query: `206.49 MB` RSS (`210.55 MB` peak working set, well under 400 MB).
  - `S6C-T4`: `[DONE]` Committed on `v2`, pushed `beyond_the_canopy_clean` `main` to GitHub (`0` Trivy secrets), verified live `https://beyond-the-canopy.onrender.com` (`git_commit="289005c0a1b8"`, all endpoints & media smoke checks green), recorded in `docs/DEPLOYMENT.md`, and pushed.

---

## Stage 6D — Adaption Connection Test + Live Curate + `/api/adaption` (`DONE`)

### Plan
- **Goal:** Verify `.env` API keys safely without printing secrets, run a tiny (<5% credit) real Adaption `datasets.adapt` curation on species/habitat cards if `ADAPTION_API_KEY` is valid, log results in `outputs/adaption_usage_log.jsonl` & `docs/ADAPTION.md`, and expose `/api/adaption` in `app/server.py`.
- **GSD Mission Tasks:**
  - `S6D-T1`: `[DONE]` Wrote & ran `scripts/check_keys.py` (`ADAPTION_API_KEY`: `OK`, `XENO_CANTO_API_KEY`: `OK`, `ELEVENLABS_API_KEY`: `INVALID` `http_status=401`; zero secret printing).
  - `S6D-T2`: `[DONE]` Submitted 15-card live Adaption `datasets.adapt` run (`dataset_id=3c2ad452-09b2-458c-9f8c-2448fc8d5771`, `run_id=dataset-6c82b6a4-b3f8-4146-9478-4ee883aecc02-1797711805323`, currently `running` `0/15` on Adaption worker); recorded in `outputs/adaption_usage_log.jsonl`, `outputs/adaption_quality.json`, and `docs/ADAPTION.md`.
  - `S6D-T3`: `[DONE]` Added `GET /api/adaption` to `app/server.py`, verified `tests/test_adaption.py` + `tests/test_stage6_api_deploy.py` (`7 passed`), Ruff (`0` errors), Trivy (`0` secrets), and synced `beyond_the_canopy_clean` to `origin/main`.

---

## Twist Stage R2 — Incremental Learning + Reassessment + Report (`DONE`)

### Plan
- **Goal:** Using ONLY cached `.npz` embeddings (no backbone retraining), snapshot BEFORE state, incrementally promote high-recurrence/reliability unknown patterns without catastrophic forgetting, reassess earlier `potential_unknown`/`ambiguous` predictions + unseen twist batch with append-only history, benchmark BEFORE/AFTER with bootstrap CIs & forgetting assertions, run Adaption on the twist batch schema/audit, build `outputs/investigation_report.{html,md}`, expose `/api/report` & `/api/before-after`, re-export & push `beyond_the_canopy_clean` to GitHub, and verify live Render endpoints.
- **GSD Mission Tasks:**
  - `R2-T1`: `[DONE]` Added `twist` config section (`configs/default.yaml`, `src/config_loader.py`) & `src/incremental/registry.py` (`5` cluster entries: `UNKNOWN-AUD-02` & `UNKNOWN-AUD-01` promoted; `UNKNOWN-AUD-03`, `UNKNOWN-IMG-01`, `UNKNOWN-IMG-02` kept candidates).
  - `R2-T2`: `[DONE]` Implemented `src/incremental/engine.py` (snapshot + sha256 hashes, frozen-old-weight nearest-prototype promotion, reassessment + append-only `reassessment_history.jsonl`, BEFORE/AFTER benchmark -> `outputs/before_after.json` & `docs/EXPERIMENTS.md`): `0.0` forgetting drop on old `test_known` (`0.5581 -> 0.5581`), new-pattern recall `0.8958` / precision `0.8113`, runtime `51.261s` (`25.8x` faster than `1320s` full retrain).
  - `R2-T3`: `[DONE]` Implemented `src/adaption/twist_batch.py` (`responses.create.twist_batch_schema` + `datasets.upload_and_eval.twist_manifest` on `669` twist rows, `0.02` credits, logged to `adaption_usage_log.jsonl`).
  - `R2-T4`: `[DONE]` Built `python -m src.report.build` generating `outputs/investigation_report.html` (inline SVG charts) & `outputs/investigation_report.md`, plus `/api/report`, `/api/before-after`, and `/api/registry` in `app/server.py`.
  - `R2-T5`: `[DONE]` Added `tests/test_stage_r2_incremental_report.py`, passed all `39` `pytest` tests (`0` failures), Trivy (`0` secrets), pushed `beyond_the_canopy_clean` to GitHub `origin/main`, and verified live Render deployment (`smoke_deploy.py`).
- **Acceptance Test:**
  - `python -m src.incremental.engine --config configs/default.yaml`, `python -m src.report.build --config configs/default.yaml`, `pytest` pass (`0` forgetting regression), Trivy clean, and live Render smoke test passes including `/api/report` & `/api/before-after`.

---

## Twist Stage S — Credibility Fixes (`DONE`)

### Plan
- **Goal:** Reconcile `test_known` accuracy definitions (`0.5581` strict vs `0.7674` candidate vs `0.8605` ungated), evaluate promotion strictly on **3 recording-disjoint held-out splits** (zero clip/window leakage) reporting precision/recall/ARI + CIs + mean/spread, tighten cluster-radius matching using only fit cluster `support_p10_cosine` to quantify & minimize new-class intrusion on all old `test_known` samples and cross-confusion on new patterns, replace `"before recall 0.0"` with actual BEFORE `potential_unknown` / forced-known rates, measure actual full-head-retrain time on the same CPU hardware alongside cached incremental runtime (and clearly label any backbone estimate), add full Provenance + Simulated-row visibility (`[SIMULATED]` / `[PROXY]`) + Limitations to the report/docs/README, rebuild, push to GitHub `origin/main`, and verify live on Render.
- **GSD Mission Tasks:**
  - `S-T1`: `[DONE]` Reconciled `test_known` accuracy (`n=43`) across `README.md`, `EXPERIMENTS.md`, `before_after.json`, and `investigation_report`: primary strict end-to-end gated=`0.5581` (`audio=0.4783 n=23 low-n`, `image=0.6500 n=20 low-n`), secondary candidate-inclusive=`0.7674`, secondary ungated=`0.8605`.
  - `S-T2`: `[DONE]` Evaluated `UNKNOWN-AUD-01/02` across 3 strictly recording-disjoint (`esc50_src_file`) held-out splits (`n=41..43` clips/split, zero overlap): BEFORE `81.8% ± 2.6%` flagged `potential_unknown` / `8.8% ± 1.3%` forced old -> AFTER Recall `0.849 ± 0.009`, Prec `1.000`, ARI `0.747 ± 0.026`; new-class intrusion `0/43` old `test_known` & `0/370` batch known (`3/48` promoted mislabelled old).
  - `S-T3`: `[DONE]` Measured same-hardware cached times: incremental prototype fit=`0.006 s`, incremental end-to-end=`40.515 s`, full heads+scorers from scratch=`0.894 s`; raw backbone extraction (`1320.0 s`) explicitly labeled **ESTIMATE**.
  - `S-T4`: `[DONE]` Added Provenance & Simulated audit (`Xeno-canto=0`, `simulated_degradations=0`, `simulated_overlaps=0`, `5` `[SIMULATED PAIR]` rows, `30` synthetic text rows) + `[SIMULATED]` badges to `src/report/build.py`.
  - `S-T5`: `[DONE]` Passed `39/39` `pytest` tests, Ruff `0` errors, Trivy `0` secrets, pushed to `origin/main`, and verified live on Render.

---

## Final Backend Stage U — Real Xeno-canto Twist Batch, Event Detection, Fusion, Review & Open-Set (`DONE`)

### Plan
- **Goal:** Upgrade the backend through production-credible multimodal wildlife discovery with per-item checkpoint deploys (`pytest`, `ruff`, `trivy`, `v2` commit, `beyond_the_canopy_clean` push to `origin/main`, live Render `smoke_deploy.py`):
  - **Item 1 (`U-T1`): Real Xeno-canto Twist Batch + Controlled Simulated Stress Suite (`simulated=true`) `[DONE]`:** Verified Xeno-canto API v3 CC-no-ND licence filter (`42` real recordings across `3` novel Western Ghats taxa `n=30` + `2` reference-species variants `n=12`, zero hash overlap; `28` `simulated=true` stress rows across `+10/0/-5 dB` rain/wind/chainsaw/traffic, clipping, blur/darkening/occlusion, `2` empty frames, `6` 2-call overlap mixes, and `2` conflicting-metadata rows); real novel acoustic signatures `potential_unknown=13/30 (43.3%)`, `rejected_non_known=20/30 (66.7%)`, clustering purity `0.5185` / 3-split recording-disjoint signature accuracy `0.6667 ± 0.0544`; exposed `GET /api/twist-u1` and updated `src/report/build.py` provenance + badges.
  - **Item 2 (`U-T2`): Acoustic Event Detection (`src/audio/events.py`) `[DONE]`:** Evaluated BirdNET 3.0 ONNX native multi-label logits across overlapping 3s windows (`hop_s=1.5s`; `OpenSoundscape` absent/unneeded); merged adjacent active biological windows into timed intervals (`waveform_separation_claimed=false`) across `368` audio obs (`254` events); 2-call overlap benchmark (`n_files=6`, `n_gt=12`, `low-n indicative`): `interval_precision=1.0`, `interval_recall=1.0`, `mean_matched_iou=0.7176`; exposed `events[]` in `AudioDetail` + `GET /api/events`.
  - **Item 3 (`U-T3`): Evidence-Aware Fusion (`src/fusion/`) `[DONE]`:** Removed automatic species-mismatch=`ambiguous` rule; added `classify_pair_association` (`single_modality | independent_same_habitat | supporting_same_event | contradictory_same_subject`) gated ONLY on `explicit_link_id` or `timestamp+site` tolerance (`bird + deer` -> `independent_same_habitat` non-conflict); set `single_modality_conf_scale=1.0` so missing optional modality never penalizes confidence (`missing_optional_modality_note`); added tests in `tests/test_stage_u3_fusion.py`.
  - **Item 4 (`U-T4`): Immutable Audit Trail & Human Review (`src/review/`) `[DONE]`:** Built append-only `outputs/audit_trail.jsonl` (`543` entries with hashes, model versions, preprocessing, scores/thresholds, gates, open-set scores, modalities, explanation, cluster/registry/priority) and separate `outputs/reviews_store.jsonl` supporting `confirm | reject | correct_species | mark_uncertain | annotate_event_interval | review_cluster` without mutating AI outputs; added `POST /api/observations/{id}/review`, `GET /api/observations/{id}/history`, `GET /api/review/queue`, `GET /api/reviews/export`, and documented Render ephemeral disk caveat in `docs/DEPLOYMENT.md`. Tagged `frontend-ready` on clean export (`ef5dde2`).
  - **Item 5 (`U-T5`): Final API Contract, OpenAPI & Handoff `[DONE]`:** Updated `docs/API_CONTRACT.md` (all v2.1 endpoints, typed extensions, real examples, `CHANGELOG`), generated `docs/openapi.json` (`30` paths via `scripts/export_openapi.py`), rewrote `docs/FRONTEND_HANDOFF.md` (10-screen map, cold-start ~30–60 s wake, state hex colours, `SIMULATED`/`PROXY` & potential-discovery wording rules, `"media not included"` handling), configured CORS (`localhost:5173`, `localhost:3000`, `https://*.vercel.app`), passed `tests/test_stage_u5_contract.py`.
  - **Item 6 (`U-T6`): Real Wildlife Open-Set Benchmark on Xeno-canto `[DONE]`:** Evaluated `84` real CC-no-ND Xeno-canto India recordings across `6` species (`14` each, including *Megalaimidae* & *Pycnonotidae* congeneric sister pairs) across `4` held-out splits (`outputs/xc_openset_eval.json`, `GET /api/xc-openset`, `docs/EXPERIMENTS.md`): AUROC `0.6777 ± 0.1007` (`0.6038..0.8504`), AUPR `0.7867 ± 0.0687`, FPR@95 `0.9062`, Unknown Det `@90%` known recall `29.5% ± 25.4%`, Known FRR `9.4% ± 7.0%`, with bootstrap 95% CIs and explicit pretrained-encoder disclosure.

---

## Bonus Mission: The Ghost Population (`DONE`)

### Plan
- **Goal:** Estimate bias-corrected species occupancy $\psi(\text{site}, \text{species}, \text{wave})$ from noisy ecological detector logs in `data/ghost_raw/`, validate out-of-sample on `CAL` (`60` sites with `reference_occupancy.csv`) strictly before evaluating frozen parameters on `BLIND` (`60` sites, zero `BLIND` leakage), classify early (`W0+W1`) vs late (`W2+W3`) trends (`GENUINE_LOSS`, `GHOST_DECLINE`, `FALSE_INCREASE`, `STABLE`, `GENUINE_GAIN`, `insufficient_data`), and select an optimal `<=30`-cost field-verification portfolio via `scipy.optimize.milp` (`>=2` sites/region). Core pipeline runs 100% offline.
- **GSD Mission Tasks:**
  - `G-T1` (`[DONE]`): Added `ghost:` config + `GhostConfig`; implemented deterministic cleaning (`src/ghost/clean.py`: `1153` dupes dropped, `263` `%` strings, `200` out-of-range scores & `138` negative `event_count` -> missing, `4799` blanks -> missing never 0, `44` habitat cells imputed without BLIND leakage, `519` unrun surveys excluded & `130` suspect detections flagged, `0` lost joins) & strict `CAL`/`BLIND` leakage-guarded split + SHA-256 `outputs/ghost/frozen_params.json`.
  - `G-T2` (`[DONE]`): Implemented regularized logistic detection models $p_{11}$ & $p_{10}$ (`src/ghost/detection.py`) with CAL site-fold CV (`p11` bin MAE `0.0087`, `p10` `0.0069`) and empirically excluded `model_score` covariate due to threshold determinism (`y = 1[score >= 0.55]`) inside Bayes likelihood ratio.
  - `G-T3` (`[DONE]`): Implemented habitat occupancy prior $\psi_0$ & Bayesian replicate updating (`src/ghost/occupancy.py`) with `B=150` CAL site-cluster bootstrap (`Brier 0.09029` vs naive `0.29202`, `AUROC 0.94607` vs `0.88828`, `ECE 0.01493` vs `0.34456`, dispersion `1.0815`).
  - `G-T4` (`[DONE]`): Implemented 5-class trend classifier & driver attribution (`src/ghost/trends.py`): `CAL n=600` directional accuracy `0.7667` vs naive `0.5383` (`80.2%` of `GHOST_DECLINE` truly stable, `83.9%` of `FALSE_INCREASE` truly non-gain).
  - `G-T5` (`[DONE]`): Implemented `scipy.optimize.milp` verification planner (`src/ghost/optimizer.py`): CAL weighted loss capture `0.3489` (`precision 0.600`) vs random `0.1674`; BLIND selected `20` sites at `cost=30` (`CENTRAL=6`, `NORTH=9`, `SOUTH=5`).
  - `G-T6` (`[DONE]`): Added CLI (`python -m src.ghost.run`), 7 `/api/ghost/*` FastAPI endpoints, Pydantic schemas, `Dockerfile` copy for `outputs/ghost/*.json`, `docs/openapi.json` (`38` paths), `API_CONTRACT.md`, `FRONTEND_HANDOFF.md`, `docs/GHOST_POPULATION.md`, `docs/EXPERIMENTS.md`, `tests/test_stage_ghost.py` (including `socket.socket` blackout test), Trivy, and live Render smoke test.
- **Acceptance Test:**
  - `python -m src.ghost.run --config configs/default.yaml` generates `outputs/ghost/*.json` completely offline (`socket.socket` blocked test), passes all `pytest` leakage/MILP/classification tests, Trivy `0` secrets, and live Render `/api/ghost/*` + `smoke_deploy.py` pass.

---

## Hardening Stage (`DONE`)

### Plan & Outcomes
- **Goal:** Eliminate shared cache mutation in `app/server.py` and add thread-safe locking in `src/review/store.py`, label all accuracy reconciliation definitions in `/api/metrics` without breaking existing API shapes, diagnose known-species audio gate loss (tune strictly on `calib` only if helpful without overfitting), sync finished Adaption evaluation scores, document/provide mock parity note, strip local workspace paths from `requirements.txt`, clean `docs/PROGRESS.md`, update `docs/DEPLOYMENT.md` with `scripts/warm_api.py` and local fallback, and run frozen-split conformal/calibration/ablation benchmarks if fast.
- **GSD Mission Tasks (All Done):**
  - `H-T1`: `[DONE]` Cleaned duplicate `Stage 3..Stage 5A` block from `docs/PROGRESS.md` and marked `Stage 6B` superseded by `Stage 6C`.
  - `H-T2`: `[DONE]` Synced finished Adaption evaluation for `3c2ad452-09b2-458c-9f8c-2448fc8d7881` (`tn_nilgiris_duck_profiles`): `status=succeeded`, `score_before=4.0 (D)` -> `score_after=7.7 (B)` (`+92.5%`).
  - `H-T3`: `[DONE]` Diagnosed `test_known` audio strict misses (`11/23=0.4783` vs `23/23=1.000` ungated): `6` bio_gate `<0.34` (`4` insects + `2` cow, unfixable on `calib` without overfitting `calib` noise `max=0.335`), `3` `quality_floor=0.15` (`cat` + `2 bird`), `3` novelty tail (`>1.058`). Tuned `fusion.audio_min_quality_floor=0.04` on `calib` ONLY (`calib` strict `14/19 -> 17/19`, `0` noise leaks), lifting `test_known` audio strict `0.4783 -> 0.6087` (`n=23`) and combined strict `0.5581 -> 0.6279` (`n=43`).
  - `H-T4`: `[DONE]` Protected `app/server.py` `_PREDICTIONS_CACHE` with `_PREDICTIONS_LOCK` and immutable deep copies (`review_status` derived per request & cleared when absent); protected `src/review/store.py` JSONL writes/reads with `_STORE_LOCK`.
  - `H-T5`: `[DONE]` Extended `MetricsResponse` & `/api/metrics` with `strict_end_to_end`, `candidate_including_ambiguous`, `ungated_closed_set`, and `accuracy_reconciliation` alongside all legacy fields; synced `docs/API_CONTRACT.md` (`543` rows, `clap` primary, real `PAIR_conflict_dog_cat`), `docs/FRONTEND_HANDOFF.md`, `app/mock_server.py` legacy notice, and `docs/openapi.json` (`38` paths).
  - `H-T6`: `[DONE]` Stripped local paths from `requirements.txt` (`0` left), added `scripts/warm_api.py` + `docs/DEPLOYMENT.md` demo-day fallback, and ran `scripts/eval_hardening_ablation.py` (conformal diagnostic `0%` unknown empty-set recall -> not wired; temp-scaling audio ECE `0.0471 -> 0.0195` kept; frozen-split ablation logged).
  - `H-T7`: `[DONE]` Added `tests/test_hardening.py` (concurrent thread-safety + cache isolation + `calib` rule); passed `pytest tests/` (`67 passed`), Ruff (`0` bugs), Trivy (`0` secrets), pushed clean repo, and verified live Render smoke check.


## PR #1 Security & Dashboard Porting (`DONE`)

### Plan & Outcomes
- **Goal:** Safely port the useful security hardening and static dashboard fixes from closed PR #1 (`voxmastery`) onto `v2` without making Adaption mandatory, altering `/api/health` semantics, or touching `src/trust/` conformal modules.
- **GSD Mission Tasks (All Done):**
  - `P1-T1`: `[DONE]` Closed PR #1 on `gititachihub/beyond-the-canopy` with explanatory comment referencing offline-core rule and credit note.
  - `P1-T2`: `[DONE]` Hardened `app/server.py` `/api/media/*` & `/media/*`: extension allowlist (`.jpg`, `.jpeg`, `.png`, `.ogg`, `.wav`, `.json` for spectrograms, `.mp3` narration), restricted to curated `media/`, `outputs/{crops,spectrograms,narration}`, and `data/` only, returning `404` on traversal (`..`, encoded `%2e%2e`/`%5c`/`%00`), absolute paths, dotfiles (`.env`), disallowed suffixes, and symlink escapes.
  - `P1-T3`: `[DONE]` Hardened `POST /api/speak`: ignores `req.text`, uses capped server explanation (`<= 500` chars), enforces per-IP sliding-window rate limit (`429`), and returns clear offline `disabled` status (`mode="browser"`) when ElevenLabs key/flag is absent.
  - `P1-T4`: `[DONE]` Updated `app/static/app.js` for paged v2 `/api/predictions?limit=1000`, lowercase states, `/api/media/*` URLs, and `/api/metrics` reconciliation fields (`strict_end_to_end`, `candidate_including_ambiguous`, `ungated_closed_set`).
  - `P1-T5`: `[DONE]` Added `tests/test_pr1_ports.py`, re-exported `docs/openapi.json` (`38` paths), passed `pytest`, Ruff, Trivy (`0` secrets), pushed clean export to `origin/main`, and verified live Render smoke test.


## Prompt Z+ — Root Page Fix, Status Strip, Waking Retry & Headless Verification (`DONE`)

### Plan & Outcomes
- **Goal:** Upgrade the live root page (`/`, `app/static/{index.html,styles.css,app.js}`) so it reliably handles all paged v2 endpoints (`/api/predictions`, `/api/metrics`, `/api/umap`, `/api/whatif`, `/api/speak`, `/api/health`), renders a visible status & navigation strip (health status, git commit, record count, 60s waking retry banner, explicit failing URL+HTTP status errors, and quick links to `/docs`, `/api/health`, `/api/report`, `/api/registry`, plus configurable `server.dashboard_url`), verify both local and live Render root pages via headless Chromium/Playwright saving `docs/screens/root.png`, and keep `/media/*` + `/api/speak` hardening (`Based on PR #1 by voxmastery`).
- **GSD Mission Tasks (All Done):**
  - `PZ-T1`: `[DONE]` Added `server.dashboard_url` to `configs/default.yaml`, `ServerConfig`, and optional `HealthResponse.dashboard_url` (no health semantics change).
  - `PZ-T2`: `[DONE]` Added status strip & navigation bar to `app/static/index.html` + `app/static/styles.css`, and upgraded `app/static/app.js` with `fetchHealthWithWakeRetry(60000)`, failing URL + status error card, null-safe renderers, and live `/api/health` badge.
  - `PZ-T3`: `[DONE]` Aligned `_MEDIA_EXTENSIONS` strictly to `.jpg`, `.jpeg`, `.png`, `.ogg`, `.wav`, `.json` (`spectrogram_json`).
  - `PZ-T4`: `[DONE]` Verified local `/` via headless Chrome/Playwright (`status_pill="API OK"`, `species_rows_rendered=80`, `api_calls_ok=11`, `0` errors) and saved `docs/screens/root.png`; extended `tests/test_pr1_ports.py`.
  - `PZ-T5`: `[DONE]` Passed `pytest`, Ruff, Trivy (`0` secrets), re-exported `openapi.json`, committed on `v2` (`Based on PR #1 by voxmastery`), exported clean repo (`docs/screens/root.png` included), pushed `origin/main`, and verified live Render `/` + `smoke_deploy.py`.
- **Acceptance Test:**
  - Headless browser renders real observation rows and status strip (`status`, `commit`, `record_count`, links) on both local `app.server:app` and live `https://beyond-the-canopy.onrender.com/`; `docs/screens/root.png` saved; `pytest`, Trivy, and `smoke_deploy.py` pass cleanly.


## Audio Playback & Full-Root-UI Fix ("Echoes" + All Tabs) (`DONE`)

### Plan & Outcomes
- **Goal:** Reproduce and fix broken audio playback on `/` ("Echoes" tab & Drawer) plus audit every tab/feature (`Clearing`, `Known trails`, `Echoes`, `Camera traps`, `Unnamed groves`, `Habitat`, `Priority`, `Drawer`, `What-if`, `Speak`) locally and on live Render.
- **GSD Mission Tasks (All Done):**
  - `AUD-T1`: `[DONE]` Reproduced locally and live on Render (`task-2872`): Echoes had `0` `<audio>` elements; Drawer & Camera traps passed `rec.*.file` stems (`1-15689-A-4.wav`) instead of bundled `obs_id`s (`AUD_1-15689-A-4`), getting `200 application/json {"media_included": false}` (`error: 4` audio, `24/24` broken camera imgs on Render); Render slim container also returned `application/octet-stream` for `.ogg`.
  - `AUD-T2`: `[DONE]` Implemented true HTTP `206 Partial Content` byte-range serving (`Accept-Ranges: bytes`, explicit `audio/ogg` / `audio/mpeg` / `audio/wav` / `image/jpeg` / `image/png` / `application/json`, `Cache-Control: public, max-age=86400`, `Access-Control-Expose-Headers`) in `app/server.py`.
  - `AUD-T3`: `[DONE]` Updated `scripts/build_media_bundle.py` & `media/ATTRIBUTION.csv` to generate Safari/iOS-compatible `.mp3` alongside `.ogg` (`217` files, `10.889 MB <= 38.0 MB`), and updated `scripts/export_clean_repo.py`.
  - `AUD-T4`: `[DONE]` Updated `app/static/app.js` & `styles.css`: Echoes & Drawer render `<audio controls preload="auto">` with dual `<source>` (`.ogg` + `.mp3`) using bundled `obs_id`s, hide players with `"audio not included in this deployment"` / `"image not included in this deployment"` when unbundled, display failing URL on load errors, and render all 7 tabs (`Clusters`, `Camera`, `Ecology`, `Priority`, `Drawer`, `What-if`, `Speak`) cleanly.
  - `AUD-T5`: `[DONE]` Verified `20/20` `<audio>` `canplay` (`readyState=4`), `22/22` camera images loaded, `206` Range OGG+MP3, saved `docs/screens/echoes.png`, passed `pytest`, Ruff, Trivy (`0` secrets), pushed clean repo to `origin/main`, and verified live on Render.


## Frontend v1 (`frontend/`) (`DONE`)

### Plan & Outcomes
- **Goal:** Build a production-grade Vite + React + TypeScript + Tailwind + React Router + TanStack Query + Recharts + Framer Motion application inside `blr_data_set/frontend/` against `docs/openapi.json` and `https://beyond-the-canopy.onrender.com` without modifying backend source or API contracts.
- **GSD Mission Tasks (All Done):**
  - `FE-T1`: `[DONE]` Verified Node `v24.15.0` / npm `11.12.1` / headless Chrome + Playwright toolchain and audited `docs/openapi.json` (`38` paths, identifying 17 untyped/unspecified response schemas as Contract Gaps).
  - `FE-T2`: `[DONE]` Scaffolded `frontend/`, generated `src/api/schema.d.ts` via `openapi-typescript`, implemented typed client (`src/api/client.ts` with 60 s Render waking loop & console error logging), TanStack Query hooks (`src/api/hooks.ts`), and bridged untyped JSON routes in `src/api/types.ts`.
  - `FE-T3`: `[DONE]` Implemented Obsidian (`#0A0A0A` / `#FFD400`) design shell (`Layout`, `Badges`, `QueryBoundary`, dual OGG/MP3 `AudioPlayer`, `ObservationDrawer`) + Group 1 screens (`OverviewPage`, `RecognitionPage`, `AcousticLabPage`, `CameraTrapsPage`).
  - `FE-T4`: `[DONE]` Implemented Group 2 screens (`DiscoveryPage` with separate UMAP audio/image spaces, `RegistryPage`, `AdaptationPage`, `WildlifeOpenSetPage`, `EcologyPage`, `InvestigationPage`, `ReviewQueuePage`, `AdaptionUsagePage`, `ReportPage`).
  - `FE-T5`: `[DONE]` Implemented Group 3 Ghost Population screens (`GhostOverviewPage`, `GhostCalValidationPage` anchored before BLIND, `GhostAuditPage`, `GhostTrendsPage`, `GhostSitesPage`, `GhostOptimizerPage`).
  - `FE-T6`: `[DONE]` Passed `npm test` (`61/61` Vitest tests covering client wake/error logic + loading/empty/error states across all 19 screens), `npm run lint` (`0` errors/`0` warnings), `tsc --noEmit`, and `npm run build`; ran headless Chrome against live `https://beyond-the-canopy.onrender.com` (`20` screenshots in `docs/screens/fe_*.png`), fixing the `/adaptation` `.toFixed()` crash, `/wildlife` column scalars, `/cameras` bbox alignment, and Overview/Ghost text formatting (`page_errors=0, http_errors=0`).
  - `FE-T7`: `[DONE]` Documented architecture & contract gaps in `docs/FRONTEND_README.md`, added `frontend/` cleanly to `scripts/export_clean_repo.py` (`node_modules`/`dist`/`.env` excluded), verified Trivy `0` secrets, pushed clean repo to `origin/main`, and tagged `frontend-v1`.
- **Acceptance Test:**
  - `npm test` (`61 passed`), `npm run lint`, `npx tsc --noEmit`, and `npm run build` all exit 0; all 19 screens + drawer verified against live Render API (`page_errors=0, http_errors=0`); clean repo pushed & tagged `frontend-v1` with `0` Trivy secrets.


## FINAL PREP (Submission Readiness) (`DONE`)

### Plan & Outcomes
- **Goal:** Prepare deployment config, docs, verification suite, clean repo export, and `submission-v1` tag ahead of Tonight's 11:59 PM deadline without changing backend API shapes.
- **GSD Mission Tasks (All Done):**
  - `FP-T1`: `[DONE]` Audited live CORS (`OPTIONS https://beyond-the-canopy.onrender.com/api/health` w/ `Origin: https://beyond-the-canopy.vercel.app` -> `200`, `access-control-allow-origin` echoed) & live audio `206` Byte-Range + `audio/ogg` & `audio/mpeg`.
  - `FP-T2`: `[DONE]` Added `frontend/vercel.json` SPA rewrite, wired `DASHBOARD_URL` env override in `app/server.py` + `"Open the dashboard"` link on `app/static/index.html`, and swept `README.md` / docs / UI for exact metric definitions (`strict_end_to_end`, `candidate_including_ambiguous`, `ungated_closed_set`), zero `0.911` claims, zero `"new species"` wording, and CAL validation before BLIND.
  - `FP-T3`: `[DONE]` Authored `docs/WRITEUP.md`, `docs/DEMO_SCRIPT.md`, and `docs/SUBMISSION_CHECKLIST.md` strictly from verified output files.
  - `FP-T4`: `[DONE]` Passed full `pytest`, `vitest`, `eslint`, `vite build`, Trivy (`0` secrets), exported clean repo, pushed `origin/main`, tagged `submission-v1`, waited for Render redeploy, and verified live `smoke_deploy.py` + `/api/health` commit.
- **Acceptance Test:** All test suites + Trivy pass, Vercel rewrite verified, Render live commit matches `origin/main`, zero non-200 endpoints on `smoke_deploy`.


## FINISH EVERYTHING (Release & Submission Execution) (`DONE`)

### Plan & Outcomes
- **Goal:** Complete Phase 0 reporting, Vercel frontend deployment + 19-route Playwright verification, Render `DASHBOARD_URL` linking, Adaption web evidence, automated 2–3 min demo walkthrough MP4, portal form preparation (never submitting), full regression, clean export push to `origin/main`, and `submission-v2` tag.
- **GSD Mission Tasks:**
  - `FIN-T0`: `[DONE]` Phase 0 — Reported Ghost CAL/optimizer/cleaning/offline-socket metrics (`55.14 s` offline pass) and disclosed `0.5581 -> 0.6279` (`test_known` diagnosis + `calib` threshold fit) in `README.md` & `docs/WRITEUP.md`.
  - `FIN-T1`: `[DONE]` Phase 1 — Deployed `frontend/` to Vercel production (`https://beyond-the-canopy-frontend-roan.vercel.app`, `vercel.json` `outputDirectory: dist` + SPA rewrite) and Playwright-verified all 19 routes + deep link reload (`docs/screens/vercel_*.png`, `page_errors=0, http_errors=0`).
  - `FIN-T2`: `[DONE]` Phase 2 — Linked `https://beyond-the-canopy-frontend-roan.vercel.app` via `configs/default.yaml -> server.dashboard_url` (and updated `README.md`, `DEPLOYMENT.md`, `SUBMISSION_CHECKLIST.md`) so `/api/health` and `"Open the dashboard"` activate automatically on Render redeploy.
  - `FIN-T3`: `[DONE / SCREENSHOTS MANUAL]` Phase 3 — Re-checked Adaption SDK (`datasets.list()` 12 datasets; `3c2ad452-...` `get_evaluation` 404 after retention expiry, preserving verified `2026-12-20` `live_succeeded` `4.0 D -> 7.7 B` metrics in `outputs/adaption_quality.json`), added `"How we used Adaption"` to `README.md` + `WRITEUP.md`, and documented manual UI screenshot steps in `docs/adaption/README.md` (Chrome DevTools MCP `CONNECTION_TIMEOUT`).
  - `FIN-T4`: `[DONE]` Phase 4 — Recorded 2m05s `1280x720` Playwright walkthrough of live Vercel dashboard -> `docs/demo/beyond_the_canopy_walkthrough.mp4` (`4.86 MB`) + `docs/demo/README.md` (labelled automated without narration).
  - `FIN-T5`: `[DONE]` Phase 5 — Checked `https://ootyhacks.hackhere.in` landing (`200 OK`) and authored ready-to-paste `docs/PORTAL_SUBMISSION.md` without clicking Submit (`chrome_devtools` timed out on authenticated browser attach).
  - `FIN-T6`: `[DONE]` Phase 6 — Ran full `pytest tests -q`, `vitest`, `eslint`, `vite build`, `trivy`, `warm_api`, clean export -> `origin/main` -> tagged `submission-v2`, and verified live Render commit + Vercel routes.
- **Acceptance Test:** All test suites + Trivy clean; Vercel & Render both live and mutually linked; clean repo `main` tagged `submission-v2`; manual Submit & optional Adaption web screenshots left cleanly for user.


## FINAL FIX PASS BEFORE SUBMISSION (`DONE`)

### Plan & Outcomes
- **Goal:** Apply all 10 final consistency, provenance, security, and verification fixes cleanly on `v2` without breaking backward-compatible API shapes (`optional` fields only), then export to `beyond_the_canopy_clean`, push `origin/main`, tag `submission-final`, and verify Render + Vercel + audio + Playwright sweep.
- **GSD Mission Tasks (All Done):**
  - `FF-T1`: `[DONE]` Full clean-repo git history scanned via `trivy repo --scanners secret` + regex audit (`0` secrets, `0` tracked `.env`/weights/organizer archives); confirmed `docs/Beyond_the_Canopy_Project_Report.pdf` absent (`False`).
  - `FF-T2`: `[DONE]` Added optional `site_is_proxy` / `site_label_note` to `ObservationPrediction` & `HabitatSiteInfo` (`src/schemas.py`, `app/server.py`), `"PROXY SITE LABEL"` badges across React (`RecognitionPage`, `ObservationDrawer`, `EcologyPage`, `InvestigationPage`), HTML/MD report (`src/report/build.py`), Render `/` (`app/static/app.js`), README & WRITEUP.
  - `FF-T3`: `[DONE]` Updated `/api/health` (`data_run_id`, `last_run_at`, optional `ghost_run_id`, `report_run_id`) to reflect latest artefacts, regenerated `docs/openapi.json` & `schema.d.ts`, and extended `tests/test_stage6_api_deploy.py`.
  - `FF-T4`: `[DONE]` Fixed `docs/ADAPTION.md` UUID typo (`3c2ad452-...8d7881`) to match `outputs/adaption_usage_log.jsonl`, unified `"recorded on 20 Dec in our usage log; the evaluation endpoint no longer returns it"`, and added `docs/adaption/CHECKLIST.md`.
  - `FF-T5`: `[DONE]` Authored `docs/DELIVERY_STATUS.md` and aligned `README.md`, `WRITEUP.md`, `PORTAL_SUBMISSION.md`, and UI strictly to delivered functionality.
  - `FF-T6`: `[DONE]` Updated `docs/GHOST_POPULATION.md`, `GhostOverviewPage.tsx`, and `GhostCalValidationPage.tsx` (100% CAL coverage is conservative/wider than necessary, BLIND unverified without field audits, MILP matched greedy on CAL while beating random, CAL shown first).
  - `FF-T7`: `[DONE]` Added and passed `scripts/check_claims.py` (`0` mismatches/leftover claims).
  - `FF-T8`: `[DONE]` Passed `pytest tests -q`, `vitest`, `eslint`, `vite build`, `trivy`, `check_claims.py`, `warm_api.py`, `smoke_deploy.py`, Vercel 19-route Playwright sweep + deep-link reload, Render + dashboard audio verification, clean export push to `origin/main`, and tag `submission-final`.
- **Acceptance Test:** All test suites + claim verification + Trivy full-history scan exit 0; `/api/health` serves latest commit + run IDs; Vercel & audio verified live.


## EVALUATION-READINESS PASS (`IN PROGRESS`)

- **Rollback Point:** Clean repo tagged `pre-hardening` at `e4325b6d935e` (live Render `/api/health` commit at pass start).

### Plan & GSD Tasks
- **ER-P0 (`DONE`):** Audited `https://ootyhacks.hackhere.in` (portal `/final` gated behind Team ID/Password login; problem briefs + project report criteria captured in `docs/EVALUATION_CRITERIA.md`) and recorded full Phase 0 baseline measurements across Python, Frontend, Secrets, Headers, Lighthouse, Axe, and Render latency in `docs/QUALITY_SCORECARD.md` (`hadolint`/`docker` unavailable locally and documented).
- **ER-P1 (`DONE`):** Added OWASP ASVS security headers middleware (`CSP`, `HSTS`, `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, `CORP`) in `app/server.py` and `frontend/vercel.json`, narrowed CORS allowlist + project preview regex in `configs/default.yaml`, enforced `extra="forbid"` + ID regex + HTML sanitization + 10 MB payload guard + rate limits (`429` + `Retry-After`) + optional `REVIEW_TOKEN` + redacted 500 handler, pinned `requirements.serve.txt` (`0` CVEs via `pip-audit`), hardened non-root multi-stage `Dockerfile` + `.dockerignore`, added `.pre-commit-config.yaml`, `SECURITY.md`, `docs/THREAT_MODEL.md`, and `tests/test_security_phase1.py`.
- **ER-P2 (`DONE`):** Added `.editorconfig` and `pyproject.toml`, removed unreferenced v1 leftovers (`src/run_pipeline.py`, `src/habitat.py`, `src/heads.py`), refactored `app/server.py` (`1477 -> 445` lines via `app/middleware.py` and `app/routers/{analytics,ghost,media}.py`) and `src/report/build.py` (`_build_markdown_report`, `_build_html_report`), fixed `mypy` (`0` errors on `src/` + `app/`) and `ruff` lint/format (`0` findings), tightened `frontend/tsconfig.json` (`noImplicitAny`), enabled `eslint-plugin-security` + `@typescript-eslint/no-explicit-any` (`0` warnings), and added `ErrorBoundary.tsx` + `React.lazy` route splitting.
- **ER-P3 (`DONE`):** Reached **`81.04%`** backend coverage (`6,679 / 8,242` statements, `pytest` exit `0` across all 22 modules including Hypothesis properties for `ghost.clean` & `data.splits`, OpenAPI 27-route contract tests, and synthetic Stage 3->5 pipeline tests that caught and fixed `cluster.py:347`), **`88.29%`** frontend Vitest coverage (`88/88` tests passed), and **`0`** serious/critical `@axe-core/playwright` violations across all `19` routes (`docs/TEST_REPORT.md`).
- **ER-P4 (`DONE`):** Added `GZipMiddleware`, O(1) `ETag` + `304 Not Modified` + `Cache-Control` headers (`app/middleware.py`), `_JSON_CACHE` + shallow `_load_predictions` + cached `_resolve_git_commit()` (`app/server.py`, cutting `/api/health` from `242 ms -> 15 ms` and `/api/metrics` from `153 ms -> 10.9 ms`, RSS **`203.8 MB`**), Vite `manualChunks` shrinking entry JS `896 kB -> 31.06 kB`, lazy `<img>` attributes, `robots.txt`, `favicon.svg`, SEO meta tags (Lighthouse A11y **`100`**, SEO **`100`**), `tests/test_performance_phase4.py`, and `docs/PERFORMANCE.md`.
- **ER-P5 (`DONE`):** Added GitHub Actions CI (`ci.yml`), CodeQL (`codeql.yml`), `dependabot.yml`, `CODEOWNERS`, issue/PR templates, `CONTRIBUTING.md`, `CHANGELOG.md`, `CITATION.cff`, `ATTRIBUTION.md`, 6 ADRs (`docs/adr/0001..0006-*.md`), real badges + 60s quickstart + engineering links in `README.md`, and updated `scripts/export_clean_repo.py` to export `.github/` and root governance files (`check_claims.py` 0 failures).
- **ER-P6 (`DONE`):** Authored [docs/TRACEABILITY.md](TRACEABILITY.md) and [docs/TOOLS_USED.md](TOOLS_USED.md), generated static `frontend/public/evidence.json`, and shipped `/about` (`AboutEvidencePage.tsx` + sidebar link + Vitest/Playwright route coverage across all `20` routes).
- **ER-P7 (`DONE`):** Re-measured full Phase 7 scorecard (`pytest --cov` `81.09%` exit `0`, `ruff`/`mypy`/`bandit -lll`/`semgrep`/`pip-audit -r requirements.serve.txt`/`npm audit --omit=dev` all `0`, Vitest `88.39%` `92/92`, live Vercel `20/20` Playwright/Axe `0` violations, live Lighthouse Desktop `98/100/100/100` & Mobile `85/100/100/100`, Render live `smoke_deploy.py`, all `7` OWASP headers, `GZip`, `ETag 304`, audio HTTP `206` & `canplay`, isolated server RSS `204.7 MB`, Trivy & Gitleaks `0` secrets across `18` commits), updated `docs/QUALITY_SCORECARD.md` + `docs/SUBMISSION_CHECKLIST.md` + `docs/PORTAL_SUBMISSION.md`, exported `beyond_the_canopy_clean`, pushed `origin/main`, and tagged `submission-final-2`.
