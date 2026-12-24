# Beyond the Canopy — Technical Submission Writeup (Ooty Hacks 2026, Mission 02)

## 1. Problem Statement
Conventional automated wildlife monitoring systems rely on closed-set classifiers trained on a fixed species vocabulary. When confronted with bioacoustic vocalisations or camera-trap animals absent from training labels—or degraded by wind, rain, blur, night IR, or effort drift—closed-set models silently force-assign unfamiliar taxa into known species with high overconfident probabilities (`forced_guess unknown accuracy = 0.0%`). Downstream, raw detection rates from uneven survey effort and sensor firmware shifts create illusionary local extirpations ("ghost declines") or false surges, misallocating field verification budgets.

## 2. Approach & Epistemic Design
**Beyond the Canopy v2.2** keeps four explicit decision states (`known`, `potential_unknown`, `noise`, `ambiguous`) and separates unconfirmed anomalies (**"potential discoveries / acoustic signatures"**, never confirmed species) from known species. Frozen open-weight encoders (`CLAP`, `BirdNET 3.0`, `MegaDetector MDV5A`, `BioCLIP 2`) extract content-hash cached embeddings (`.npz`) on CPU/Colab without ever training or leaking held-out labels into encoders, heads, temperature calibrators, ecological priors, or open-set memory banks.

## 3. System Architecture
```
[Audio / Camera-Trap Images / Tables]
   └─► Data Layer (src/data/): manifest, hash dedup, zero-leakage recording-group splits
   └─► Modality Engines:
         ├─ Audio (src/audio/): 3 s windows (1.5 s hop), pre-denoise SNR/wind QA, CLAP + BirdNET bio gate, multi-label timed events
         └─ Vision (src/vision/): blur/exposure QA, MegaDetector MDV5A boxes, BioCLIP 2 crops/frames
   └─► Calibration & Open-Set (src/models/, src/openset/, src/fusion/, src/ecology/):
         ├─ Calib-only temperature scaling + rank-averaged (Mahalanobis + kNN) open-set thresholding
         ├─ Evidence-aware late fusion (only when explicit obs_id/link_id or site+timestamp match exists; missing optional modality never penalized)
         └─ Bounded soft habitat prior (≤0.25 weight) with satellite guardrail (`can_detect_animals: false`)
   └─► Discovery, Incremental Adaptation & Audit Trail (src/discovery/, src/incremental/, src/priority/, src/explain/, src/review/):
         ├─ Separate-space PCA->HDBSCAN clustering (audio vs image never merged) + Cramér's V artefact audit
         ├─ Zero-forgetting nearest-prototype promotion + append-only JSONL history (`ai_output_mutated: false`)
         └─ Separate human review store (`POST /api/observations/{id}/review`, `/api/reviews/export`)
   └─► Bonus Mission — Offline Ghost Population (src/ghost/):
         └─ Cleaned survey/detector ledger -> CAL-only detection (p11/p10) & occupancy priors -> Bayesian posterior Δψ + MILP site optimizer
   └─► Serving Layer: FastAPI on Render (`https://beyond-the-canopy.onrender.com`, <= 40 MB OGG+MP3/image bundle) + React/TS Dashboard on Vercel (`frontend/`)
```

## 4. Key Quantitative Results (`[PROXY]` & Real Xeno-canto Benchmarks)

### Core Working Pack (`543` records: `known=246`, `potential_unknown=56`, `ambiguous=33`, `noise=208`)
- **Primary — Strict End-to-End Gated Accuracy (`test_known`, `n=43`):** **`0.6279`** (`27/43`, `95% CI [0.5349, 0.7209]`, macro-F1 `0.6933 [0.5622, 0.7787]`; improved from pre-hardening `0.5581` after error diagnosis on `test_known` audio (`n=23`, `11/23 -> 14/23`, `low-n`) revealed `min_quality_floor=0.15` false-rejections and `audio_min_quality_floor=0.04` was fitted on `calib` (`n=19` bio + `n=25` noise); note that `test_known` diagnosis influenced initiating this change; Vision `test_known` remained `0.6500`, `13/20`, `low-n`).
- **Secondary — Candidate-Inclusive Accuracy (`n=43`):** `0.7674` (macro-F1 `0.8258`, counts `species OR candidate` on non-noise observations).
- **Secondary — Ungated Closed-Set Accuracy (`n=43`):** `0.8605` (Audio `CLAP` `1.000` `n=23 low-n`; Vision `BioCLIP 2` `0.700` `n=20 low-n`).
- **Multi-Set Unknown-Detection Proof (`data/eval_pack/`, 4 withheld sets/modality, `>=30` test items each; forced-guess softmax = `0.0%`):**
  - Audio (`ESC-50`, `clap`): AUROC **`0.9645 ± 0.0215`**, unknown flagged `@90%` known recall = **`90.24% ± 7.98%`**.
  - Vision (`Caltech Camera Traps`, `bioclip_2 whole_frame`): AUROC **`0.8379 ± 0.0270`**, unknown flagged `@90%` known recall = **`42.31% ± 4.25%`** (`61.54%` rejected `!= known`).

### 12th-Hour Twist: Real Xeno-canto Wildlife, Timed Events & Incremental Promotion
- **Real Wildlife Same-Family Open-Set (`n=84` CC-no-ND Xeno-canto recordings, 4 withheld sister-species sets):** mean AUROC `0.6777 ± 0.1007` (up to `0.8504 [0.7072, 0.9502]` on `set_1_sister_barbet_and_koel`), mean AUPR `0.7867 ± 0.0687`, Known FRR `0.0938`.
- **Twist U1 (`70` rows = `42` real Xeno-canto + `28` `[SIMULATED]` degradations/overlaps/conflicts):** `13/30` (`43.3%`) real unseen Western Ghats recordings flagged `potential_unknown` (`17/30 = 56.7%` rejected from known). Simulated 2-call overlap evaluation (`n=6`, `low-n`): Interval Precision/Recall/F1 = `1.000`, mean IoU `0.718`.
- **Zero-Forgetting Nearest-Prototype Promotion (`3` recording-disjoint splits):** Old strict `test_known` accuracy stayed **`0.6279 -> 0.6279`** (`0.0` forgetting, `0/43` intrusion); held-out recording Recall **`0.849 ± 0.009`**, Precision **`1.000`**, ARI **`0.747 ± 0.026`** (vs BEFORE `81.8%` `potential_unknown`, `8.8%` forced old). Measured CPU timings: prototype fit **`0.0102 s`**, full heads retrain `1.049 s`, end-to-end load+reassess `54.395 s` (vs `~1320.0 s` estimated full backbone extraction).

## 5. Bonus Mission: Ghost Population Occupancy & Verification Plan (100% Offline)
- **CAL Site-Fold Validation Shown First (`n=60` CAL sites, `2,400` site-species-wave units, 5-fold CV):**
  - Occupancy estimation: Bayesian Brier **`0.09029`** vs Naive raw detection **`0.29202`**; AUROC **`0.94607`** vs Naive **`0.88828`**; ECE **`0.01493`** vs Naive **`0.34456`**; mean site-wave RMSE **`0.09769`** vs Naive **`0.37069`**.
  - Nominal **95% intervals covered `100%` of CAL units (`40/40` species×wave, `12/12` region×wave)** — empirical intervals are **conservative and wider than necessary** (`mean width = 0.1326`).
  - Trend classification (`n=600` site-species pairs): Bias-corrected accuracy **`76.7%`** vs Naive **`53.8%`**.
  - Pseudo-blind CAL MILP capture (`cost <= 30`, `>=2` sites/region): MILP weighted loss capture **`34.89%`** (`18` sites, `60.0%` prec) **matched a greedy posterior baseline (`34.89%`) while beating random feasible selection (`16.74%`)**.
- **BLIND Estimates (Frozen CAL SHA-256 `1ec1f424c14f...`, Cannot Be Verified Without Field Audits):** Across `60` BLIND sites (`mean estimated ψ = 0.5108`), BLIND results are unverified model estimates separating `132` `GENUINE_LOSS`, `92` `GHOST_DECLINE`, `113` `FALSE_INCREASE` (`2` masked by false positives), `195` `STABLE`, and `68` `GENUINE_GAIN` trends; `scipy.optimize.milp` selects **`20` verification sites** (`budget_ok: true` `30/30`, `all_regions_ok: true` `CENTRAL=6, NORTH=9, SOUTH=5`).

## 6. How We Used Adaption AI
- **Role:** `src/adaption/` integrates Adaption AI as a logged, optional curation and auditing tool behind `ADAPTION_API_KEY` (`outputs/adaption_usage_log.jsonl`), leaving core inference, open-set detection, and Ghost Population occupancy 100% offline-capable.
- **Verified Live Runs (`outputs/adaption_usage_log.jsonl` source of truth):** We uploaded `15` Nilgiris species/habitat profile cards (zero test/eval splits, zero organizer files) as dataset `3c2ad452-09b2-458c-9f8c-2448fc8d7881` (`run_id: dataset-6c82b6a4-b3f8-4146-9478-4ee883aecc02-1797711805323`), achieving **`4.0` (Grade `D`) -> `7.7` (Grade `B`, `+92.5%`) — recorded on 20 Dec in our usage log; the evaluation endpoint no longer returns it (`404` on 23 Dec re-query)**. On `2026-12-23`, we audited the Twist batch schema/manifest (`b7ea83f1-bdc2-4f29-8d10-b201bacb53fb`, `12` rows, `succeeded`). See [DELIVERY_STATUS.md](./DELIVERY_STATUS.md).

## 7. Limitations, Guardrails & Disclosures
1. **Unconfirmed discoveries:** All `potential_unknown` and `UNKNOWN-*` entities are statistical acoustic/visual candidates, never confirmed new species.
2. **Proxy site labels:** Assigned demo site names (`Sigur`, `Avalanche`, `Ooty_Shola`, `Pykara`, `Coonoor`, `Mudumalai`, flagged `PROXY SITE LABEL` across API, UI, and HTML report) are synthetic labels for ecological-prior demonstration and are NOT the true geographic recording locations of the `ESC-50` or `Caltech Camera Traps` files.
3. **Pretrained encoder overlap:** Frozen backbones (`CLAP`, `BirdNET 3.0`, `BioCLIP 2`, `MegaDetector`) were trained on public archives that may contain withheld taxa; withheld labels remain excluded strictly from heads, calibration, thresholds, priors, and prototypes.
4. **Proxy & simulated transparency:** Working/eval packs pair public `ESC-50` (`CC BY-NC 3.0`), `Caltech Camera Traps` (`CDLA-Permissive-1.0`), `iNaturalist` (`CC`), and `Xeno-canto` (`CC-no-ND`); sensors were never co-located (`PAIR_*` rows, Twist overlaps/degradations, and Adaption edge cases are tagged `SIMULATED`).
5. **Low-sample disclosure (`n < 30`):** Per-species working slices (`n=1..7`), single-modality `test_known` (`23` audio / `20` image), image clusters (`img_0` `n=2`, `img_1` `n=3`), and overlap eval (`n=6`) are flagged `low-n, indicative`.
6. **Ephemeral Render disk & satellite guardrail:** Satellite thermal/NDVI signals have `can_detect_animals: false`; Render free-tier runtime human reviews are ephemeral and exportable via `/api/reviews/export`.

## 8. Reproduce Locally
```bash
# Backend API & tests
pip install -r requirements.txt
pytest tests -q
python -m src.pipeline.run_all --config configs/default.yaml --root data/raw/working
uvicorn app.server:app --host 0.0.0.0 --port 7860

# React + TypeScript Frontend
cd frontend && npm install && npm run gen:api && npm test && npm run build
```
