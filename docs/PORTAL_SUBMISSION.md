# Beyond the Canopy — Hackathon Portal Submission Kit (`https://ootyhacks.hackhere.in`)

> **Portal Status Note:** `https://ootyhacks.hackhere.in` returned landing HTML (`OOTY HACKS: The Summit Expedition`) without an unauthenticated form schema; Chrome DevTools MCP timed out on local Chrome attach (`CONNECTION_TIMEOUT`), so exact per-field character limits on the authenticated portal page have **not yet been scraped**. Paste the verified blocks below directly into the portal fields (and stop before clicking **Submit** until you review everything).

## Links to Paste
- **GitHub Repository (`master`):** `https://github.com/sparx63/blr_data_set`
- **Live Frontend Dashboard (Vercel SPA):** `https://beyond-the-canopy-frontend.vercel.app`
- **Live API & Explorer (Render Docker):** `https://beyond-the-canopy.onrender.com`
- **API Swagger Docs:** `https://beyond-the-canopy.onrender.com/docs`
- **Automated Investigation Report:** `https://beyond-the-canopy.onrender.com/api/report?format=html`
- **Submission slides (PDF):** `https://drive.google.com/file/d/1yyf85c8bz4FkfC8ZQX-JSf6whO-cCPBM/view?usp=sharing`
- **Demo Video:** `https://drive.google.com/file/d/1bGqY-ajlCQOyK5UVTTWJNGJLM8TaZvfr/view?usp=sharing`
- **Adaption usage-log dataset IDs (not shown on the live Mithul dashboard):** `3c2ad452-09b2-458c-9f8c-2448fc8d7881` (`20 Dec` curation) · `b7ea83f1-bdc2-4f29-8d10-b201bacb53fb` (`23 Dec` Twist audit). Live Mithul evidence is in `docs/adaption/EVIDENCE.md`.
- **Delivery Status Reference:** See [docs/DELIVERY_STATUS.md](DELIVERY_STATUS.md) (`DELIVERED`, `PARTIAL`, and `NOT DELIVERED` items).

## Project Title
**Beyond the Canopy — Open-Set Wildlife Triage, Acoustic Event Discovery & Debiased Occupancy Monitoring**

## Short Tagline (~120 chars)
`Open-set bioacoustic & camera-trap AI that isolates potential discoveries without forced guessing, plus offline Bayesian occupancy.`

## Full Project Description (Strictly Verified / Delivered Scope Only)
**Problem:** Closed-set biodiversity classifiers silently force unseen wildlife vocalisations and camera-trap animals into known training labels (`0.0%` forced-guess unknown accuracy) and break under wind, blur, night IR, or uneven survey effort ("ghost declines").

**Delivered Solution (`Beyond the Canopy v2.2`):**
1. **Four-State Open-Set Pipeline (`known`, `potential_unknown`, `noise`, `ambiguous`):** Content-hash cached `CLAP` + `BirdNET 3.0` (bio gate) and `MegaDetector MDV5A` + `BioCLIP 2` feed `calib`-scaled heads and rank-averaged `(Mahalanobis + kNN)` open-set scoring, keeping unfamiliar vocalisations/animals as **potential discoveries / acoustic signatures** (never forced or falsely confirmed as species).
2. **Timed Events, Evidence-Aware Fusion & Audit Trail:** Overlapping 3 s window acoustic event intervals (`no waveform separation claimed`), non-conflict habitat/supporting/contradiction multimodal association (`PAIR_conflict_dog_cat`), bounded soft ecological priors (`<= 0.25`, satellite thermal `can_detect_animals: false`), separate `PCA -> HDBSCAN` clustering per modality with Cramér's V artefact tests, and immutable prediction history separated from human reviews (`/api/observations/{id}/review`).
3. **12th-Hour Twist & Incremental Adaptation:** Nearest-prototype promotion promotes recurring reliable signatures (`UNKNOWN-AUD-01/02`) in `0.0102 s` fit time (`0.0` forgetting, `0/43` intrusion on frozen `test_known`), validated across `3` recording-disjoint splits (`Recall 0.849 ± 0.009`, `Precision 1.000`, `ARI 0.747 ± 0.026`).
4. **Bonus Mission — Offline Ghost Population Occupancy:** `100%` offline Bayesian detection (`p11`/`p10`) + occupancy posterior (`Δψ` 95% CI) + `scipy.optimize.milp` verification planner separating `GENUINE_LOSS` vs `GHOST_DECLINE` vs `FALSE_INCREASE`.

## Verified Quantitative Results (All Labelled Proxy / Simulated / Real with `n`)
- **Working Proxy Pack (`543` records, ESC-50 + Caltech Camera Traps `[PROXY DATA]`):**
  - Primary strict end-to-end gated `test_known` accuracy (`n=43`): **`0.6279 [0.5349, 0.7209]`** (`27/43`; audio `0.6087` `n=23 low-n`, vision `0.6500` `n=20 low-n`). Earlier score **`0.5581`** (`24/43`). The audio gate change was informed by inspecting held-out `test_known` errors before fitting `audio_min_quality_floor=0.04` on `calib`. **`0.6279` is not an untouched test result.**
  - Secondary candidate-inclusive gated accuracy (`n=43`): `0.7674`; secondary ungated closed-set accuracy (`n=43`): `0.8605`.
- **Multi-Set Unknown-Detection Proof (`data/eval_pack/`, 4 withheld sets/modality, `>=30` test items each; vs forced-guess `0.0%`):**
  - Audio (`ESC-50`, `clap`): AUROC **`0.9645 ± 0.0215`**, unknown flagged `@90%` known recall = `90.24% ± 7.98%`.
  - Vision (`Caltech Camera Traps`, `bioclip_2 whole_frame`): AUROC **`0.8379 ± 0.0270`**, unknown flagged `@90%` known recall = `42.31% ± 4.25%` (`61.54%` rejected `!= known`).
- **Real Xeno-canto Western Ghats Birds (`n=84` CC-no-ND recordings, 4 sister-species splits):** Mean AUROC `0.6777 ± 0.1007` (CLAP; up to **`0.8504 [0.7072, 0.9502]`** on `set_1_sister_barbet_and_koel`). BirdNET embedding ablation on these 84 clips was not run. Real Twist U1 (`42` real XC + `28` `[SIMULATED]` rows): unseen wildlife (`n=30`) flagged `13/30` (`43.3%`) `potential_unknown` (`17/30` rejected from known). Known-species variants (`n=12`, live `/api/twist-u1` 24 Dec 2026): crow `4/6` known (`2/6` potential_unknown); Grey Junglefowl mapped to rooster `4/6` known (`1/6` ambiguous, `1/6` potential_unknown). Clip-level table: `docs/WRITEUP.md`. `[SIMULATED]` 2-call overlap F1 = `1.000` (`n=6 low-n`).
- **Bonus Ghost Population (`100%` offline, `n=60` CAL sites / `2,400` `(site, species, wave)` units):**
  - CAL 5-fold OOF Validation (shown before BLIND): Bayesian Brier **`0.09029`** vs Naive `0.29202`, AUROC **`0.94607`** vs Naive `0.88828`, ECE **`0.01493`** vs Naive `0.34456`, RMSE **`0.09769`** vs Naive `0.37069`, Trend Accuracy (`n=600`) **`76.7%`** vs Naive `53.8%`; 95% intervals covered `100%` of CAL units (conservative, wider than nominal 95%).
  - MILP Plan (`60` BLIND sites; BLIND results cannot be verified without field audits): selects **`20` sites** (`cost 30/30 PASS`, **`CENTRAL=6, NORTH=9, SOUTH=5 PASS`**); CAL pseudo-blind weighted loss capture `34.89%` **matched greedy baseline (`34.89%`) while beating random (`16.74%`)**.

## How We Used Adaption AI
- Optional logged curation/audit integration (`src/adaption/`, `outputs/adaption_usage_log.jsonl`, full offline fallback): Live `GET /api/adaption` on 24 Dec 2026 returned the 20 Dec usage-log record for `15` Nilgiris cards (`dataset_id: 3c2ad452-09b2-458c-9f8c-2448fc8d7881`, `4.0` Grade `D` to `7.7` Grade `B`, `+92.5%`) and still notes the 23 Dec evaluation `404`. A 24 Dec evaluation re-query was not possible without `ADAPTION_API_KEY`. Twist batch audit: `b7ea83f1-bdc2-4f29-8d10-b201bacb53fb`. Live Mithul-account screenshots are in `docs/adaption/`: Free plan, credits `1,000` to `0`. Rechecked Success Gains: TN Nilgiris bird profiles `87.5%`, `eco_profile_queries` `105.0%`, `nilgiris_weather_summaries` `71%`. Five launched runs were still Running. Adaption Gain is a dataset-curation score, not the wildlife model score. The live dashboard did not show the older usage-log dataset IDs.

## Limitations, Disclosures & Items Not Delivered
- **Proxy site labels:** Assigned demo sites (`Sigur`, `Avalanche`, `Ooty_Shola`, `Pykara`, `Coonoor`, `Mudumalai`, flagged `PROXY SITE LABEL`) are NOT the true geographic recording locations of `ESC-50` or `Caltech` files.
- **Unconfirmed discoveries:** All `potential_unknown` and `UNKNOWN-*` entities are statistical candidates, never confirmed new species.
- **Pretrained overlap & sensor separation:** Frozen backbones were pretrained on public corpora that may include withheld taxa (withheld strictly from heads, calibration, thresholds, priors, and prototypes); working/eval audio and camera sensors were never co-located (`PAIR_*` and degradation rows tagged `SIMULATED`).
- **Scope disclosures (`docs/DELIVERY_STATUS.md`):** Live `GET /api/drift` on 24 Dec 2026 returned HTTP `404`; the route is not implemented. `/api/temporal` (`R_s = N_s / H`) is also not delivered. Adaption web-UI screenshots are in `docs/adaption/`. Conformal wrapper and Perch audio comparisons are partial/diagnostic-only. BirdNET embedding ablation on the 84 Xeno-canto clips was not run. The public demo video is on Google Drive. Satellite thermal/NDVI features carry `can_detect_animals: false`. Working observations are practice data. `0.6279` is not an untouched test score. Unknowns are potential discoveries, not new species. Render free-tier reviews are ephemeral (`/api/reviews/export`).

## What Remains for You to Review & Click
1. Adaption screenshots are already in `docs/adaption/`. Recheck `docs/adaption/EVIDENCE.md` if a still-Running job later finishes.
2. Log into `https://ootyhacks.hackhere.in`, paste the URLs and blocks above, and **click Submit yourself**. This kit does not submit the form.
