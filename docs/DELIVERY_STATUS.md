# Delivery Status Inventory (`docs/DELIVERY_STATUS.md`)

Honest verification status against the actual files and routes in `blr_data_set` (`v2`) and `beyond-the-canopy` (`main`).

| Item / Feature | Status | Exact Files & Endpoints (or Gap Explanation) |
|---|---|---|
| **Vision crop comparison (`crop` vs `whole_frame`)** | **DELIVERED** | Compared in `scripts/run_stage45_bakeoff.py` (`crop` vs `whole_frame` for `bioclip_2`), `scripts/run_bakeoff.py`, `src/vision/embed.py`, and recorded in `docs/EXPERIMENTS.md` & `docs/DECISIONS.md` (`bioclip_2 whole_frame` selected). |
| **`/api/drift`** | **NOT DELIVERED** | No `/api/drift` route exists in `app/server.py` or `docs/API_CONTRACT.md`. |
| **`/api/temporal` and `R_s = N_s / H`** | **NOT DELIVERED** | No `/api/temporal` route or `R_s = N_s / H` temporal rate estimator exists (`src/ghost/` estimates wave occupancy `W0..W3`; `src/audio/events.py` detects within-clip event intervals). |
| **Conformal wrapper (`alpha = 0.10`)** | **PARTIAL** | Benchmarked offline in `scripts/eval_hardening_ablation.py` & `outputs/hardening_ablation.json` (`1.0` coverage on `n=23/20`, `0.0` empty-set unknown recall); kept diagnostic-only and not wired into live inference. |
| **ECE / Brier / risk-coverage** | **DELIVERED** | Calibration ECE/Brier & risk-coverage points computed in `scripts/eval_hardening_ablation.py`, `outputs/hardening_ablation.json`, `outputs/metrics.json` (`/api/metrics`), `outputs/ghost/cal_validation.json` (`/api/ghost/cal-validation`), and `docs/EXPERIMENTS.md`. |
| **Ablation table** | **DELIVERED** | Sequential & modality-dropout ablations stored in `outputs/hardening_ablation.json`, `outputs/metrics.json`, and `docs/EXPERIMENTS.md` (`0.8605` closed-set -> `+bio_gate` `0.6977` -> `+openset` `0.6279` -> `+eco_prior & fusion` `0.6279`). |
| **BirdNET / Perch bake-off on real wildlife audio** | **PARTIAL** | `CLAP` vs `BirdNET 3.0` was evaluated on proxy splits (`scripts/run_bakeoff.py`, `docs/DECISIONS.md`); Google Perch was excluded during toolchain verification (`docs/DECISIONS.md`), and real Xeno-canto open-set (`scripts/eval_xc_openset.py`, `/api/xc-openset`) evaluated `CLAP` (`laion/clap-htsat-unfused`) without a Perch comparison on real wildlife audio. |
| **Variant-vs-candidate result** | **DELIVERED** | `scripts/build_real_twist_batch.py`, `outputs/twist_u1_eval.json`, `GET /api/twist-u1`, `frontend/src/pages/WildlifeOpenSetPage.tsx` (wild Xeno-canto `crow` `4/6 known`, `rooster` `4/6 known` vs unseen barbets/bulbul). |
| **Adaption web-app screenshots** | **NOT DELIVERED** | `chrome_devtools` MCP timed out (`CONNECTION_TIMEOUT`); manual capture list saved in `docs/adaption/CHECKLIST.md`. |
| **Narrated demo video** | **PARTIAL** | Automated silent `1280x720` H.264 walkthrough `docs/demo/beyond_the_canopy_walkthrough.mp4` (`2m05s`, `4.86 MB`) is delivered **without voiceover narration** (`docs/demo/README.md`). |
